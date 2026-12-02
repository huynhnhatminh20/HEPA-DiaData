"""Baseline LSTM pilot A (supervised, KHONG pretrain, KHONG MAE).

- Encoder: LSTM 1ch (hidden 128, 2 layers) lay hidden cuoi lam h_t.
- Head KHOP HEPA: tai su dung HorizonPredictor + EventHead cua repo +
  cung tham so hoa hazard -> survival CDF don dieu (sigmoid/cumprod/1-S).
- Cung data/loader/loss nhu finetune HEPA: stride train/val/test = 4/4/1,
  weighted BCE, pos_weight uoc luong tren TRAIN, AdamW lr 1e-3 wd 1e-2,
  CosineAnnealing(100), toi da 100 epoch, CHON CHECKPOINT THEO h-AUROC VAL
  (patience 10) — giong train_cgm_hepa.run_finetune.
- Seed 0 (1 seed pilot). Chay voi --timing-only de do 1 epoch (khong luu).
"""
import argparse
import copy
import json
import os as _os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

BASE = Path(__file__).resolve().parents[1]  # <root>/ (chua DiaData/, HEPA-repo/, scripts/)
if _os.environ.get("HEPA_PROJECT_ROOT"):
    BASE = Path(_os.environ["HEPA_PROJECT_ROOT"])
REPO = BASE / "HEPA-repo"
sys.path.insert(0, str(REPO))
_AD = REPO / "adapters" / "cgm_adapter.py"
assert _AD.exists(), f"adapters missing: BASE={BASE} REPO={REPO} env={_os.environ.get('HEPA_PROJECT_ROOT')}"

from adapters.cgm_adapter import (  # noqa: E402
    CGMEventDataset,
    load_segments,
    load_valid_horizons,
    fit_zscore,
)
from hepa.evaluation import h_auroc, per_horizon_auroc  # noqa: E402
from hepa.evaluation.surface import build_label_surface  # noqa: E402
from hepa.model.event_head import EventHead  # noqa: E402
from hepa.model.predictor import HorizonPredictor  # noqa: E402
from hepa.training.finetune import collate_event  # noqa: E402
from hepa.training.losses import weighted_bce_loss  # noqa: E402
from hepa.utils import set_seed  # noqa: E402

SEED = 0
HIDDEN = 128
LAYERS = 2
CKPT_DIR = REPO / "checkpoints" / "lstm_baseline_pilotA"
OUT = BASE / "DiaData" / "processed" / "baseline_lstm_pilotA.json"
DETAIL_H = [6, 12, 24, 72, 144]


class LSTMBaseline(nn.Module):
    """LSTM encoder + head horizon-conditioned khop HEPA (CDF don dieu)."""

    def __init__(self, hidden: int = HIDDEN, layers: int = LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden,
                            num_layers=layers, batch_first=True, dropout=0.1)
        self.predictor = HorizonPredictor(hidden, 256)
        self.event_head = EventHead(hidden)

    def forward_cdf(self, context: torch.Tensor, horizons: torch.Tensor) -> torch.Tensor:
        # context (B,288,1) do dai co dinh, khong padding -> bo qua mask.
        _, (h_n, _) = self.lstm(context)
        h_t = h_n[-1]  # (B, hidden)
        b, d = h_t.shape
        k = horizons.shape[0]
        h_exp = h_t.unsqueeze(1).expand(b, k, d).reshape(b * k, d)
        dt_exp = (horizons.unsqueeze(0).expand(b, k).reshape(b * k)
                  .to(device=h_t.device, dtype=torch.float32))
        h_pred = self.predictor(h_exp, dt_exp).view(b, k, d)
        lambdas = torch.sigmoid(self.event_head(h_pred))
        return 1 - torch.cumprod(1 - lambdas, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--timing-only", action="store_true")
    args = ap.parse_args()
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"lstm_baseline: seed={SEED} device={device} hidden={HIDDEN}x{LAYERS}", flush=True)

    segs = load_segments()
    tr = [s for s in segs if s["split"] == "train"]
    va = [s for s in segs if s["split"] == "val"]
    te = [s for s in segs if s["split"] == "test"]
    mean, std = fit_zscore(tr)
    horizons = load_valid_horizons()
    train_loader = DataLoader(CGMEventDataset(tr, mean, std, stride=4), batch_size=64,
                              shuffle=True, collate_fn=collate_event)
    val_loader = DataLoader(CGMEventDataset(va, mean, std, stride=4), batch_size=64,
                            shuffle=False, collate_fn=collate_event)
    test_loader = DataLoader(CGMEventDataset(te, mean, std, stride=1), batch_size=64,
                             shuffle=False, collate_fn=collate_event)
    print(f"items tr/va/te={len(train_loader.dataset)}/{len(val_loader.dataset)}/"
          f"{len(test_loader.dataset)}", flush=True)

    model = LSTMBaseline().to(device)
    print(f"params={sum(p.numel() for p in model.parameters())}", flush=True)
    h_t = torch.tensor(horizons, dtype=torch.float32, device=device)
    n_pos = n_tot = 0.0
    for _c, _m, tte, _t in train_loader:
        y = build_label_surface(tte.unsqueeze(1), h_t.cpu()).squeeze(1)
        n_pos += float(y.sum().item())
        n_tot += int(y.numel())
    pw = torch.tensor(min(max((n_tot - n_pos) / max(n_pos, 1.0), 1.0), 1000.0), device=device)
    print(f"pos_weight={float(pw):.2f}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
    best_h, best_state, wait, best_epoch = -1.0, None, 0, -1
    t0 = time.time()
    max_ep = 1 if args.timing_only else args.max_epochs
    for epoch in range(max_ep):
        model.train()
        losses = []
        for ctx, _ctx_m, tte, _t in train_loader:
            ctx, tte = ctx.to(device), tte.to(device)
            cdf = model.forward_cdf(ctx, h_t)
            y = build_label_surface(tte.unsqueeze(1), h_t).squeeze(1)
            loss = weighted_bce_loss(cdf, y, pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            ps, ys = [], []
            for ctx, _ctx_m, tte, _t in val_loader:
                ctx = ctx.to(device)
                ps.append(model.forward_cdf(ctx, h_t).cpu().numpy())
                ys.append(build_label_surface(
                    tte.unsqueeze(1), h_t.cpu()).squeeze(1).numpy())
        hv = h_auroc(np.concatenate(ps), np.concatenate(ys), horizons)
        print(f"  epoch {epoch:3d} train={np.mean(losses):.4f} val_hAUROC={hv:.4f}",
              flush=True)
        if args.timing_only:
            dt = (time.time() - t0)
            print(f"TIMING: {dt:.1f}s/epoch over {len(train_loader.dataset)} samples",
                  flush=True)
            return
        if hv > best_h:
            best_h, best_state, wait, best_epoch = hv, copy.deepcopy(model.state_dict()), 0, epoch
        else:
            wait += 1
            if wait >= 10:
                print(f"  early stop at epoch {epoch}", flush=True)
                break

    model.load_state_dict(best_state)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "mean": mean, "std": std,
                "best_val_hauroc": best_h, "best_epoch": best_epoch, "seed": SEED},
               CKPT_DIR / "seed0.pt")
    model.eval()
    with torch.no_grad():
        ps, ys = [], []
        for ctx, _ctx_m, tte, _t in test_loader:
            ctx = ctx.to(device)
            ps.append(model.forward_cdf(ctx, h_t).cpu().numpy())
            ys.append(build_label_surface(
                tte.unsqueeze(1), h_t.cpu()).squeeze(1).numpy())
    p_surf, y_surf = np.concatenate(ps), np.concatenate(ys)
    ht = h_auroc(p_surf, y_surf, horizons)
    per = per_horizon_auroc(p_surf, y_surf, horizons)
    idx = {v: i for i, v in enumerate(horizons)}
    detail = {d: per["auroc_per_k"][idx[d]] for d in DETAIL_H if d in idx}
    el = time.time() - t0
    print(f"TEST h-AUROC={ht:.4f} (val best={best_h:.4f} ep={best_epoch}) "
          f"detail={detail} elapsed={el:.0f}s", flush=True)
    print(f"saved {CKPT_DIR/'seed0.pt'}", flush=True)
    OUT.write_text(json.dumps({
        "method": "lstm_supervised", "hidden": HIDDEN, "layers": LAYERS,
        "h_auroc": ht, "best_val_hauroc": best_h, "best_epoch": best_epoch,
        "at_horizons": detail, "pos_weight": float(pw),
        "n_train": len(train_loader.dataset), "n_test": len(test_loader.dataset),
        "elapsed_s": round(el, 1), "seed": SEED,
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
