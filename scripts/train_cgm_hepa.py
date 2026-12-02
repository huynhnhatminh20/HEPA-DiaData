"""Pretrain (11/11a) + finetune (12) HEPA tren CGM pilot A, 1 seed = 0.

- Pretrain: AdamW lr 3e-4, wd 1e-2, batch 64, patience 10, alpha=0.1,
  dt ~ LogU[1,144] (delta_t_max=144), n_cuts=40, toi da 100 epoch.
  Checkpoint (best val loss) -> HEPA-repo/checkpoints/cgm_pretrained_pilotA/seed0.pt
- Finetune: load ckpt pretrain, DONG BANG encoder, train predictor+head,
  AdamW lr 1e-3, wd 1e-2, batch 64, toi da 100 epoch patience 10,
  CHON CHECKPOINT THEO h-AUROC VAL (custom loop, khac default val-loss cua repo).
  -> HEPA-repo/checkpoints/cgm_finetuned_pilotA/seed0.pt
- 11a: chay voi --stage pretrain --max-epochs 1 --timing-only de do 1 epoch
  that roi ngoai suy (khong luu checkpoint).
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import os as _os

BASE = Path(__file__).resolve().parents[1]  # <root>/ (chua DiaData/, HEPA-repo/, scripts/)
if _os.environ.get("HEPA_PROJECT_ROOT"):
    BASE = Path(_os.environ["HEPA_PROJECT_ROOT"])
REPO = BASE / "HEPA-repo"
sys.path.insert(0, str(REPO))
_AD = REPO / "adapters" / "cgm_adapter.py"
assert _AD.exists(), f"adapters missing: BASE={BASE} REPO={REPO} env={_os.environ.get('HEPA_PROJECT_ROOT')}"

from adapters.cgm_adapter import (  # noqa: E402
    CGMEventDataset,
    build_pretrain_seqs,
    fit_zscore,
    load_segments,
    load_valid_horizons,
)
from hepa.evaluation import h_auroc  # noqa: E402
from hepa.model import HEPA  # noqa: E402
from hepa.training.finetune import collate_event, evaluate  # noqa: E402
from hepa.training.losses import weighted_bce_loss  # noqa: E402
from hepa.training.pretrain import PretrainDataset, collate_pretrain, pretrain  # noqa: E402
from hepa.evaluation.surface import build_label_surface  # noqa: E402
from hepa.utils import set_seed  # noqa: E402

SEED = 0
PRE_CKPT_DIR = REPO / "checkpoints" / "cgm_pretrained_pilotA"
FT_CKPT_DIR = REPO / "checkpoints" / "cgm_finetuned_pilotA"


def run_pretrain(max_epochs: int, timing_only: bool, device: str):
    tr = [s for s in load_segments() if s["split"] == "train"]
    mean, std = fit_zscore(tr)
    seqs = build_pretrain_seqs(tr, mean, std)
    val_seqs = {}
    for k, seq in seqs.items():
        cut = int(0.9 * len(seq))
        if len(seq) - cut >= 128:
            val_seqs[k] = seq[cut:]
    train_ds = PretrainDataset(seqs, n_cuts=40, max_context=288,
                               delta_t_max=144, delta_t_min=1, seed=SEED)
    val_ds = PretrainDataset(val_seqs or seqs, n_cuts=10, max_context=288,
                             delta_t_max=144, delta_t_min=1, seed=SEED + 10000)
    print(f"pretrain seqs={len(seqs)} val_seqs={len(val_seqs)} "
          f"samples tr/va={len(train_ds)}/{len(val_ds)}", flush=True)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=collate_pretrain)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_pretrain)
    model = HEPA(n_channels=1, target_mode="joint_train", norm_mode="revin")
    print(f"params={sum(p.numel() for p in model.parameters())}", flush=True)
    t0 = time.time()
    hist = pretrain(model, train_loader, val_loader, lr=3e-4, weight_decay=1e-2,
                    n_epochs=max_epochs, patience=10, alpha=0.1, device=device)
    dt_epoch = (time.time() - t0) / max(1, len(hist["history"]))
    print(f"TIMING: {dt_epoch:.1f}s/epoch over {len(train_ds)} samples "
          f"-> 100 epochs ~= {dt_epoch*100/3600:.2f}h (chua ke early stop)", flush=True)
    if not timing_only:
        PRE_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "mean": mean, "std": std,
                    "history": hist["history"], "seed": SEED},
                   PRE_CKPT_DIR / "seed0.pt")
        print(f"saved {PRE_CKPT_DIR/'seed0.pt'}", flush=True)
    return model, mean, std


def run_finetune(device: str):
    ckpt = torch.load(PRE_CKPT_DIR / "seed0.pt", map_location="cpu", weights_only=False)
    mean, std = float(ckpt["mean"]), float(ckpt["std"])
    segs = load_segments()
    tr = [s for s in segs if s["split"] == "train"]
    va = [s for s in segs if s["split"] == "val"]
    te = [s for s in segs if s["split"] == "test"]
    horizons = load_valid_horizons()
    train_loader = DataLoader(CGMEventDataset(tr, mean, std, stride=4), batch_size=64,
                              shuffle=True, collate_fn=collate_event)
    val_loader = DataLoader(CGMEventDataset(va, mean, std, stride=4), batch_size=64,
                            shuffle=False, collate_fn=collate_event)
    test_loader = DataLoader(CGMEventDataset(te, mean, std, stride=1), batch_size=64,
                             shuffle=False, collate_fn=collate_event)
    print(f"items tr/va/te={len(train_loader.dataset)}/{len(val_loader.dataset)}/"
          f"{len(test_loader.dataset)}", flush=True)
    model = HEPA(n_channels=1, target_mode="joint_train", norm_mode="revin")
    model.to(device)
    model.load_state_dict(ckpt["model"])
    for p in model.encoder.parameters():
        p.requires_grad = False
    params = list(model.predictor.parameters()) + list(model.event_head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
    h_t = torch.tensor(horizons, dtype=torch.float32, device=device)
    # pos_weight uoc luong tren TRAIN
    n_pos = n_tot = 0.0
    for _c, _m, tte, _t in train_loader:
        y = build_label_surface(tte.unsqueeze(1), h_t.cpu()).squeeze(1)
        n_pos += float(y.sum().item())
        n_tot += int(y.numel())
    pw = torch.tensor(min(max((n_tot - n_pos) / max(n_pos, 1.0), 1.0), 1000.0), device=device)
    print(f"pos_weight={float(pw):.2f}", flush=True)
    best_h, best_state, wait = -1.0, None, 0
    t0 = time.time()
    for epoch in range(100):
        model.train()
        losses = []
        for ctx, ctx_m, tte, _t in train_loader:
            ctx, ctx_m, tte = ctx.to(device), ctx_m.to(device), tte.to(device)
            cdf = model.finetune_forward(ctx, h_t, ctx_m, "pred_ft")
            y = build_label_surface(tte.unsqueeze(1), h_t).squeeze(1)
            loss = weighted_bce_loss(cdf, y, pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        surf_v = evaluate(model, val_loader, horizons, mode="pred_ft", device=device)
        hv = h_auroc(surf_v["p_surface"], surf_v["y_surface"], horizons)
        print(f"  epoch {epoch:3d} train={np.mean(losses):.4f} val_hAUROC={hv:.4f}",
              flush=True)
        if hv > best_h:
            best_h, best_state, wait = hv, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= 10:
                print(f"  early stop at epoch {epoch}", flush=True)
                break
    model.load_state_dict(best_state)
    FT_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "mean": mean, "std": std,
                "best_val_hauroc": best_h, "seed": SEED}, FT_CKPT_DIR / "seed0.pt")
    surf_t = evaluate(model, test_loader, horizons, mode="pred_ft", device=device)
    ht = h_auroc(surf_t["p_surface"], surf_t["y_surface"], horizons)
    print(f"TEST h-AUROC={ht:.4f} (val best={best_h:.4f}) elapsed={time.time()-t0:.0f}s",
          flush=True)
    print(f"saved {FT_CKPT_DIR/'seed0.pt'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--timing-only", action="store_true")
    args = ap.parse_args()
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"cgm_hepa: stage={args.stage} seed={SEED} device={device}", flush=True)
    if args.stage == "pretrain":
        run_pretrain(args.max_epochs, args.timing_only, device)
    else:
        run_finetune(device)


if __name__ == "__main__":
    main()
