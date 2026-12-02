"""10c NEGATIVE CONTROL (BAT BUOC): shuffle nhan event giua subject, finetune, h-AUROC phai ~=0.50.

- Encoder FRESH (chua pretrain) + dong bang; train predictor+head tren TRAIN/VAL
  da shuffle; danh gia h-AUROC tren TEST nhan THAT.
- Gate: h_auroc > 0.55 -> exit(2), DUNG LAI, debug ro ri, KHONG chay tiep buoc 11.
- Dat encoder fresh (truoc pretrain) vi 10c nam truoc buoc 11 theo thu tu spec:
  muc dich la bat ro ri pipeline (future trong context, mask/nhan sai, eval bug),
  khong phai do hieu nang encoder.
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import os as _os

BASE = Path(__file__).resolve().parents[1]  # <root>/ (chua DiaData/, HEPA-repo/, scripts/)
if _os.environ.get("HEPA_PROJECT_ROOT"):
    BASE = Path(_os.environ["HEPA_PROJECT_ROOT"])
REPO = BASE / "HEPA-repo"
sys.path.insert(0, str(REPO))

from adapters.cgm_adapter import (  # noqa: E402
    CGMEventDataset,
    load_segments,
    load_valid_horizons,
    fit_zscore,
    shuffle_labels_across_subjects,
)
from hepa.evaluation import h_auroc, per_horizon_auroc  # noqa: E402
from hepa.model import HEPA  # noqa: E402
from hepa.training.finetune import collate_event, evaluate, finetune  # noqa: E402
from hepa.utils import set_seed  # noqa: E402

SEED = 0
OUT = BASE / "DiaData" / "processed" / "negative_control_pilotA.json"


def main():
    t0 = time.time()
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"negative control: seed={SEED} device={device}", flush=True)

    segs = load_segments()
    tr = [s for s in segs if s["split"] == "train"]
    va = [s for s in segs if s["split"] == "val"]
    te = [s for s in segs if s["split"] == "test"]
    mean, std = fit_zscore(tr)
    tr_s = shuffle_labels_across_subjects(tr, seed=SEED)
    va_s = shuffle_labels_across_subjects(va, seed=SEED + 1)
    horizons = load_valid_horizons()

    train_ds = CGMEventDataset(tr_s, mean, std, stride=8)
    val_ds = CGMEventDataset(va_s, mean, std, stride=8)
    test_ds = CGMEventDataset(te, mean, std, stride=1)  # nhan THAT
    print(f"items tr/va/te = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}", flush=True)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=collate_event)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate_event)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, collate_fn=collate_event)

    model = HEPA(n_channels=1, target_mode="joint_train", norm_mode="revin")
    print(f"params={sum(p.numel() for p in model.parameters())}", flush=True)
    finetune(
        model, train_loader, val_loader, horizons, mode="pred_ft",
        lr=1e-3, weight_decay=1e-2, n_epochs=10, patience=3, device=device,
    )
    surf = evaluate(model, test_loader, horizons, mode="pred_ft", device=device)
    h = h_auroc(surf["p_surface"], surf["y_surface"], horizons)
    per = per_horizon_auroc(surf["p_surface"], surf["y_surface"], horizons)
    idx = {v: i for i, v in enumerate(horizons)}
    detail = {d: per["auroc_per_k"][idx[d]] for d in [6, 12, 24, 72, 144] if d in idx}
    print(f"NEGATIVE CONTROL h-AUROC={h:.4f} detail={detail}", flush=True)
    OUT.write_text(json.dumps({
        "seed": SEED, "h_auroc": h, "at_horizons": detail,
        "n_train": len(train_ds), "n_test": len(test_ds),
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")
    if h > 0.55:
        print("FAIL: h-AUROC > 0.55 -> DUNG LAI, debug ro ri, KHONG chay tiep buoc 11.", flush=True)
        raise SystemExit(2)
    print("PASS: negative control ~= 0.5, duoc phep sang buoc 11.", flush=True)


if __name__ == "__main__":
    main()
