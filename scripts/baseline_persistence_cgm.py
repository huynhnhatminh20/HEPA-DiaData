"""Baseline Persistence pilot A (eval-only, KHONG train).

- Score(t) = -glucose[i-1] (diem quan trac cuoi trong context [i-288..i-1]):
  glucose cang thap -> risk cang cao. Broadcast giong nhau cho moi horizon.
- Cung tap candidate (stride 1 TEST) + cung luat nhan (tte<=h, event DAU TIEN)
  nhu finetune HEPA -> h-AUROC so sanh apples-to-apples.
- AUROC chi can ranking nen score tho (khong can [0,1]); tinh per-horizon
  truc tiep, KHONG materialize matrix (N,K) de nhe RAM.
"""
import json
import os as _os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = Path(__file__).resolve().parents[1]  # <root>/ (chua DiaData/, HEPA-repo/, scripts/)
if _os.environ.get("HEPA_PROJECT_ROOT"):
    BASE = Path(_os.environ["HEPA_PROJECT_ROOT"])
REPO = BASE / "HEPA-repo"
sys.path.insert(0, str(REPO))

from adapters.cgm_adapter import (  # noqa: E402
    candidate_mask,
    load_segments,
    load_valid_horizons,
    onset_indicator,
    time_to_next_onset,
)

OUT = BASE / "DiaData" / "processed" / "baseline_persistence_pilotA.json"
DETAIL_H = [6, 12, 24, 72, 144]


def main():
    t0 = time.time()
    segs = load_segments()
    te = [s for s in segs if s["split"] == "test"]
    horizons = load_valid_horizons()
    print(f"persistence: test_segs={len(te)} K={len(horizons)}", flush=True)

    scores_all, tte_all = [], []
    for s in te:
        x = np.asarray(s["glucose"], dtype=np.float64)
        tte = time_to_next_onset(onset_indicator(s)).astype(np.float64)
        idx = np.flatnonzero(candidate_mask(s))
        if idx.size == 0:
            continue
        scores_all.append(-x[idx - 1])  # last observed raw glucose; i>=288 nen i-1 hop le
        tte_all.append(tte[idx])
    scores = np.concatenate(scores_all)
    ttes = np.concatenate(tte_all)
    n = scores.size
    print(f"persistence candidates TEST N={n}", flush=True)

    aurocs, auprcs, prevs = [], [], []
    detail, detail_pr = {}, {}
    for hk in horizons:
        y = (ttes <= float(hk)) & np.isfinite(ttes)
        n_pos = int(y.sum())
        prevs.append(n_pos / n)
        if n_pos == 0 or n_pos == n:
            aurocs.append(float("nan"))
            auprcs.append(float("nan"))
        else:
            aurocs.append(float(roc_auc_score(y, scores)))
            auprcs.append(float(average_precision_score(y, scores)))
        if hk in DETAIL_H:
            detail[hk] = aurocs[-1]
            detail_pr[hk] = auprcs[-1]
    vals = [v for v in aurocs if not np.isnan(v)]
    h = float(np.mean(vals)) if vals else float("nan")
    print(f"PERSISTENCE TEST h-AUROC={h:.4f} detail={detail}", flush=True)
    OUT.write_text(json.dumps({
        "method": "persistence_last_value",
        "score": "-glucose[i-1] broadcast all horizons",
        "h_auroc": h,
        "at_horizons_auroc": detail,
        "at_horizons_auprc": detail_pr,
        "n_test": n,
        "n_horizons": len(horizons),
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
