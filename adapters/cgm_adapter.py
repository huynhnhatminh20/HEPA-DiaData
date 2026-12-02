"""CGM adapter cho pilot A: dua DiaData (ha duong huyet T1D) vao kien truc HEPA.

- Context = 288 diem (24h), P=16 -> 18 token. Z-score fit tren TRAIN.
- CHI 1 kenh (glucose tho). KHONG ablation derivative o pilot nay.
- Quy tac nhan chong ro ri (bat buoc):
  * y(t,dt)=1 neu co onset trong (t,t+dt], tinh theo event DAU TIEN
    (tte = khoang cach toi onset ke tiep; build_label_surface dung tte<=h).
  * Loai moi t nam trong episode_spans.
  * Blanking 30 phut (6 diem) sau khi episode ket thuc.
  * Loai t neu context 288 diem TRUOC t ([i-288..i-1], khong gom t) co
    >20% diem noi suy.
  * (Them, de nhan day du K horizon co nghia) candidate t phai co
    i+144 < n (cua so horizon day du nam trong segment). Ghi ro trong
    session file.
- Pretrain: tai su dung HEPA PretrainDataset (context=seq[ctx_start:t],
  target=seq[t:t+dt], causal, khop dinh nghia context o tren),
  delta_t_max=144, tren moi TRAIN segment (z-scored).
- Finetune: CGMEventDataset sinh (context, tte, t_idx) tuong thich voi
  hepa.training.finetune.collate_event / finetune / evaluate.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import polars as pl

CONTEXT = 288
K = 144
BLANK = 6
MAX_INTERP_FRAC = 0.20

BASE = Path(__file__).resolve().parents[1].parents[0]  # C:\Users\ASUS\HEPA
# Khi chay tren Kaggle (/kaggle/working/HEPA), file nay nam o .../HEPA/HEPA-repo/adapters/
# -> parents[1].parents[0] van la root project. Ghi de bang env neu can.
import os as _os

if _os.environ.get("HEPA_PROJECT_ROOT"):
    BASE = Path(_os.environ["HEPA_PROJECT_ROOT"])

PARQUET = BASE / "DiaData" / "processed" / "hepa_segments_events_pilotA.parquet"
HOR_JSON = BASE / "DiaData" / "processed" / "valid_horizons_pilotA.json"


def load_segments(split: str | None = None) -> List[dict]:
    """Doc parquet -> list segment (numpy). Loc theo split neu can."""
    df = pl.read_parquet(str(PARQUET))
    if split is not None:
        df = df.filter(pl.col("split") == split)
    out = []
    for r in df.to_dicts():
        out.append(
            {
                "PtID": r["PtID"],
                "Database": r["Database"],
                "segment_id": r["segment_id"],
                "split": r["split"],
                "glucose": np.asarray(r["glucose_values"], dtype=np.float64),
                "is_interp": np.asarray(r["is_interpolated"], dtype=bool),
                "onsets": [int(v) for v in r["event_onsets"]],
                "spans": [[int(a), int(b)] for a, b in r["episode_spans"]],
            }
        )
    return out


def load_valid_horizons() -> List[int]:
    return [int(v) for v in json.loads(HOR_JSON.read_text(encoding="utf-8"))["valid_horizons"]]


def fit_zscore(train_segs: List[dict]) -> Tuple[float, float]:
    vals = np.concatenate([s["glucose"] for s in train_segs])
    return float(vals.mean()), float(vals.std() + 1e-8)


def candidate_mask(seg: dict) -> np.ndarray:
    """Mask candidate t (True = dat) ap dung day du luat 10b + cua so K day du."""
    n = seg["glucose"].size
    m = np.zeros(n, dtype=bool)
    if n < CONTEXT + K + 1:
        return m
    f = seg["is_interp"].astype(np.int64)
    in_ep = np.zeros(n, dtype=bool)
    e = np.full(n, -(10**9), dtype=np.int64)
    for a, b in seg["spans"]:
        in_ep[a : b + 1] = True
        if b < n and b > e[b]:
            e[b] = b
    last_end = np.maximum.accumulate(e)
    idx = np.arange(n)
    cs_f = np.concatenate([[0], np.cumsum(f)])
    ctx_bad = np.zeros(n, dtype=bool)
    m_ctx = idx >= CONTEXT
    ii = idx[m_ctx]
    ctx_bad[m_ctx] = (cs_f[ii] - cs_f[ii - CONTEXT]) > int(MAX_INTERP_FRAC * CONTEXT)
    m = m_ctx & (~in_ep) & ((idx - last_end) >= BLANK) & (~ctx_bad) & ((idx + K) < n)
    return m


def onset_indicator(seg: dict) -> np.ndarray:
    o = np.zeros(seg["glucose"].size, dtype=np.int32)
    for v in seg["onsets"]:
        o[v] = 1
    return o


def time_to_next_onset(onset_ind: np.ndarray, max_future: int = K) -> np.ndarray:
    """tte[i] = khoang cach toi onset DAU TIEN sau i (khong gom i); inf neu khong co."""
    n = onset_ind.size
    tte = np.full(n, np.inf, dtype=np.float32)
    nxt = -1
    for t in range(n - 1, -1, -1):
        if nxt != -1 and (nxt - t) <= max_future:
            tte[t] = float(nxt - t)
        if onset_ind[t] == 1:
            nxt = t
    return tte


class CGMEventDataset:
    """Dataset finetune cho CGM: (context z-scored, tte, t_idx).

    Tuong thich collate_event / finetune / evaluate cua hepa (yield
    (Tensor[T,C], Tensor(), Tensor()) theo __getitem__).
    """

    def __init__(
        self,
        segments: List[dict],
        mean: float,
        std: float,
        stride: int = 1,
    ):
        import torch

        self._torch = torch
        self.items: List[Tuple[np.ndarray, float, int]] = []
        for seg in segments:
            x = ((seg["glucose"] - mean) / std).astype(np.float32)
            tte = time_to_next_onset(onset_indicator(seg))
            mask = candidate_mask(seg)
            for i in np.flatnonzero(mask)[::stride]:
                ctx = x[i - CONTEXT : i].reshape(-1, 1)  # (288, 1), exclude i
                self.items.append((ctx, float(tte[i]), int(i)))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        torch = self._torch
        ctx, tte, t = self.items[i]
        return (
            torch.from_numpy(ctx),
            torch.tensor(float(tte)),
            torch.tensor(int(t), dtype=torch.long),
        )


def build_pretrain_seqs(train_segs: List[dict], mean: float, std: float) -> Dict[str, np.ndarray]:
    """Moi TRAIN segment -> 1 sequence z-scored (khoa = segment_id)."""
    return {
        s["segment_id"]: (((s["glucose"] - mean) / std).astype(np.float32).reshape(-1, 1))
        for s in train_segs
    }


def shuffle_labels_across_subjects(segments: List[dict], seed: int = 0) -> List[dict]:
    """Negative control: hoan vi (onsets, spans) giua cac segment KHAC subject.

    Giu nguyen glucose/is_interp/split; chi dao nhan event. Tra ve list moi.
    """
    rng = np.random.default_rng(seed)
    idx_by_subj: Dict[str, List[int]] = {}
    for i, s in enumerate(segments):
        idx_by_subj.setdefault(s["PtID"], []).append(i)
    order = list(range(len(segments)))
    # dao tron sao cho moi segment nhan nhan tu subject khac (neu co the)
    for _ in range(100):
        rng.shuffle(order)
        ok = all(
            segments[order[i]]["PtID"] != segments[i]["PtID"] for i in range(len(segments))
        )
        if ok:
            break
    out = []
    for i, s in enumerate(segments):
        donor = segments[order[i]]
        cp = dict(s)
        cp["onsets"] = [int(v) for v in donor["onsets"]]
        cp["spans"] = [[int(a), int(b)] for a, b in donor["spans"]]
        # cat nhan vuot qua do dai segment nhan (onset donor co the > n-1)
        n = cp["glucose"].size
        cp["onsets"] = [v for v in cp["onsets"] if v < n]
        cp["spans"] = [[a, b] for a, b in cp["spans"] if a < n]
        cp["spans"] = [[a, min(b, n - 1)] for a, b in cp["spans"] if a <= min(b, n - 1)]
        out.append(cp)
    return out
