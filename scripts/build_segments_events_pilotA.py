"""Pilot A steps 3-7: grid 5-phut, segment, event, split, prevalence, parquet.

Input : DiaData/raw/MDB_5min_sampling_raw.csv + DiaData/processed/subjects_pilotA.json
Output:
  DiaData/processed/subject_split_pilotA.json
  DiaData/processed/valid_horizons_pilotA.json
  DiaData/processed/hepa_segments_events_pilotA.parquet
  DiaData/processed/build_stats_pilotA.json

RULE (ghi de doi chieu, giu nguyen rule, khong cat them):
 [3] Luoi 5 phut theo timestamp that (datetime_range tu min..max moi subject).
     NaN run > 12 diem (60 phut) -> cat segment. NaN run <= 12 -> noi suy
     tuyen tinh (np.interp), giu mang boolean is_interpolated song song.
 [4] Event onset: glucose < 70 lien tuc >= 3 diem. Episode = [onset, diem
     dau tien hoi >= 70 VA giu >= 3 diem lien tiep]; neu khong co hoi phuc
     du 3 diem trong segment thi end = cuoi segment. Episode chi giu neu
     >= 2/3 diem trong episode co is_interpolated == False.
 [5] K = 144 co dinh. Horizon dense 1..144.
 [5b] Prevalence tren TRAIN voi candidate t ap dung luat chong ro ri 10b:
     t khong nam trong episode, cach end >= 6 diem, context = 288 diem
     TRUOC t (chi so [i-288..i-1], KHONG bao gom t — dinh nghia causal),
     co <= 20% noi suy, nhan chi xet khi i+dt trong segment.
     LUU Y THU TU (user xac nhan 2026-09-21): prompt goc dat 5b (Part 2)
     truoc 10b (Part 3) nen 5b khong the dung candidate-t da loc neu lam
     dung thu tu — mau thuan cua prompt, da sua bang cach dua logic loc
     10b len truoc de tinh prevalence. Loai horizon co prevalence < 0.001
     hoac > 0.999.
 [6] Split 70/15/15 theo subject, stratify (co/khong event) x Database, seed 42.
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import polars as pl

BASE = Path(r"C:\Users\ASUS\HEPA")
RAW = BASE / "DiaData" / "raw" / "MDB_5min_sampling_raw.csv"
SUBJ_JSON = BASE / "DiaData" / "processed" / "subjects_pilotA.json"
SPLIT_JSON = BASE / "DiaData" / "processed" / "subject_split_pilotA.json"
HOR_JSON = BASE / "DiaData" / "processed" / "valid_horizons_pilotA.json"
PARQUET = BASE / "DiaData" / "processed" / "hepa_segments_events_pilotA.parquet"
STATS_JSON = BASE / "DiaData" / "processed" / "build_stats_pilotA.json"

SEED = 42
K = 144
CONTEXT = 288
GAP_MAX = 12
HYPO = 70.0


def nan_runs(mask: np.ndarray):
    """Tra ve list (start, length) cac run True trong mask."""
    runs = []
    if mask.size == 0:
        return runs
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return runs
    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[idx[0]], idx[brk + 1]])
    ends = np.concatenate([idx[brk], [idx[-1]]])
    for s, e in zip(starts, ends):
        runs.append((int(s), int(e - s + 1)))
    return runs


def process_subject(df_sub: pl.DataFrame):
    """Tra ve list segment dict cho 1 subject. df_sub co cot ts(str), GlucoseCGM."""
    d = (
        df_sub.with_columns(
            pl.col("ts").str.to_datetime(time_unit="us").alias("dt"),
        )
        .with_columns(pl.col("dt").dt.round("5m").alias("dt"))
        .group_by("dt")
        .agg(pl.col("GlucoseCGM").mean())
        .sort("dt")
    )
    if d.height == 0:
        return []
    grid = pl.datetime_range(d["dt"].min(), d["dt"].max(), interval="5m", eager=True)
    g = (
        pl.DataFrame({"dt": grid})
        .join(d, on="dt", how="left")
        .sort("dt")
    )
    vals = g["GlucoseCGM"].to_numpy().astype(float)  # NaN neu thieu
    grid_np = g["dt"].to_numpy()
    n = vals.size
    if n == 0:
        return []
    isna = np.isnan(vals)
    if isna.all():
        return []
    interp_flag = np.zeros(n, dtype=bool)
    cut = np.zeros(n, dtype=bool)  # diem thuoc gap lon -> loai
    valid_idx = np.flatnonzero(~isna)
    for s, ln in nan_runs(isna):
        if ln > GAP_MAX:
            cut[s : s + ln] = True
        else:
            x = np.arange(s, s + ln)
            vals[x] = np.interp(x, valid_idx, vals[valid_idx])
            interp_flag[x] = True
    keep = ~cut
    # tach block lien tuc
    segs = []
    i = 0
    while i < n:
        if not keep[i]:
            i += 1
            continue
        j = i
        while j < n and keep[j]:
            j += 1
        segs.append((i, j))  # [i, j)
        i = j

    out = []
    for a, b in segs:
        vals_b = vals[a:b]
        flags = interp_flag[a:b]
        tstamps = grid_np[a:b]
        if vals_b.size == 0 or np.isnan(vals_b).any():
            continue
        onsets, spans = find_events(vals_b, flags)
        out.append(
            {
                "glucose_values": vals_b.astype(float),
                "is_interpolated": flags,
                "timestamps": tstamps,
                "event_onsets": onsets,
                "episode_spans": spans,
            }
        )
    return out


def find_events(vals: np.ndarray, flags: np.ndarray):
    hypo = vals < HYPO
    onsets, spans = [], []
    n = vals.size
    i = 0
    while i < n:
        if not hypo[i]:
            i += 1
            continue
        j = i
        while j < n and hypo[j]:
            j += 1
        run_len = j - i
        if run_len >= 3:
            onset = i
            end = n - 1  # mac dinh: khong hoi phuc trong segment
            k = onset + 1
            while k + 2 < n:
                if vals[k] >= HYPO and vals[k + 1] >= HYPO and vals[k + 2] >= HYPO:
                    end = k
                    break
                k += 1
            ep_flags = flags[onset : end + 1]
            frac_obs = float((~ep_flags).sum()) / max(1, ep_flags.size)
            if frac_obs >= 2.0 / 3.0:
                onsets.append(int(onset))
                spans.append([int(onset), int(end)])
            i = max(j, end + 1) if end >= j else j
        else:
            i = j
    return onsets, spans


def main():
    t0 = time.time()
    subj = json.loads(SUBJ_JSON.read_text(encoding="utf-8"))
    kept = subj["kept_subjects"]
    db_of = {}
    for db, v in subj["per_database"].items():
        for p in v["kept"]:
            db_of[p] = db

    rows = []  # moi phan tu = 1 segment
    subj_has_event = {}
    # 1 lan scan duy nhat: lay toan bo dong cua tap subsample vao RAM (~16M dong)
    print("scan subsample into RAM ...", flush=True)
    t_scan = time.time()
    kept_set = set(kept)
    all_df = (
        pl.scan_csv(str(RAW))
        .filter(pl.col("PtID").is_in(kept_set))
        .select(["PtID", "ts", "GlucoseCGM"])
        .collect(engine="streaming")
        .sort(["PtID", "ts"])
    )
    print(f"  scanned rows={all_df.height} in {time.time()-t_scan:.1f}s", flush=True)
    parts = all_df.partition_by("PtID", maintain_order=True, include_key=True)
    for si, df_sub in enumerate(parts):
        p = df_sub["PtID"][0]
        segs = process_subject(df_sub.select(["ts", "GlucoseCGM"]))
        has = any(len(s["event_onsets"]) > 0 for s in segs)
        subj_has_event[p] = bool(has)
        for gi, s in enumerate(segs):
            ts_str = (
                pl.Series("dt", s["timestamps"])
                .cast(pl.Datetime("ns"))
                .dt.to_string("%Y-%m-%dT%H:%M:%S")
                .to_list()
            )
            rows.append(
                {
                    "PtID": p,
                    "Database": db_of[p],
                    "segment_id": f"{p}__seg{gi:04d}",
                    "glucose_values": [float(v) for v in s["glucose_values"]],
                    "timestamps": ts_str,
                    "is_interpolated": [bool(v) for v in s["is_interpolated"]],
                    "event_onsets": [int(v) for v in s["event_onsets"]],
                    "episode_spans": [[int(a), int(b)] for a, b in s["episode_spans"]],
                }
            )
        if (si + 1) % 25 == 0:
            print(f"  done {si+1}/{len(kept)} subjects, segs={len(rows)}", flush=True)

    # [6] split 70/15/15 stratify (has_event x Database), seed 42
    rng = random.Random(SEED)
    strata: dict[tuple, list[str]] = {}
    for p in kept:
        strata.setdefault((db_of[p], subj_has_event[p]), []).append(p)
    train, val, test = [], [], []
    for key in sorted(strata, key=lambda k: (str(k[0]), str(k[1]))):
        pts = sorted(strata[key])
        rng.shuffle(pts)
        n = len(pts)
        n_tr = int(round(n * 0.70)) if n > 1 else 1
        n_va = int(round(n * 0.15)) if n > 2 else 0
        n_tr = min(n_tr, n)
        n_va = min(n_va, max(0, n - n_tr))
        train += pts[:n_tr]
        val += pts[n_tr : n_tr + n_va]
        test += pts[n_tr + n_va :]
    split_of = {p: "train" for p in train} | {p: "val" for p in val} | {p: "test" for p in test}
    SPLIT_JSON.write_text(
        json.dumps(
            {
                "seed": SEED,
                "ratios": [0.70, 0.15, 0.15],
                "stratify": "(has_event x Database)",
                "splits": {"train": sorted(train), "val": sorted(val), "test": sorted(test)},
                "per_subject": {
                    p: {"database": db_of[p], "has_event": subj_has_event[p], "split": split_of[p]}
                    for p in kept
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for r in rows:
        r["split"] = split_of[r["PtID"]]

    # [5b] prevalence tren TRAIN theo candidate t (luat 10b), vector hoa theo segment
    num = np.zeros(K + 1, dtype=np.int64)
    den = np.zeros(K + 1, dtype=np.int64)
    for r in rows:
        if r["split"] != "train":
            continue
        v = np.asarray(r["glucose_values"], dtype=float)
        f = np.asarray(r["is_interpolated"], dtype=bool).astype(np.int64)
        n = v.size
        if n < CONTEXT + 1:
            continue
        in_ep = np.zeros(n, dtype=bool)
        e = np.full(n, -(10**9), dtype=np.int64)
        for a, b in r["episode_spans"]:
            in_ep[a : b + 1] = True
            if b < n and b > e[b]:
                e[b] = b
        last_end = np.maximum.accumulate(e)
        idx = np.arange(n)
        cs_f = np.concatenate([[0], np.cumsum(f)])
        ctx_bad = np.zeros(n, dtype=bool)
        m_ctx = idx >= CONTEXT  # context = [i-288..i-1], can i >= 288
        ii_ctx = idx[m_ctx]
        ctx_bad[m_ctx] = (cs_f[ii_ctx] - cs_f[ii_ctx - CONTEXT]) > int(0.20 * CONTEXT)
        valid_t = m_ctx & (~in_ep) & ((idx - last_end) >= 6) & (~ctx_bad)
        o = np.zeros(n, dtype=np.int64)
        for oo in r["event_onsets"]:
            o[oo] = 1
        cs_o = np.concatenate([[0], np.cumsum(o)])
        for dt in range(1, K + 1):
            m = valid_t & (idx + dt < n)
            d = int(m.sum())
            if d == 0:
                continue
            ii = idx[m]
            hit = (cs_o[ii + dt + 1] - cs_o[ii + 1]) > 0
            den[dt] += d
            num[dt] += int(hit.sum())
    prev = {}
    for dt in range(1, K + 1):
        prev[str(dt)] = (float(num[dt]) / float(den[dt])) if den[dt] else float("nan")
    valid = [d for d in range(1, K + 1) if 0.001 <= (prev[str(d)] if prev[str(d)] == prev[str(d)] else -1) <= 0.999]
    HOR_JSON.write_text(
        json.dumps({"K": K, "prevalence_train": prev, "valid_horizons": valid}, indent=2),
        encoding="utf-8",
    )

    # [7] parquet
    df = pl.DataFrame(
        {
            "PtID": [r["PtID"] for r in rows],
            "Database": [r["Database"] for r in rows],
            "segment_id": [r["segment_id"] for r in rows],
            "split": [r["split"] for r in rows],
            "glucose_values": [r["glucose_values"] for r in rows],
            "timestamps": [r["timestamps"] for r in rows],
            "is_interpolated": [r["is_interpolated"] for r in rows],
            "event_onsets": [r["event_onsets"] for r in rows],
            "episode_spans": [r["episode_spans"] for r in rows],
        },
        schema={
            "PtID": pl.String,
            "Database": pl.String,
            "segment_id": pl.String,
            "split": pl.String,
            "glucose_values": pl.List(pl.Float64),
            "timestamps": pl.List(pl.String),
            "is_interpolated": pl.List(pl.Boolean),
            "event_onsets": pl.List(pl.Int64),
            "episode_spans": pl.List(pl.List(pl.Int64)),
        },
    )
    PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(str(PARQUET))

    # thong ke buoc 8
    n_ev = sum(len(r["event_onsets"]) for r in rows)
    stats = {
        "n_subjects": len(kept),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "n_segments": len(rows),
        "n_events": n_ev,
        "subjects_with_event": sum(1 for p in kept if subj_has_event[p]),
        "total_points": sum(len(r["glucose_values"]) for r in rows),
        "interp_frac": float(
            sum(sum(1 for x in r["is_interpolated"] if x) for r in rows)
            / max(1, sum(len(r["is_interpolated"]) for r in rows))
        ),
        "valid_horizons_n": len(valid),
        "prevalence_dt": {d: prev[str(d)] for d in [6, 12, 24, 72, 144]},
        "elapsed_s": round(time.time() - t0, 1),
    }
    STATS_JSON.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"saved parquet={PARQUET}")
    print(f"saved split={SPLIT_JSON}")
    print(f"saved horizons={HOR_JSON}")


if __name__ == "__main__":
    main()
