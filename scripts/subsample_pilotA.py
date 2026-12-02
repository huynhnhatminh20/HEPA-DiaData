"""Subsample pilot A: 12% subject, stratify theo Database, seed 42.

Input : DiaData/raw/MDB_5min_sampling_raw.csv  (cols: ts, PtID, GlucoseCGM, Database)
Output: DiaData/processed/subjects_pilotA.json
  { seed, frac, per_database: {db: {n_total, n_kept, kept:[PtID]}},
    kept_subjects: [...], stats: {n_subjects_kept, total_rows, missing_frac} }

Toan bo cac buoc sau chi chay tren tap subsample nay.
"""
import json
import random
import time
from pathlib import Path

import polars as pl

BASE = Path(r"C:\Users\ASUS\HEPA")
RAW = BASE / "DiaData" / "raw" / "MDB_5min_sampling_raw.csv"
OUT = BASE / "DiaData" / "processed" / "subjects_pilotA.json"

SEED = 42
FRAC = 0.12


def main():
    t0 = time.time()
    rng = random.Random(SEED)

    # 1) unique (PtID, Database) -- nhe (1720 dong)
    pairs = (
        pl.scan_csv(str(RAW))
        .select(["PtID", "Database"])
        .unique()
        .collect(engine="streaming")
        .to_dicts()
    )
    by_db: dict[str, list[str]] = {}
    for r in pairs:
        by_db.setdefault(r["Database"], []).append(r["PtID"])
    for db in by_db:
        by_db[db] = sorted(by_db[db])

    # 2) stratified sample moi Database
    kept_by_db: dict[str, list[str]] = {}
    for db in sorted(by_db):
        pts = by_db[db]
        n_total = len(pts)
        n_kept = max(1, int(round(n_total * FRAC)))
        n_kept = min(n_kept, n_total)
        kept_by_db[db] = sorted(rng.sample(pts, n_kept))

    kept = sorted(p for pts in kept_by_db.values() for p in pts)

    # 3) dem so dong + missing tren tap subsample (1 lan scan streaming)
    kept_set = set(kept)
    agg = (
        pl.scan_csv(str(RAW))
        .filter(pl.col("PtID").is_in(kept_set))
        .select(
            pl.len().alias("n_rows"),
            pl.col("GlucoseCGM").null_count().alias("n_missing"),
        )
        .collect(engine="streaming")
        .to_dicts()[0]
    )
    n_rows = int(agg["n_rows"])
    n_missing = int(agg["n_missing"])
    missing_frac = n_missing / n_rows if n_rows else float("nan")

    out = {
        "seed": SEED,
        "frac": FRAC,
        "source_file": "MDB_5min_sampling_raw.csv",
        "per_database": {
            db: {"n_total": len(by_db[db]), "n_kept": len(kept_by_db[db]), "kept": kept_by_db[db]}
            for db in sorted(by_db)
        },
        "kept_subjects": kept,
        "stats": {
            "n_subjects_kept": len(kept),
            "n_subjects_total": sum(len(v) for v in by_db.values()),
            "total_rows": n_rows,
            "missing_frac_glucosecgm": missing_frac,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"subjects_kept={len(kept)}/{sum(len(v) for v in by_db.values())}")
    print(f"total_rows={n_rows}")
    print(f"missing_GlucoseCGM={missing_frac:.4%}")
    for db in sorted(by_db):
        print(f"  {db}: kept {len(kept_by_db[db])}/{len(by_db[db])}")
    print(f"elapsed_s={time.time()-t0:.1f}")
    print(f"saved={OUT}")


if __name__ == "__main__":
    main()
