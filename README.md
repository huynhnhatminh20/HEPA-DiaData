# HEPA-DiaData: Pilot A Evaluation on T1D Hypoglycemia Prediction

A controlled, low-compute pilot study (**Pilot A**) evaluating the **HEPA** (Horizon-based Event Prediction Architecture; arXiv:2605.11130, upstream repo [`Forgis-Labs/HEPA`](https://github.com/Forgis-Labs/HEPA)) on continuous glucose monitoring (CGM) data from **DiaData** (Type 1 Diabetes, 5-minute sampling) for multi-horizon hypoglycemia onset prediction.

> **Summary Finding (Negative Result):** On this 12% stratified pilot (206 subjects, 1 seed), JEPA-style pretraining + event-head finetuning underperforms both a training-free **Persistence** baseline and a supervised **LSTM** baseline on mean horizon AUROC (`h-AUROC`). Per pre-registered decision criteria, the study was **stopped at Pilot A** and not scaled to full-dataset / MAE comparisons.

---

## 1. Experimental Setup

| Component | Specification |
| :--- | :--- |
| **Dataset** | DiaData V3.0 (`MDB_5min_sampling_raw.csv`, 13 T1D databases, 1,720 subjects total; sourced via Kaggle mirror `beyzacinar22/diadata`) |
| **Pilot Subsample** | 12% stratified by `Database` (seed 42): **206 subjects**, 14,240 segments, 26,789 hypoglycemia episodes |
| **Event Definition** | Hypoglycemia onset = first point of ≥ 3 consecutive readings `< 70 mg/dL`; episode ends at first point of ≥ 3 consecutive readings `≥ 70 mg/dL`; retained if ≥ 2/3 points are non-interpolated |
| **Split** | Subject-disjoint 70 / 15 / 15 stratified by `(has_event × Database)`: **145 / 31 / 30** subjects (train / val / test) |
| **Input & Horizons** | Causal context window: 288 steps (24 h, `[i-288..i-1]`, excluding `t`), 1 raw glucose channel (z-scored on train + RevIN), patch size `P=16` (18 tokens); dense horizons `Δt ∈ {1..144}` (5 min to 12 h) |
| **Leakage Controls** | Candidate `t` must lie outside any active episode, ≥ 6 steps (30 min) after previous episode end, ≤ 20% interpolated points in context, and full 144-step horizon within segment (`N_test = 763,658`) |
| **Primary Metric** | Mean per-horizon AUROC (`h-AUROC`) over all valid horizons (`144/144` valid; train prevalence `0.0170` at `Δt=6` to `0.2992` at `Δt=144`) |

---

## 2. Results (Pilot A, Seed 0)

| Model / Check | Pre-registered Gate | Val `h-AUROC` | Test `h-AUROC` | Status |
| :--- | :--- | :---: | :---: | :---: |
| **Negative Control** (cross-subject shuffled labels, frozen fresh encoder) | `≤ 0.55` | — | **0.5120** | **PASS** |
| **HEPA** (pretrain 25 ep, early-stop ep 14; finetune 86 ep, best ep 75) | Beat Persistence clearly | 0.5988 | **0.6099** | **FAIL** (`-0.0485` vs Persistence) |
| **Persistence** (training-free, score = `-glucose[i-1]`) | Baseline | — | **0.6584** | Strong short-horizon baseline |
| **LSTM** (2-layer 128-unit + HEPA `HorizonPredictor`/`EventHead`) | HEPA beat LSTM by `> 0.05` | **0.7547** *(ep 0 interim)* | *Pending pull* | **FAIL** (early stop decision) |

### Horizon Breakdown (Test AUROC)
* **Persistence** exhibits a steep short-horizon decay (`h=6` [30 min]: `0.9175`, `h=12` [1 h]: `0.8473`, `h=24` [2 h]: `0.7452`, `h=72` [6 h]: `0.6154`, `h=144` [12 h]: `0.5812`).
* Because current glucose proximity to `70 mg/dL` dominates near-term hypoglycemia risk, JEPA latent pretraining did not add value over direct supervised or persistence signals in this pilot configuration.

---

## 3. Repository Structure

```text
├── adapters/                  # CGM dataset adapter compatible with Forgis-Labs/HEPA
│   └── cgm_adapter.py
├── DiaData/processed/         # Pilot A JSON artifacts (splits, stats, valid horizons, baseline metrics)
├── docs/
│   └── Session_HEPA_pilotA.md # Full chronological lab notebook & deviations from paper
├── kaggle_kernel/             # Kaggle T4 notebook & metadata for HEPA pretrain/finetune
├── kaggle_kernel_lstm/        # Kaggle T4 notebook & metadata for Persistence + LSTM baseline
├── notebooks/                 # Source Kaggle notebook
└── scripts/                   # Subsampling, segmentation, negative control, training & baselines
```

*Note: Raw DiaData CSVs (~6.7 GB, CC BY-NC 4.0), processed `.parquet` files, and model checkpoints (`.pt`) are excluded via `.gitignore`.*

---

## 4. Reproduction Notes

1. Clone upstream HEPA into `HEPA-repo/` and install:
   ```bash
   git clone https://github.com/Forgis-Labs/HEPA.git HEPA-repo
   pip install -e HEPA-repo
   ```
2. Download `MDB_5min_sampling_raw.csv` from Zenodo (`DOI: 10.5281/zenodo.16874128`) or Kaggle (`beyzacinar22/diadata`) into `DiaData/raw/`.
3. Build pilot subsample and segments:
   ```bash
   python scripts/subsample_pilotA.py
   python scripts/build_segments_events_pilotA.py
   ```
4. Run negative control, baselines, and HEPA training (see [docs/Session_HEPA_pilotA.md](docs/Session_HEPA_pilotA.md) for exact commands and Kaggle T4 setup).

---

## 5. Limitations
* Single seed (`seed=0`), 12% subject subsample, fixed `K=144`, single raw glucose channel (no derivatives), and no MAE baseline (deferred to Stage B, which was cancelled after Pilot A failed gates).
* Two tiny strata (`D1NAMO`, `T1GDUJA`) had only 1 sampled subject and therefore appear only in the training split.
