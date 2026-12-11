# Food Security Index Panel Reconstruction, Forecasting Benchmark, and Multi-Objective Provincial Prioritisation (Indonesia)

Code and data accompanying the article

> R. A. Rasyid, M. Faisal, D. Anggreani, Z. Feng, and T. Wahyuni, "Predicting and Prioritising
> Food-Vulnerable Provinces Using Machine Learning and Multi-Objective Optimisation," manuscript under
> review, 2026.

The repository implements an **integrated data-driven decision-support framework** with three stages:

1. **Panel reconstruction** - extraction of Indonesia's official Food Security Index (FSI, *Indeks
   Ketahanan Pangan*, IKP) from nine official PDF documents into a machine-readable panel of
   **514 districts (2018-2024; 3,598 observations)** and **34 provinces (2019-2024; 204 observations)**,
   with four automated integrity tests.
2. **Forecasting benchmark** - one-year-ahead forecasting of FSI change with seven machine learning
   models compared against a naive **persistence baseline** under rolling-origin (expanding window)
   validation, with Friedman/Nemenyi and Holm-corrected Wilcoxon tests.
3. **Multi-objective allocation and priority consistency** - a three-objective allocation programme
   (modelled residual risk, cost, inequality) solved with NSGA-II, NSGA-III and SPEA2 (pymoo), entropy
   weighting + TOPSIS compromise selection, a risk-source ablation (MLP vs persistence), and a consistency
   analysis over 360 compromise solutions.

> **Scope of the results.** No machine learning model significantly outperformed the persistence
> baseline. Optimisation gains are computational results within the allocation model under assumed
> efficacy, cost and need parameters; they are not estimates of real-world intervention impact.

## Repository structure

```
src/
  data/           download, PDF extraction, panel assembly, integrity tests
  features/       targets and rolling-origin temporal folds
  models/         ML benchmark (E1/E2/E3) and SHAP analysis
  evaluation/     statistical tests (Friedman, Nemenyi, Wilcoxon-Holm)
  optimization/   MOO problem, experiments, ablation, priority consistency
  viz/            figures (figures_en.py = English figures used in the article)
  run_pipeline.py end-to-end runner
tests/            smoke tests on synthetic data
data/
  raw/            official PDFs (not redistributed; see data/raw/README.md)
  external/       reference tables of provinces and districts (official codes)
  interim/        intermediate extraction outputs
  processed/      final panels (panel_kabkota.csv, panel_provinsi.csv, target_*.csv)
results/
  tables/         all result tables (CSV/JSON)
  figures_en/     English figures (300 dpi)
  models/         final fitted models (.pkl)
  pareto/         Pareto front of the reference scenario
docs/
  data-dictionary.md   variable dictionary and sources (in Indonesian)
```

File and column names follow Indonesian terms: *kabkota* = district/city, *provinsi* = province,
*ikp* = FSI, *kelas_ikp* = FSI priority class (1 = most vulnerable), *lampiran* = appendix,
*ablasi* = ablation, *stabilitas* = stability, *prioritas* = priority, *tahun* = year.

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.13 and the package versions pinned in `requirements.txt`.

## Reproducing the results

All commands are run from the repository root.

```bash
# 1. Full pipeline: download PDFs, extract, build panels, integrity tests, ML benchmark, SHAP, MOO
python -m src.run_pipeline              # the MOO stage alone takes ~55 min
python -m src.run_pipeline --cepat      # skip the MOO stage
python -m src.run_pipeline --dari 9     # start from stage 9 (uses the CSVs already in data/interim)

# 2. Risk-source ablation (1,080 optimisation runs, parallel)
python -m src.optimization.ablation --workers 4

# 3. Priority consistency over 360 compromise solutions
python -m src.optimization.stability --workers 4

# 4. English figures used in the article
python -m src.viz.figures_en

# Smoke tests (synthetic data, a few seconds)
python -m tests.smoke_ml
python -m tests.smoke_moo
```

Because the processed panels and intermediate CSVs are included, stages 1-8 (download and PDF
extraction) can be skipped by starting at stage 9. Re-running stages 9-15 from this repository
reproduces the packaged panels and result tables exactly.

**Windows notes.** Scripts print non-ASCII characters (for example the minus sign "−"); on a Windows
console set `PYTHONUTF8=1` first (PowerShell: `$env:PYTHONUTF8="1"`). The SHAP stage
(`src.models.explain`) computes permutation importance in parallel on all cores; on machines with
limited memory, cap the number of workers with `LOKY_MAX_CPU_COUNT=2`.

### Main outputs

| Output file (`results/tables/`) | Content |
|---|---|
| `tab2_model_comparison_kabkota.csv`, `tab2b_metrik_per_fold_kabkota.csv` | District-level benchmark (E1) |
| `tab3_model_comparison_provinsi.csv` | Province-level benchmark (E3) |
| `tab4_lintas_skala.csv` | Cross-scale transferability (E2) |
| `tab5_uji_statistik_kabkota.json`, `tab5b_uji_statistik_provinsi.json` | Friedman, Nemenyi and Holm-corrected Wilcoxon tests |
| `tab9_shap_*.csv`, `tab9b_koefisien_*.csv` | SHAP contributions and linear coefficients |
| `tab6_metrik_moo.csv`, `tab6b_ringkasan_moo.csv`, `tab6c_uji_algoritma.csv` | Pareto front quality (hypervolume, IGD+, spacing) and algorithm tests |
| `tab7_sensitivitas_skenario.csv`, `ringkasan_moo.json` | Compromise solutions vs risk-proportional baseline across 12 scenarios |
| `tab8_prioritas_provinsi.csv` | Reference-scenario allocation and rank shifts |
| `tab10_ablasi_risiko.csv`, `tab10b_ablasi_selisih.csv`, `tab10c_ablasi_alokasi.csv`, `ringkasan_ablasi.json` | Risk-source ablation (MLP vs persistence) |
| `tab11_alokasi_per_seed.csv`, `tab11b_stabilitas_prioritas.csv` | Allocations of all 360 compromise solutions and provincial consistency groups |
| `pred_kabkota.csv`, `pred_provinsi.csv` | Out-of-sample predictions |

## Key design choices

- **Forecast target:** features at year *t* predict FSI at *t+1*; models learn the change
  Delta = FSI(t+1) - FSI(t). The persistence baseline corresponds to Delta = 0.
- **Validation:** year-based rolling origin; all preprocessing is fitted on training folds only.
- **Significance tests** are exploratory because spatial and temporal dependence is not modelled.
- **Optimisation parameters** (efficacy 0.4/0.6/0.8, uniform or heterogeneous unit cost, uniform or
  proportional need, capacity 0.15 per province, minimum allocation for priority classes 1-2) are
  scenario assumptions, not estimates from programme data.
- **Seeds:** MOO runs use seeds 0-14, population 120 and 300 generations for every scenario.

## Licence

- Code (`src/`, `tests/`): MIT licence, see [`LICENSE`](LICENSE).
- Data and results (`data/`, `results/`): CC BY 4.0, see [`LICENSE-DATA.md`](LICENSE-DATA.md).
  The FSI values originate from official publications of Bapanas and the Ministry of Agriculture.

## Citation

Please cite the article above when using this code or data. Citation metadata are provided in
[`CITATION.cff`](CITATION.cff).
