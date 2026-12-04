# Turbofan Engine Failure and RUL Prediction (NASA C-MAPSS FD001)

Applied Machine Learning course project, University of Vaasa, 2026. Supervisor: Petri Välisuo.

Authors of the course report: Kalana Wijekoon Mudiyanselage Gamagedara, Navaratnaraja Hariharan,
Charith Augastheenuge Don, Egodahettiarachchige Dona Sasini and Luqman Akhtar.
Authors of the arXiv version: Kalana Wijekoon Mudiyanselage Gamagedara and Navaratnaraja Hariharan.

A leakage-free machine learning pipeline that answers three questions on NASA's simulated turbofan data (FD001):

1. **RQ1** – Can unsupervised clustering (k-means, Gaussian mixture) find engine health states without labels?
2. **RQ2** – How reliably can classifiers warn that an engine will fail within 30 cycles?
3. **RQ3** – How accurately can classical regressors estimate the remaining useful life (RUL)?

## Folder structure

| Path | What it is |
|---|---|
| `data/` | FD001 train, test and true-RUL files, plus NASA's readme |
| `src/rul_pipeline.py` | **The complete analysis.** Writes every figure and table |
| `notebooks/rul_fd001_paper.ipynb` | The same analysis as an executed Jupyter notebook (with outputs) |
| `outputs/figures/` | Figures 1–9 as vector PDF and 300 dpi PNG |
| `outputs/tables/` | Results as CSV, plus `results.json`, the single source of every number in the paper |
| `report_univaasa/` | The course paper in the University of Vaasa Word template (`.docx` and `.pdf`) |
| `paper_arxiv/` | LaTeX version of the paper for arXiv (`main.tex`, `figures/`, submission guide) |
| `paper_arxiv_submission.zip` | Ready-to-upload archive of `main.tex` and the figures |
| `src/content.py` | Text of the paper (shared by the Word and LaTeX versions) |
| `src/build_documents.py`, `src/docx_xml.py` | Build the Word report and the LaTeX paper from `results.json` |
| `src/py_to_ipynb.py` | Turns `rul_pipeline.py` into the notebook |
| `rul_fd001_full.ipynb`, `figures/` | First version of the project (kept for comparison) |

## How to reproduce

```bash
pip install -r requirements.txt
python src/rul_pipeline.py            # about 6-9 minutes; writes outputs/
python src/build_documents.py         # rebuilds report_univaasa/ and paper_arxiv/ (Word needed for the PDF export)
python src/build_documents.py --no-word   # without Microsoft Word: writes the .docx and main.tex only
```

To regenerate the notebook: `python src/py_to_ipynb.py`, then
`jupyter nbconvert --to notebook --execute --inplace notebooks/rul_fd001_paper.ipynb`.

All random processes use the seed 42, so the numbers are reproduced exactly.

## Method in short

- Seven constant sensors are dropped; the 14 others are min-max scaled with training-engine statistics only.
- RUL target capped at 125 cycles (piecewise-linear target, Heimes 2008).
- Rolling mean and standard deviation per engine; the window length (W = 30) is chosen by cross-validation.
- All hyperparameters tuned with 5-fold cross-validation **grouped by engine** (no engine in both fit and validation folds).
- 95 % confidence intervals with an engine-level bootstrap; baselines included for every task.

## Main results (100 test engines)

| Task | Best model (selected on CV) | Result |
|---|---|---|
| Clustering (RQ1) | k-means, k = 3 | Clusters ordered by life: mean RUL 156 / 104 / 22 cycles; ARI with GMM 0.69 |
| Failure within 30 cycles (RQ2) | Gradient boosting | F1 0.960 [0.89, 1.00]; 1 of 25 failures missed, 1 false alarm in 75 |
| RUL regression (RQ3) | Gradient boosting | RMSE 17.50 [14.70, 20.10], MAE 12.95, R² 0.82, NASA score 719 |
| Safety margin | 5 cycles, chosen on grouped CV | NASA score 719 → 567, late predictions 58 % → 39 %, RMSE 17.58 |

First version of the project: random forest, RMSE 19.05.

## Data source

Saxena, A., & Goebel, K. (2008). *Turbofan engine degradation simulation data set* [Data set]. NASA Ames Prognostics Data Repository.
