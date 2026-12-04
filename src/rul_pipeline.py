# %% [markdown]
# # Turbofan engine remaining useful life (RUL) prediction on NASA C-MAPSS FD001
#
# Applied Machine Learning course project, University of Vaasa.
#
# This script is the single source of every number, table and figure used in the
# report (`report_univaasa/`) and in the paper (`paper_arxiv/`). It is written in
# "percent" cell format: it runs top to bottom as a plain script
# (`python src/rul_pipeline.py`) and it is also converted into the notebook
# `notebooks/rul_fd001_paper.ipynb` by `src/py_to_ipynb.py`.
#
# Pipeline: load data -> label RUL -> select sensors -> scale -> rolling features
# (window chosen by grouped cross-validation) -> explore (PCA, t-SNE) ->
# cluster health states (k-means, GMM) -> classify "failure within N cycles"
# (six models, grouped CV tuning) -> regress RUL (five models) -> uncertainty
# (engine-level bootstrap) -> feature importance (permutation and impurity).
#
# Outputs: `outputs/figures/*.pdf|png` and `outputs/tables/*.csv|json`.

# %% [markdown]
# ## Step 1: Imports, settings and figure style
#
# All random processes use one seed so that every run gives identical numbers.
# Figures are drawn at the final printed width (15 cm text width of the
# University of Vaasa template, 3 cm margins on A4) with 9-10 pt text, so that the
# text in the figures is about the same size as the body text when inserted at 100 %.

# %%
import json
import os
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; works without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, average_precision_score,
                             confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_recall_curve,
                             r2_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import (GridSearchCV, GroupKFold,
                                     GroupShuffleSplit, cross_val_predict,
                                     cross_val_score)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
T0 = time.time()

# Paths are resolved from this file, so the script runs from any working folder.
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent
if not (ROOT / "data").exists():  # notebook started from the project root
    ROOT = Path.cwd()
DATA = ROOT / "data"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# Figure style: Calibri to match the report body text, 9-10 pt, light grid.
TEXT_W = 5.9  # inches = 15 cm text width
plt.rcParams.update({
    "font.family": ["Calibri", "DejaVu Sans"],
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.edgecolor": "#6b6b6b",
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType fonts (arXiv-safe)
})
# Colour-blind checked categorical palette (fixed order, never cycled) and a
# single-hue sequential ramp for RUL (dark = close to failure).
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GREY = "#8c8c8c"
RUL_CMAP = LinearSegmentedColormap.from_list(
    "rul", ["#0e3d7e", "#2370cd", "#519ced", "#9dc8f7", "#cce3fd"])


def save(fig, name):
    """Save a figure as vector PDF (LaTeX paper) and 300 dpi PNG (Word report)."""
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


RESULTS = {}  # every number quoted in the report is collected here

# %% [markdown]
# ## Step 2: Load the data
#
# The text files have no header: engine id, cycle, three operational settings and
# 21 sensor channels (Saxena et al., 2008). `train` holds 100 engines run to
# failure, `test` holds 100 other engines whose records stop at an unknown time
# before failure, and `RUL_FD001.txt` gives the true RUL at each test engine's
# last recorded cycle.

# %%
cols = ["engine", "cycle", "setting1", "setting2", "setting3"] + [f"s{i}" for i in range(1, 22)]
train = pd.read_csv(DATA / "train_FD001.txt", sep=r"\s+", header=None, names=cols)
test = pd.read_csv(DATA / "test_FD001.txt", sep=r"\s+", header=None, names=cols)
rul_test = pd.read_csv(DATA / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])

assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0, "missing values"
life = train.groupby("engine")["cycle"].max()
obs = test.groupby("engine")["cycle"].max()
RESULTS["data"] = {
    "train_rows": int(len(train)), "test_rows": int(len(test)), "n_columns": int(train.shape[1]),
    "train_engines": int(train.engine.nunique()), "test_engines": int(test.engine.nunique()),
    "life_min": int(life.min()), "life_mean": round(float(life.mean()), 1),
    "life_median": float(life.median()), "life_max": int(life.max()),
    "obs_min": int(obs.min()), "obs_mean": round(float(obs.mean()), 1), "obs_max": int(obs.max()),
    "true_rul_min": int(rul_test.RUL.min()), "true_rul_mean": round(float(rul_test.RUL.mean()), 1),
    "true_rul_max": int(rul_test.RUL.max()),
    "missing_values": 0,
}
print(json.dumps(RESULTS["data"], indent=1))

# %% [markdown]
# ## Step 3: RUL labels, sensor selection and scaling
#
# * **RUL label.** A training engine fails at its last cycle, so
#   RUL = last cycle - current cycle. For the test engines the true RUL at the last
#   cycle is given; adding the cycles that remain to the end of the record gives a
#   label for every test cycle, which allows a second, larger test evaluation.
# * **Sensor selection.** Channels with a standard deviation below 0.01 (raw units)
#   are constant in FD001, which has one operating condition and one fault mode
#   (HPC degradation), so they cannot carry degradation information. The three
#   operational settings are only noise around one flight condition and are also
#   left out. The Spearman correlation with RUL is reported for every channel.
# * **Scaling.** Min-max scaling is fitted on the training engines only and then
#   applied to the test engines, so that no test information leaks into training
#   (Kaufman et al., 2012).

# %%
train["RUL"] = train.groupby("engine")["cycle"].transform("max") - train["cycle"]
last_cycle = test.groupby("engine")["cycle"].transform("max")
test["RUL"] = test["engine"].map(dict(zip(range(1, 101), rul_test.RUL))) + (last_cycle - test["cycle"])

SENSOR_INFO = {  # symbol, description, unit (Saxena et al., 2008, Table 2)
    "s1": ("T2", "Total temperature at fan inlet", "°R"),
    "s2": ("T24", "Total temperature at LPC outlet", "°R"),
    "s3": ("T30", "Total temperature at HPC outlet", "°R"),
    "s4": ("T50", "Total temperature at LPT outlet", "°R"),
    "s5": ("P2", "Pressure at fan inlet", "psia"),
    "s6": ("P15", "Total pressure in bypass duct", "psia"),
    "s7": ("P30", "Total pressure at HPC outlet", "psia"),
    "s8": ("Nf", "Physical fan speed", "rpm"),
    "s9": ("Nc", "Physical core speed", "rpm"),
    "s10": ("epr", "Engine pressure ratio (P50/P2)", "–"),
    "s11": ("Ps30", "Static pressure at HPC outlet", "psia"),
    "s12": ("phi", "Ratio of fuel flow to Ps30", "pps/psi"),
    "s13": ("NRf", "Corrected fan speed", "rpm"),
    "s14": ("NRc", "Corrected core speed", "rpm"),
    "s15": ("BPR", "Bypass ratio", "–"),
    "s16": ("farB", "Burner fuel-air ratio", "–"),
    "s17": ("htBleed", "Bleed enthalpy", "–"),
    "s18": ("Nf_dmd", "Demanded fan speed", "rpm"),
    "s19": ("PCNfR_dmd", "Demanded corrected fan speed", "rpm"),
    "s20": ("W31", "HPT coolant bleed", "lbm/s"),
    "s21": ("W32", "LPT coolant bleed", "lbm/s"),
}
sensors = [f"s{i}" for i in range(1, 22)]
stds = train[sensors].std()
constant = stds[stds < 0.01].index.tolist()
features = [s for s in sensors if s not in constant]

rows = []
for s in sensors:
    rho = spearmanr(train[s], train["RUL"]).correlation if s not in constant else np.nan
    sym, desc, unit = SENSOR_INFO[s]
    rows.append({"channel": s, "symbol": sym, "description": desc, "unit": unit,
                 "std": stds[s], "spearman_rho": rho, "kept": s in features})
sensor_table = pd.DataFrame(rows)
sensor_table.to_csv(TAB / "sensor_table.csv", index=False)
RESULTS["sensors"] = {"dropped": constant, "kept": features, "n_kept": len(features)}
print(sensor_table.round(4).to_string(index=False))

scaler = MinMaxScaler().fit(train[features])  # fitted on training engines only
train[features] = scaler.transform(train[features])
test[features] = scaler.transform(test[features])

# %% [markdown]
# ## Step 4: Rolling-window features
#
# Single readings are noisy. For each kept sensor a rolling mean (smoothed level)
# and a rolling standard deviation (local instability) over the last `W` cycles of
# the same engine are added, so a window never mixes two engines and never looks
# into the future. `W` is chosen in Step 9 by grouped cross-validation on the
# training engines only.

# %%
def add_rolling(df, win):
    """Trailing rolling mean and std of each sensor."""
    df = df.sort_values(["engine", "cycle"]).copy()
    g = df.groupby("engine")[features]  # never mixes engines
    r_mean = g.rolling(win, min_periods=1).mean()
    # std of one value is NaN: set to 0 (no variation yet)
    r_std = g.rolling(win, min_periods=1).std().fillna(0.0)
    r_mean = r_mean.reset_index(level=0, drop=True)
    r_std = r_std.reset_index(level=0, drop=True)
    r_mean.columns = [c + "_mean" for c in features]
    r_std.columns = [c + "_std" for c in features]
    return pd.concat([df, r_mean, r_std], axis=1)


feats_all = features + [c + "_mean" for c in features] + [c + "_std" for c in features]
CAP = 125  # piecewise-linear target (Heimes, 2008; Li et al., 2018), see Step 11

# %% [markdown]
# ## Step 5: Sensor trends towards failure
#
# For every kept sensor the median and the inter-quartile range across the 100
# training engines are plotted against the remaining cycles. A narrow band that
# moves steadily towards failure marks a sensor that carries degradation information.

# %%
fig, axes = plt.subplots(4, 4, figsize=(TEXT_W, 6.6), sharex=True)
axes = axes.ravel()
bins = train[train.RUL <= 250]
for ax, s in zip(axes, features):
    q = bins.groupby("RUL")[s].quantile([0.25, 0.5, 0.75]).unstack()
    ax.fill_between(q.index, q[0.25], q[0.75], color="#9dc8f7", lw=0, label="IQR")
    ax.plot(q.index, q[0.5], color="#1757ac", lw=1.2, label="Median")
    ax.set_title(f"{s} ({SENSOR_INFO[s][0]})", pad=2)
    ax.set_xlim(250, 0)  # time runs towards failure from left to right
    ax.set_ylim(0, 1)
    ax.set_xticks([250, 200, 150, 100, 50, 0], ["250", "", "150", "", "50", "0"])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "", "0.5", "", "1"])
    ax.tick_params(length=2, pad=1)
for ax in axes[len(features):]:
    ax.axis("off")
axes[0].legend(loc="upper left", frameon=False, handlelength=1.2)
fig.supxlabel("Remaining useful life (cycles)", fontsize=10)
fig.supylabel("Normalised sensor value", fontsize=10)
fig.tight_layout(h_pad=0.4, w_pad=0.3)
save(fig, "fig01_sensor_trends")

# %% [markdown]
# ## Step 6: PCA
#
# PCA (Jolliffe & Cadima, 2016) is fitted on the 14 scaled sensors. The cumulative
# explained variance shows how many directions are needed; the projection on the
# first two components, coloured by RUL, shows whether degradation forms one
# dominant direction.

# %%
pca_full = PCA().fit(train[features])
cum = np.cumsum(pca_full.explained_variance_ratio_)
n95 = int(np.argmax(cum >= 0.95)) + 1
pca2 = PCA(n_components=2, random_state=SEED).fit(train[features])
Z = pca2.transform(train[features])
pc1_corr = spearmanr(Z[:, 0], train["RUL"]).correlation
RESULTS["pca"] = {"n_for_95": n95, "pc1_var": float(pca2.explained_variance_ratio_[0]),
                  "pc2_var": float(pca2.explained_variance_ratio_[1]),
                  "pc1_spearman_rul": float(pc1_corr)}
print(RESULTS["pca"])

fig, ax = plt.subplots(1, 2, figsize=(TEXT_W, 2.6), gridspec_kw={"width_ratios": [1, 1.25]})
ax[0].plot(range(1, len(cum) + 1), cum, marker="o", ms=4, color=CAT[0], lw=1.5)
ax[0].axhline(0.95, color=GREY, ls="--", lw=1)
ax[0].annotate(f"{n95} components reach 95 %", (n95, 0.95), xytext=(4.5, 0.80),
               fontsize=9, arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
ax[0].set_xlabel("Number of principal components")
ax[0].set_ylabel("Cumulative explained variance")
ax[0].set_title("(a) Explained variance")
order = np.argsort(-train["RUL"].values)  # draw near-failure points last (on top)
sc = ax[1].scatter(Z[order, 0], Z[order, 1], c=train["RUL"].values[order].clip(max=250),
                   cmap=RUL_CMAP, s=2, lw=0, rasterized=True)
# one decimal, as in the text of the report (e.g. 69.6 %)
ax[1].set_xlabel(f"PC1 ({100 * pca2.explained_variance_ratio_[0]:.1f} % of variance)")
ax[1].set_ylabel(f"PC2 ({100 * pca2.explained_variance_ratio_[1]:.1f} %)")
ax[1].set_title("(b) Projection, coloured by RUL")
cb = fig.colorbar(sc, ax=ax[1], pad=0.02)
cb.set_label("RUL (cycles, clipped at 250)")
fig.tight_layout()
save(fig, "fig02_pca")

# %% [markdown]
# ## Step 7: t-SNE
#
# t-SNE (van der Maaten & Hinton, 2008) keeps local neighbourhoods and can show
# non-linear structure that PCA misses. UMAP was planned, but its dependency
# `numba` could not be installed on the university laptop; t-SNE serves the same
# purpose. A random subsample of 4,000 rows keeps the run time short.

# %%
sub = train.sample(4000, random_state=SEED)
emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED).fit_transform(sub[features])
fig, ax = plt.subplots(figsize=(TEXT_W * 0.62, 3.0))
o = np.argsort(-sub["RUL"].values)
sc = ax.scatter(emb[o, 0], emb[o, 1], c=sub["RUL"].values[o].clip(max=250), cmap=RUL_CMAP,
                s=4, lw=0, rasterized=True)
cb = fig.colorbar(sc, ax=ax, pad=0.02)
cb.set_label("RUL (cycles, clipped at 250)")
ax.set_xlabel("t-SNE dimension 1")
ax.set_ylabel("t-SNE dimension 2")
fig.tight_layout()
save(fig, "fig03_tsne")

# %% [markdown]
# ## Step 8: Clustering health states (k-means and GMM)
#
# Clustering uses only the scaled sensors, never the RUL. The number of clusters is
# examined with the silhouette score (Rousseeuw, 1987) for k-means (Lloyd, 1982) and
# with the Bayesian information criterion (BIC) for the Gaussian mixture model
# fitted by EM (Dempster et al., 1977). The mean RUL of each cluster is then used
# to check, after the fact, whether the clusters are ordered along engine life.

# %%
X_c = train[features].values
idx = np.random.RandomState(SEED).choice(len(X_c), 5000, replace=False)
ks = list(range(2, 9))
sil = [silhouette_score(X_c[idx], KMeans(k, n_init=10, random_state=SEED).fit_predict(X_c[idx]))
       for k in ks]
bic = [GaussianMixture(k, covariance_type="full", random_state=SEED).fit(X_c).bic(X_c) for k in ks]

K = 3  # healthy / degrading / near failure (justified in the report)
km = KMeans(K, n_init=10, random_state=SEED).fit(X_c)
gmm = GaussianMixture(K, covariance_type="full", random_state=SEED).fit(X_c)
train["km"], train["gmm"] = km.labels_, gmm.predict(X_c)


def reorder(col):
    """Renumber clusters by decreasing mean RUL: 0 = healthiest."""
    order_ = train.groupby(col)["RUL"].mean().sort_values(ascending=False).index
    train[col] = train[col].map({old: new for new, old in enumerate(order_)})


reorder("km")
reorder("gmm")
clu = pd.DataFrame({
    "kmeans_mean_rul": train.groupby("km")["RUL"].mean(),
    "kmeans_share": train["km"].value_counts(normalize=True).sort_index(),
    "gmm_mean_rul": train.groupby("gmm")["RUL"].mean(),
    "gmm_share": train["gmm"].value_counts(normalize=True).sort_index(),
})
clu.to_csv(TAB / "clusters.csv")
RESULTS["clustering"] = {
    "k": ks, "silhouette": [round(s, 3) for s in sil], "bic": [round(b, 0) for b in bic],
    "best_k_silhouette": int(ks[int(np.argmax(sil))]), "best_k_bic": int(ks[int(np.argmin(bic))]),
    "ari_kmeans_gmm": round(adjusted_rand_score(train["km"], train["gmm"]), 3),
    "spearman_cluster_rul_kmeans": round(spearmanr(train["km"], train["RUL"]).correlation, 3),
    "spearman_cluster_rul_gmm": round(spearmanr(train["gmm"], train["RUL"]).correlation, 3),
    "table": clu.round(3).reset_index().rename(columns={"index": "cluster"}).to_dict("records"),
}
print(clu.round(2))
print({k: v for k, v in RESULTS["clustering"].items() if k != "table"})

names = ["Healthy", "Degrading", "Near failure"]
fig, ax = plt.subplots(2, 2, figsize=(TEXT_W, 4.8))
ax[0, 0].plot(ks, sil, marker="o", ms=4, color=CAT[0], lw=1.5)
ax[0, 0].axvline(K, color=GREY, ls="--", lw=1)
ax[0, 0].set_xlabel("Number of clusters k")
ax[0, 0].set_ylabel("Silhouette score")
ax[0, 0].set_title("(a) k-means: silhouette")
ax[0, 1].plot(ks, np.array(bic) / 1e3, marker="o", ms=4, color=CAT[1], lw=1.5)
ax[0, 1].axvline(K, color=GREY, ls="--", lw=1)
ax[0, 1].set_xlabel("Number of components k")
ax[0, 1].set_ylabel("BIC (thousands, lower is better)")
ax[0, 1].set_title("(b) GMM: BIC")
for c in range(K):
    m = train["km"].values == c
    ax[1, 0].scatter(Z[m, 0], Z[m, 1], s=1.5, lw=0, color=CAT[c], label=names[c], rasterized=True)
ax[1, 0].set_xlabel("PC1")
ax[1, 0].set_ylabel("PC2")
ax[1, 0].set_title("(c) k-means clusters in PCA space")
ax[1, 0].legend(markerscale=6, frameon=True, framealpha=0.95, edgecolor="none", loc="upper left",
                handletextpad=0.2, borderpad=0.3)
data_box = [train.loc[train[col] == c, "RUL"] for c in range(K) for col in ("km", "gmm")]
pos = [1, 1.8, 3, 3.8, 5, 5.8]
bp = ax[1, 1].boxplot(data_box, positions=pos, widths=0.6, patch_artist=True, showfliers=False,
                      medianprops=dict(color="black", lw=1))
for i, b in enumerate(bp["boxes"]):
    b.set_facecolor(CAT[i // 2])
    b.set_alpha(1.0 if i % 2 == 0 else 0.45)
    b.set_edgecolor("#404040")
ax[1, 1].set_xticks([1.4, 3.4, 5.4], names)
ax[1, 1].set_ylabel("RUL (cycles)")
ax[1, 1].set_title("(d) RUL per cluster")
ax[1, 1].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=GREY), plt.Rectangle((0, 0), 1, 1, fc=GREY, alpha=0.45)],
                labels=["k-means", "GMM"], frameon=False, loc="upper right")
fig.tight_layout()
save(fig, "fig04_clustering")

# %% [markdown]
# ## Step 9: Choice of the rolling window by grouped cross-validation
#
# `GroupKFold` keeps all cycles of an engine in the same fold. Without grouping,
# neighbouring cycles of one engine would sit in both the training and the
# validation fold and the score would be too optimistic (Roberts et al., 2017).
# A fixed random forest regressor is scored for each candidate window; the window
# with the lowest cross-validated RMSE is used from here on. The largest candidate
# is 30 cycles because the shortest test record has 31 cycles, so every test
# engine can fill the window at its last cycle. The test set is not touched in
# this step.

# %%
gkf = GroupKFold(n_splits=5)
WINDOWS = [1, 5, 10, 15, 20, 30]
win_rmse = {}
for w in WINDOWS:
    tr_w = add_rolling(train[["engine", "cycle", "RUL"] + features], w)
    rf_w = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5,
                                 n_jobs=-1, random_state=SEED)
    sc_w = cross_val_score(rf_w, tr_w[feats_all], tr_w["RUL"].clip(upper=CAP), groups=tr_w["engine"],
                           cv=gkf, scoring="neg_root_mean_squared_error")
    win_rmse[w] = (float(-sc_w.mean()), float(sc_w.std()))
    print(f"window {w:2d}: CV RMSE = {-sc_w.mean():.2f} ± {sc_w.std():.2f}")
WIN = min(win_rmse, key=lambda w: win_rmse[w][0])
RESULTS["window"] = {"candidates": WINDOWS, "cv_rmse": {str(k): v for k, v in win_rmse.items()},
                     "chosen": WIN}
print("chosen window:", WIN)

train = add_rolling(train, WIN)
test = add_rolling(test, WIN)
test_last = test.groupby("engine").tail(1).sort_values("engine").reset_index(drop=True)
assert (test_last["RUL"].values == rul_test["RUL"].values).all()

# %% [markdown]
# ## Step 10: Classification - will the engine fail within N = 30 cycles?
#
# A cycle is positive when RUL <= 30. Six models are compared: a majority-class
# baseline, logistic regression, k-nearest neighbours (Cover & Hart, 1967), an SVM
# with RBF kernel (Cortes & Vapnik, 1995), a random forest (Breiman, 2001) and
# histogram gradient boosting (Friedman, 2001). Class weights compensate for the
# imbalance (He & Garcia, 2009); kNN has no class weights, so it is tuned on the
# number of neighbours and the vote weighting. Every model is tuned with a small
# grid and 5-fold `GroupKFold` on the training engines, using F1 as the score
# because accuracy is misleading on imbalanced data (Saito & Rehmsmeier, 2015).
#
# Test evaluation (i): the last cycle of each of the 100 test engines (the
# official protocol). Test evaluation (ii): all 13,096 test cycles, labelled with
# the derived RUL from Step 3. 95 % confidence intervals come from 2,000 bootstrap
# resamples of test engines (Efron & Tibshirani, 1993), so that the cycles of one
# engine stay together.

# %%
N = 30
train["label"] = (train["RUL"] <= N).astype(int)
test["label"] = (test["RUL"] <= N).astype(int)
test_last["label"] = (test_last["RUL"] <= N).astype(int)

clf_grids = {
    "Majority baseline": (DummyClassifier(strategy="most_frequent"), {}),
    "Logistic regression": (LogisticRegression(class_weight="balanced", max_iter=2000),
                            {"C": [0.1, 1, 10]}),
    "kNN": (KNeighborsClassifier(), {"n_neighbors": [5, 15, 31, 61], "weights": ["uniform", "distance"]}),
    "SVM (RBF)": (SVC(kernel="rbf", class_weight="balanced", random_state=SEED),
                  {"C": [1, 10], "gamma": ["scale", 0.1]}),
    "Random forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1,
                                             random_state=SEED),
                      {"max_depth": [None, 12], "min_samples_leaf": [1, 5]}),
    "Gradient boosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED),
                          {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]}),
}


def clf_metrics(y, yhat):
    """Accuracy, precision, recall, F1, false alarm rate FP/(FP+TN), missed failure rate FN/(FN+TP)."""
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"Accuracy": (tp + tn) / len(y),
            "Precision": tp / (tp + fp) if tp + fp else 0.0,
            "Recall": tp / (tp + fn) if tp + fn else np.nan,
            "F1": f1_score(y, yhat, zero_division=0),
            "False alarm rate": fp / (fp + tn) if fp + tn else np.nan,
            "Missed failure rate": fn / (fn + tp) if fn + tp else np.nan,
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)}


def bootstrap_ci(df, stat, n_boot=2000, seed=SEED):
    """95 % interval of stat, resampling whole engines."""
    rng = np.random.RandomState(seed)
    df = df.reset_index(drop=True)
    groups = df.groupby("engine").indices.values()
    pos = [np.asarray(ix) for ix in groups]  # rows per engine
    vals = []
    for _ in range(n_boot):
        # draw as many engines as there are, with replacement
        pick = rng.randint(0, len(pos), len(pos))
        rows = np.concatenate([pos[i] for i in pick])
        vals.append(stat(df.iloc[rows]))
    return np.nanpercentile(vals, [2.5, 97.5]).tolist()


clf_cv, clf_best, clf_models = {}, {}, {}
for name, (est, grid) in clf_grids.items():
    t = time.time()
    gs = GridSearchCV(est, grid or {"strategy": ["most_frequent"]}, scoring="f1", cv=gkf, n_jobs=-1)
    gs.fit(train[feats_all], train["label"], groups=train["engine"])
    clf_cv[name] = float(gs.best_score_)
    clf_best[name] = {k: (v if not isinstance(v, (np.floating,)) else float(v)) for k, v in gs.best_params_.items()}
    clf_models[name] = gs.best_estimator_  # refitted on all training engines
    print(f"{name:20s} CV F1 = {gs.best_score_:.3f}  {gs.best_params_}  ({time.time() - t:.0f} s)")

clf_rows, clf_rows_all, clf_scores = [], [], {}
for name, model in clf_models.items():
    pred_last = model.predict(test_last[feats_all])
    pred_all = model.predict(test[feats_all])
    m = clf_metrics(test_last["label"], pred_last)
    d_last = test_last[["engine", "label"]].assign(pred=pred_last)
    m["F1 CI"] = bootstrap_ci(d_last, lambda d: f1_score(d.label, d.pred, zero_division=0))
    m["Missed CI"] = bootstrap_ci(d_last, lambda d: ((d.pred == 0) & (d.label == 1)).sum() / max((d.label == 1).sum(), 1))
    m["CV F1"] = clf_cv[name]
    clf_rows.append({"Model": name, **m})
    ma = clf_metrics(test["label"], pred_all)
    if hasattr(model, "decision_function"):
        score_all = model.decision_function(test[feats_all])
    elif hasattr(model, "predict_proba"):
        score_all = model.predict_proba(test[feats_all])[:, 1]
    else:
        score_all = np.zeros(len(test))
    clf_scores[name] = score_all
    ma["PR-AUC"] = average_precision_score(test["label"], score_all)
    d_all = test[["engine", "label"]].assign(pred=pred_all)
    ma["F1 CI"] = bootstrap_ci(d_all, lambda d: f1_score(d.label, d.pred, zero_division=0), n_boot=500)
    clf_rows_all.append({"Model": name, **ma})

clf_test = pd.DataFrame(clf_rows)
clf_test_all = pd.DataFrame(clf_rows_all)
clf_test.to_csv(TAB / "classification_test_last_cycle.csv", index=False)
clf_test_all.to_csv(TAB / "classification_test_all_cycles.csv", index=False)
RESULTS["classification"] = {
    "N": N, "train_positive_share": round(float(train.label.mean()), 3),
    "test_last_positive": int(test_last.label.sum()), "test_all_positive": int(test.label.sum()),
    "test_all_rows": int(len(test)), "best_params": clf_best,
    "last_cycle": clf_test.to_dict("records"), "all_cycles": clf_test_all.to_dict("records"),
}
show = ["Model", "CV F1", "Accuracy", "Precision", "Recall", "F1", "False alarm rate", "Missed failure rate"]
print("\nTest, last cycle of 100 engines\n", clf_test[show].round(3).to_string(index=False))
print("\nTest, all cycles\n", clf_test_all[["Model", "Accuracy", "F1", "False alarm rate",
                                             "Missed failure rate", "PR-AUC"]].round(3).to_string(index=False))

# %% [markdown]
# Confusion matrices (last cycle) and precision-recall curves (all cycles).

# %%
show_models = ["Logistic regression", "kNN", "SVM (RBF)", "Random forest", "Gradient boosting"]
fig, axes = plt.subplots(1, 5, figsize=(TEXT_W, 1.75))
for ax, name in zip(axes, show_models):
    r = clf_test.set_index("Model").loc[name]
    cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
    ax.imshow(cm, cmap=LinearSegmentedColormap.from_list("b", ["#ffffff", "#84b9f3", "#1757ac"]),
              vmin=0, vmax=80)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > 45 else "black")
    ax.set_xticks([0, 1], ["No", "Yes"])
    ax.set_yticks([0, 1], ["No", "Yes"] if name == show_models[0] else ["", ""])
    ax.set_title(name.replace(" (RBF)", "").replace("Logistic regression", "Logistic reg.")
                 .replace("Gradient boosting", "Grad. boosting"), fontsize=9)
    ax.grid(False)
    ax.tick_params(length=0)
axes[0].set_ylabel("Actual failure")
fig.supxlabel("Predicted failure within 30 cycles", fontsize=10, y=0.02)
fig.tight_layout(w_pad=0.4)
save(fig, "fig05_confusion_matrices")

fig, ax = plt.subplots(figsize=(TEXT_W * 0.62, 3.0))
for i, name in enumerate(show_models):
    p, r, _ = precision_recall_curve(test["label"], clf_scores[name])
    ap = clf_test_all.set_index("Model").loc[name, "PR-AUC"]
    ax.plot(r, p, color=CAT[i], lw=1.5, label=f"{name} (AP {ap:.3f})")
ax.axhline(test["label"].mean(), color=GREY, ls="--", lw=1, label="No-skill level")
ax.set_xlabel("Recall (share of failures caught)")
ax.set_ylabel("Precision")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.legend(loc="lower left", frameon=False, fontsize=8)
fig.tight_layout()
save(fig, "fig06_precision_recall")

# %% [markdown]
# ## Step 11: Regression of the exact RUL
#
# The training target is capped at 125 cycles (piecewise-linear degradation): early
# in life the engine is healthy and the sensors cannot tell 300 from 200 cycles
# left, so an uncapped target only adds noise (Heimes, 2008; Li et al., 2018). Five
# models are tuned with 5-fold `GroupKFold` on RMSE: a mean baseline, ridge
# regression (Hoerl & Kennard, 1970), kNN, random forest and gradient boosting.
# Metrics on the test engines are RMSE, MAE, R² and the asymmetric NASA scoring
# function of the PHM'08 challenge (Saxena et al., 2008), which penalises late
# predictions (d = predicted - true > 0) more than early ones:
# s = sum(exp(-d/13) - 1) for d < 0 and sum(exp(d/10) - 1) for d >= 0.

# %%
def nasa_score(y, yhat):
    d = np.asarray(yhat) - np.asarray(y)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def rmse(y, yhat):
    return float(np.sqrt(mean_squared_error(y, yhat)))


y_tr = train["RUL"].clip(upper=CAP)
reg_grids = {
    "Mean baseline": (DummyRegressor(), {}),
    "Ridge regression": (Ridge(), {"alpha": [0.1, 1, 10, 100]}),
    "kNN": (KNeighborsRegressor(), {"n_neighbors": [15, 31, 61], "weights": ["uniform", "distance"]}),
    "Random forest": (RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED),
                      {"min_samples_leaf": [3, 10], "max_features": [0.33, 1.0]}),
    "Gradient boosting": (HistGradientBoostingRegressor(random_state=SEED),
                          {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31],
                           "min_samples_leaf": [20, 100]}),
}
reg_cv, reg_best, reg_models = {}, {}, {}
for name, (est, grid) in reg_grids.items():
    t = time.time()
    gs = GridSearchCV(est, grid or {"strategy": ["mean"]}, scoring="neg_root_mean_squared_error",
                      cv=gkf, n_jobs=-1)
    gs.fit(train[feats_all], y_tr, groups=train["engine"])
    reg_cv[name], reg_best[name], reg_models[name] = float(-gs.best_score_), gs.best_params_, gs.best_estimator_
    print(f"{name:18s} CV RMSE = {-gs.best_score_:.2f}  {gs.best_params_}  ({time.time() - t:.0f} s)")

reg_rows, reg_preds = [], {}
for name, model in reg_models.items():
    yhat = np.clip(model.predict(test_last[feats_all]), 0, None)
    reg_preds[name] = yhat
    d = test_last[["engine", "RUL"]].assign(pred=yhat)
    reg_rows.append({
        "Model": name, "CV RMSE": reg_cv[name],
        "RMSE": rmse(d.RUL, d.pred), "RMSE CI": bootstrap_ci(d, lambda x: rmse(x.RUL, x.pred)),
        "MAE": float(mean_absolute_error(d.RUL, d.pred)), "R2": float(r2_score(d.RUL, d.pred)),
        "NASA score": nasa_score(d.RUL, d.pred),
        "Late share": float((d.pred > d.RUL).mean()),
    })
reg_test = pd.DataFrame(reg_rows)
reg_test.to_csv(TAB / "regression_test.csv", index=False)
best_reg = reg_test.iloc[1:].sort_values("CV RMSE").iloc[0]["Model"]  # selected on CV, not on test
RESULTS["regression"] = {"cap": CAP, "best_params": {k: {a: (float(b) if isinstance(b, np.floating) else b)
                                                          for a, b in v.items()} for k, v in reg_best.items()},
                         "test": reg_test.to_dict("records"), "selected_on_cv": best_reg}
print(reg_test.round(2).to_string(index=False))
print("model selected on CV:", best_reg)

# error by true-RUL band for the selected model (where are the errors?)
err = pd.DataFrame({"true": test_last.RUL, "pred": reg_preds[best_reg]})
err["band"] = pd.cut(err["true"], [0, 30, 60, 90, 125, 200], labels=["0-30", "31-60", "61-90", "91-125", ">125"])
band = err.groupby("band", observed=True).apply(
    lambda g: pd.Series({"n": len(g), "rmse": rmse(g.true, g.pred), "bias": float((g.pred - g.true).mean())}))
band.to_csv(TAB / "regression_error_by_band.csv")
RESULTS["regression"]["by_band"] = band.reset_index().to_dict("records")
print(band.round(2))

# %% [markdown]
# Safety margin. Late predictions are the dangerous ones, so a fixed margin m is
# subtracted from the predicted RUL. m is chosen on out-of-fold predictions of the
# training engines (grouped CV, capped target) as the value with the lowest mean
# NASA score per cycle; the test set is then evaluated for every candidate only to
# show the effect, not to choose m.

# %%
MARGINS = [0, 5, 10, 15, 20]
oof = np.clip(cross_val_predict(reg_models[best_reg], train[feats_all], y_tr,
                                groups=train["engine"], cv=gkf), 0, None)
cv_margin = {m: nasa_score(y_tr, np.clip(oof - m, 0, None)) / len(y_tr) for m in MARGINS}
best_margin = min(cv_margin, key=cv_margin.get)
mid = ((test_last.RUL > 60) & (test_last.RUL <= 90)).values
margin_rows = []
for m in MARGINS:
    p = np.clip(reg_preds[best_reg] - m, 0, None)
    margin_rows.append({
        "margin": m, "cv_mean_nasa": cv_margin[m], "RMSE": rmse(test_last.RUL, p),
        "NASA score": nasa_score(test_last.RUL, p), "Late share": float((p > test_last.RUL).mean()),
        "bias_61_90": float((p - test_last.RUL.values)[mid].mean()),
        "late_over_10": int((p - test_last.RUL.values > 10).sum())})
margin_tab = pd.DataFrame(margin_rows)
margin_tab.to_csv(TAB / "regression_safety_margin.csv", index=False)
RESULTS["margin"] = {"candidates": MARGINS, "chosen_on_cv": best_margin, "table": margin_tab.to_dict("records")}
print(margin_tab.round(3).to_string(index=False), "\nmargin chosen on CV:", best_margin)

# %% [markdown]
# Predicted versus true RUL (selected model) and predicted RUL along the life of
# four test engines (all cycles), which shows how the estimate behaves over time.

# %%
yhat = reg_preds[best_reg]
fig, ax = plt.subplots(1, 2, figsize=(TEXT_W, 2.8))
ax[0].scatter(test_last.RUL, yhat, s=12, color=CAT[0], alpha=0.85, lw=0)
lim = [0, 160]
ax[0].plot(lim, lim, color="black", lw=0.8, ls="--", label="Perfect prediction")
ax[0].plot(lim, np.clip(lim, None, CAP), color=CAT[1], lw=1, label=f"Target cap ({CAP})")
ax[0].set_xlim(lim)
ax[0].set_ylim(lim)
ax[0].set_xlabel("True RUL (cycles)")
ax[0].set_ylabel("Predicted RUL (cycles)")
ax[0].set_title(f"(a) {best_reg}, 100 test engines")
ax[0].legend(frameon=False, loc="upper left")
pick = [int(test_last.sort_values("RUL").engine.iloc[i]) for i in (10, 35, 60, 85)]
for i, e in enumerate(pick):
    g = test[test.engine == e]
    ph = np.clip(reg_models[best_reg].predict(g[feats_all]), 0, None)
    ax[1].plot(g.cycle, g.RUL.clip(upper=CAP), color=CAT[i], lw=1, ls="--")
    ax[1].plot(g.cycle, ph, color=CAT[i], lw=1.3, label=f"Engine {e}")
ax[1].set_xlabel("Cycle")
ax[1].set_ylabel("RUL (cycles)")
ax[1].set_title("(b) Predicted (solid) and capped true (dashed)")
ax[1].legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
fig.tight_layout()
save(fig, "fig07_regression")

# %% [markdown]
# ## Step 12: Which features matter?
#
# Impurity-based importance of tree ensembles is biased towards continuous,
# correlated features (Strobl et al., 2007), so it is compared with permutation
# importance computed on 20 held-out training engines (GroupShuffleSplit), after
# refitting the random forest regressor on the other 80 engines.

# %%
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
i_tr, i_va = next(gss.split(train, groups=train["engine"]))
rf_imp = RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED,
                               **{k: v for k, v in reg_best["Random forest"].items()})
rf_imp.fit(train.iloc[i_tr][feats_all], y_tr.iloc[i_tr])
perm = permutation_importance(rf_imp, train.iloc[i_va][feats_all], y_tr.iloc[i_va], n_repeats=10,
                              random_state=SEED, n_jobs=-1, scoring="neg_root_mean_squared_error")
imp = pd.DataFrame({"feature": feats_all, "permutation": perm.importances_mean,
                    "permutation_sd": perm.importances_std, "impurity": rf_imp.feature_importances_})
imp = imp.sort_values("permutation", ascending=False)
imp.to_csv(TAB / "feature_importance.csv", index=False)
RESULTS["importance"] = imp.head(10).round(4).to_dict("records")
print(imp.head(12).round(4).to_string(index=False))

top = imp.head(12).iloc[::-1]
fig, ax = plt.subplots(1, 2, figsize=(TEXT_W, 3.2), sharey=True)
lab = [f"{f} ({SENSOR_INFO[f.split('_')[0]][0]})" for f in top.feature]
ax[0].barh(lab, top.permutation, xerr=top.permutation_sd, color=CAT[0], height=0.7,
           error_kw=dict(lw=0.8, capsize=1.5))
ax[0].set_xlabel("Increase in RMSE when shuffled (cycles)")
ax[0].set_title("(a) Permutation importance")
ax[1].barh(lab, top.impurity, color=CAT[1], height=0.7)
ax[1].set_xlabel("Mean decrease in impurity (share)")
ax[1].set_title("(b) Impurity importance")
for a in ax:
    a.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "fig08_feature_importance")

# %% [markdown]
# ## Step 13: Sensitivity analysis
#
# (a) Cross-validated RMSE of the window candidates from Step 9.
# (b) Cross-validated F1 of the random forest classifier for other horizons N,
# showing that the conclusions do not depend on the single choice N = 30.

# %%
horizons = [10, 20, 30, 40, 50]
f1_h = {}
rf_h = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=SEED,
                              **clf_best["Random forest"])
for h in horizons:
    s_h = cross_val_score(rf_h, train[feats_all], (train["RUL"] <= h).astype(int), groups=train["engine"],
                          cv=gkf, scoring="f1")
    f1_h[h] = (float(s_h.mean()), float(s_h.std()))
    print(f"N = {h}: CV F1 = {s_h.mean():.3f} ± {s_h.std():.3f}")
RESULTS["horizon"] = {str(k): v for k, v in f1_h.items()}

fig, ax = plt.subplots(1, 2, figsize=(TEXT_W, 2.4))
w_ = list(win_rmse)
ax[0].errorbar(w_, [win_rmse[w][0] for w in w_], yerr=[win_rmse[w][1] for w in w_], marker="o", ms=4,
               color=CAT[0], lw=1.5, capsize=2)
ax[0].plot([WIN], [win_rmse[WIN][0]], "o", ms=10, mfc="none", mec="black", mew=1.2, label="Selected")
ax[0].legend(frameon=False, loc="upper left")
ax[0].set_xlabel("Rolling window W (cycles)")
ax[0].set_ylabel("CV RMSE (cycles)")
ax[0].set_title("(a) Window length")
ax[1].errorbar(horizons, [f1_h[h][0] for h in horizons], yerr=[f1_h[h][1] for h in horizons], marker="o",
               ms=4, color=CAT[1], lw=1.5, capsize=2)
ax[1].plot([N], [f1_h[N][0]], "o", ms=10, mfc="none", mec="black", mew=1.2, label="Used (N = 30)")
ax[1].legend(frameon=False, loc="lower right")
ax[1].set_xlabel("Failure horizon N (cycles)")
ax[1].set_ylabel("CV F1 (random forest)")
ax[1].set_title("(b) Failure horizon")
fig.tight_layout()
save(fig, "fig09_sensitivity")

# %% [markdown]
# ## Step 14: Save all results
#
# `outputs/tables/results.json` is read by the report and paper builders, so every
# number in the documents comes from this run.

# %%
RESULTS["runtime_s"] = round(time.time() - T0, 1)
RESULTS["versions"] = {"python": os.sys.version.split()[0], "numpy": np.__version__,
                       "pandas": pd.__version__, "scikit-learn": __import__("sklearn").__version__,
                       "matplotlib": matplotlib.__version__}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


(TAB / "results.json").write_text(json.dumps(_clean(RESULTS), indent=1), encoding="utf8")
print(f"Done in {RESULTS['runtime_s']} s. Figures in {FIG}, tables in {TAB}.")
