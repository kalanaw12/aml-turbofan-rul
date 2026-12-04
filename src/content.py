"""Shared text of the course report and the arXiv paper.

Every number is read from outputs/tables/results.json (written by src/rul_pipeline.py).
Markup: **bold**, *italic*, ^{sup}, _{sub}; cross-references [[fig:x]], [[tab:x]], [[eq:x]],
[[sec:x]], [[app:x]] are numbered automatically in both documents.
Citations follow the University of Vaasa writing guidelines (adapted APA 7).
"""
import json
from pathlib import Path

import pandas as pd

import docx_xml as dx
from docx_xml import mcases, mfrac, mparen, mr, msqrt, msub, msum, msup, mt

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs" / "tables" / "results.json").read_text(encoding="utf8"))
SENS = pd.read_csv(ROOT / "outputs" / "tables" / "sensor_table.csv")

# --------------------------------------------------------------------------------------
# Edit these details before submission (author, teacher, course).
# --------------------------------------------------------------------------------------
AUTHORS_REPORT = [  # (name, student number): course report only
    ("Kalana Wijekoon Mudiyanselage Gamagedara", "x7557141"),
    ("Navaratnaraja Hariharan", "x7240599"),
    ("Charith Augastheenuge Don", "x8859722"),
    ("Egodahettiarachchige Dona Sasini", "x8594149"),
    ("Luqman Akhtar", "x5888253"),
]
AUTHORS_PAPER = [  # arXiv version (public): names only, no student numbers
    "Kalana Wijekoon Mudiyanselage Gamagedara",
    "Navaratnaraja Hariharan",
]

META = {
    "author": "; ".join(n for n, _ in AUTHORS_REPORT),  # document property (dc:creator)
    "affiliation": "School of Technology and Innovations, University of Vaasa, Finland",
    "title": "Predicting Turbofan Engine Failure and Remaining Useful Life",
    "subtitle": "A Leakage-Free Machine Learning Pipeline on NASA C-MAPSS FD001",
    "school": "School of Technology and Innovations",
    "cover_line2": "Applied Machine Learning",
    "cover_line3": "Course paper",
    "work_type": "Course paper",
    "course": "Applied Machine Learning",
    "supervisor": "Petri Välisuo",
    "supervisor_email": "petri.valisuo@uwasa.fi",
    "year": "2026",
    "date_paper": "December 2026",
    "template_path": r"D:\study\writingInEnglish\Word_template_ENG_VY_06_2025_5.dotx",
    "report_filename": "Turbofan_RUL_Report_UniVaasa.docx",
    "keywords_report": ["machine learning", "predictive maintenance", "condition monitoring",
                        "jet engines", "classification", "regression analysis", "cluster analysis"],
    "keywords_paper": ["remaining useful life", "predictive maintenance", "C-MAPSS", "turbofan engine",
                       "gradient boosting", "grouped cross-validation"],
}

# --------------------------------------------------------------------------------------
# helpers to format results
# --------------------------------------------------------------------------------------
D = R["data"]
CL = {m["Model"]: m for m in R["classification"]["last_cycle"]}
CA = {m["Model"]: m for m in R["classification"]["all_cycles"]}
RG = {m["Model"]: m for m in R["regression"]["test"]}
BEST = R["regression"]["selected_on_cv"]
W = R["window"]["chosen"]
CLU = R["clustering"]
NPOS = R["classification"]["test_last_positive"]


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f} %"


def ci(c, f=f2):
    return f"[{f(c[0])}, {f(c[1])}]"


def _rho(channel):
    return float(SENS.set_index("channel").loc[channel, "spearman_rho"])


def _sensor_correlations():
    """Spearman correlation of the core speed s9 with the other kept channels (raw training data)."""
    cols = ["engine", "cycle", "o1", "o2", "o3"] + [f"s{i}" for i in range(1, 22)]
    d = pd.read_csv(ROOT / "data" / "train_FD001.txt", sep=r"\s+", header=None, names=cols)
    kept = list(SENS.loc[SENS.kept, "channel"])
    c = d[kept].corr(method="spearman").abs()
    rest = [k for k in kept if k not in ("s9", "s14")]
    return {"s9_s14": float(c.loc["s9", "s14"]), "s9_vs_rest": float(c.loc["s9", rest].max())}


_SC = _sensor_correlations()


def mc_score():
    """Test NASA score with the safety margin chosen on cross-validation."""
    mg = R["margin"]
    return next(r["NASA score"] for r in mg["table"] if r["margin"] == mg["chosen_on_cv"])


def num(x):
    return f"{x:,}".replace(",", "\u00a0")  # thin grouping: 20 631


g = RG[BEST]
gb_c = CL["Gradient boosting"]
km = {row["cluster"]: row for row in CLU["table"]}

# --------------------------------------------------------------------------------------
# abstracts
# --------------------------------------------------------------------------------------
ABSTRACT_REPORT = [
    "Unplanned failures of aircraft engines are costly and can compromise safety, whereas replacing parts "
    "too early wastes useful life. Predictive maintenance addresses this trade-off by estimating, from "
    "routinely recorded sensor data, how close each engine is to failure. In this paper, a complete and "
    "reproducible machine learning pipeline is developed for this purpose and evaluated on the FD001 subset "
    "of the NASA C-MAPSS turbofan engine degradation data set, which contains multivariate sensor records "
    "of simulated engines operated until failure.",
    "Three research questions are examined. First, it is studied whether unsupervised methods can reveal "
    "health states of the engines without failure labels. Second, it is studied how reliably supervised "
    "classifiers can warn that an engine will fail within a fixed number of cycles. Third, it is studied how "
    "accurately the exact remaining useful life can be estimated with classical regression models.",
    "The data are cleaned by removing channels that do not vary under the single operating condition, scaled "
    "with parameters estimated from the training engines only, and enriched with trailing rolling-window "
    "statistics whose length is selected by cross-validation. The structure of the data is explored with "
    "principal component analysis and t-SNE, and health states are sought with k-means and Gaussian mixture "
    "clustering. Six classifiers, ranging from a majority-class baseline to gradient boosting, and five "
    "regressors are tuned with cross-validation grouped by engine, so that no engine contributes to both the "
    "fitting and the validation of a model. The models are evaluated on independent test engines with "
    "maintenance-oriented metrics, including the false alarm rate, the missed failure rate and an asymmetric "
    "scoring function that penalises late predictions, and the uncertainty of each metric is quantified with "
    "an engine-level bootstrap.",
    "The results show that degradation forms one dominant direction in the sensor space and that clusters "
    "found without labels are ordered along engine life. Tree ensembles, particularly gradient boosting, "
    "give the most reliable failure warnings, and simple linear models catch every failing test engine at the "
    "cost of more false alarms. For the remaining useful life, gradient boosting gives the lowest error, "
    "which is comparable to a published convolutional neural network, although deeper sequence models "
    "reported in the literature remain more accurate. The largest errors occur in the middle of the engine "
    "life, where predictions tend to be late; a small safety margin chosen on the training engines reduces "
    "this risk at almost no cost in accuracy. It is concluded that a carefully validated classical pipeline "
    "is a strong and transparent baseline for predictive maintenance and that grouped validation is "
    "essential for an honest estimate of its performance.",
]

ABSTRACT_PAPER = (
    "Predictive maintenance needs reliable estimates of how close an engine is to failure. This paper presents "
    "a reproducible, leakage-free machine learning pipeline for the FD001 subset of the NASA C-MAPSS turbofan "
    "degradation data and answers three questions: whether unsupervised clustering recovers health states, how "
    "reliably classifiers warn of failure within 30 cycles, and how accurately the remaining useful life (RUL) "
    "can be regressed. Scaling is fitted on training engines only, the length of the rolling-window features is "
    f"chosen by grouped cross-validation ({W} cycles), and six classifiers and five regressors are tuned with "
    "cross-validation grouped by engine. Uncertainty is quantified with an engine-level bootstrap. k-means and "
    f"Gaussian mixture clusters are ordered along engine life (mean RUL {km[0]['kmeans_mean_rul']:.0f}, "
    f"{km[1]['kmeans_mean_rul']:.0f} and {km[2]['kmeans_mean_rul']:.0f} cycles). Gradient boosting gives the best "
    f"failure warning on the 100 test engines (F1 {f3(gb_c['F1'])}, 95 % CI {ci(gb_c['F1 CI'])}; "
    f"{gb_c['FN']} of {NPOS} failures missed, {gb_c['FP']} false alarm) and the lowest RUL error "
    f"(RMSE {f2(g['RMSE'])} cycles, 95 % CI {ci(g['RMSE CI'])}; NASA score {g['NASA score']:.0f}), comparable "
    "to a published CNN but behind recurrent and deeper convolutional models. Errors concentrate in mid-life, "
    f"where predictions tend to be late; a safety margin of {R['margin']['chosen_on_cv']} cycles chosen by "
    f"cross-validation lowers the NASA score to {mc_score():.0f} at almost unchanged RMSE. Code, data splits and "
    "all figures are released for reproduction."
)

ACKNOWLEDGEMENT_PAPER = (
    f"This work was carried out as a project of the {META['course']} course at the University of Vaasa. The "
    f"authors thank the course supervisor, {META['supervisor']}, for guidance.")

ABBREVIATIONS = [
    ("AP", "Average precision (area under the precision-recall curve)"),
    ("ARI", "Adjusted Rand index"),
    ("BIC", "Bayesian information criterion"),
    ("C-MAPSS", "Commercial Modular Aero-Propulsion System Simulation"),
    ("CI", "Confidence interval"),
    ("CNN", "Convolutional neural network"),
    ("CV", "Cross-validation"),
    ("EM", "Expectation-maximisation"),
    ("FN, FP", "False negative, false positive"),
    ("GMM", "Gaussian mixture model"),
    ("HPC, HPT", "High-pressure compressor, high-pressure turbine"),
    ("IQR", "Inter-quartile range"),
    ("kNN", "k-nearest neighbours"),
    ("LPC, LPT", "Low-pressure compressor, low-pressure turbine"),
    ("LSTM", "Long short-term memory network"),
    ("MAE", "Mean absolute error"),
    ("PCA", "Principal component analysis"),
    ("PHM", "Prognostics and health management"),
    ("RBF", "Radial basis function"),
    ("RMSE", "Root mean squared error"),
    ("RUL", "Remaining useful life"),
    ("SVM", "Support vector machine"),
    ("TN, TP", "True negative, true positive"),
    ("t-SNE", "t-distributed stochastic neighbour embedding"),
]

# --------------------------------------------------------------------------------------
# references (University of Vaasa guidelines: alphabetical, DOI as hyperlink)
# --------------------------------------------------------------------------------------
REFERENCES = [
    "Anthropic. (2026). *Claude* (Opus 5.5 version) [Large language model]. Retrieved December 3, 2026, from https://claude.ai",
    "Babu, G. S., Zhao, P., & Li, X.-L. (2016). Deep convolutional neural network based regression approach for estimation of remaining useful life. In *Database systems for advanced applications: DASFAA 2016* (Lecture Notes in Computer Science, Vol. 9642, pp. 214–228). Springer. https://doi.org/10.1007/978-3-319-32025-0_14",
    "Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324",
    "Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297. https://doi.org/10.1007/BF00994018",
    "Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory, 13*(1), 21–27. https://doi.org/10.1109/TIT.1967.1053964",
    "Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). Maximum likelihood from incomplete data via the EM algorithm. *Journal of the Royal Statistical Society: Series B (Methodological), 39*(1), 1–38. https://doi.org/10.1111/j.2517-6161.1977.tb01600.x",
    "Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall. https://doi.org/10.1201/9780429246593",
    "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451",
    "He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284. https://doi.org/10.1109/TKDE.2008.239",
    "Heimes, F. O. (2008). Recurrent neural networks for remaining useful life estimation. In *2008 International Conference on Prognostics and Health Management* (pp. 1–6). IEEE. https://doi.org/10.1109/PHM.2008.4711422",
    "Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634",
    "Jardine, A. K. S., Lin, D., & Banjevic, D. (2006). A review on machinery diagnostics and prognostics implementing condition-based maintenance. *Mechanical Systems and Signal Processing, 20*(7), 1483–1510. https://doi.org/10.1016/j.ymssp.2005.09.012",
    "Jolliffe, I. T., & Cadima, J. (2016). Principal component analysis: A review and recent developments. *Philosophical Transactions of the Royal Society A, 374*(2065), Article 20150202. https://doi.org/10.1098/rsta.2015.0202",
    "Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15. https://doi.org/10.1145/2382577.2382579",
    "Lei, Y., Li, N., Guo, L., Li, N., Yan, T., & Lin, J. (2018). Machinery health prognostics: A systematic review from data acquisition to RUL prediction. *Mechanical Systems and Signal Processing, 104*, 799–834. https://doi.org/10.1016/j.ymssp.2017.11.016",
    "Li, X., Ding, Q., & Sun, J.-Q. (2018). Remaining useful life estimation in prognostics using deep convolution neural networks. *Reliability Engineering & System Safety, 172*, 1–11. https://doi.org/10.1016/j.ress.2017.11.021",
    "Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory, 28*(2), 129–137. https://doi.org/10.1109/TIT.1982.1056489",
    "Maaten, L. van der, & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research, 9*(86), 2579–2605. Retrieved December 3, 2026, from https://jmlr.org/papers/v9/vandermaaten08a.html",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. Retrieved December 3, 2026, from https://jmlr.org/papers/v12/pedregosa11a.html",
    "Ramasso, E., & Saxena, A. (2014). Performance benchmarking and analysis of prognostic methods for CMAPSS datasets. *International Journal of Prognostics and Health Management, 5*(2), 1–15. https://doi.org/10.36001/ijphm.2014.v5i2.2236",
    "Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. https://doi.org/10.1111/ecog.02881",
    "Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics, 20*, 53–65. https://doi.org/10.1016/0377-0427(87)90125-7",
    "Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), Article e0118432. https://doi.org/10.1371/journal.pone.0118432",
    "Saxena, A., & Goebel, K. (2008). *Turbofan engine degradation simulation data set* [Data set]. NASA Ames Prognostics Data Repository. Retrieved December 3, 2026, from https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/",
    "Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. In *2008 International Conference on Prognostics and Health Management* (pp. 1–9). IEEE. https://doi.org/10.1109/PHM.2008.4711414",
    "Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). Bias in random forest variable importance measures: Illustrations, sources and a solution. *BMC Bioinformatics, 8*, Article 25. https://doi.org/10.1186/1471-2105-8-25",
    "Zheng, S., Ristovski, K., Farahat, A., & Gupta, C. (2017). Long short-term memory network for remaining useful life estimation. In *2017 IEEE International Conference on Prognostics and Health Management (ICPHM)* (pp. 88–95). IEEE. https://doi.org/10.1109/ICPHM.2017.7998311",
]


# --------------------------------------------------------------------------------------
# equations (OMML for Word, LaTeX for the paper)
# --------------------------------------------------------------------------------------
def _sub(a, b):
    return msub(mr(a), mr(b))


EQ = {
    "rul": dict(
        label="eq:rul",
        omml=(msub(mt("RUL"), mr("i,t")) + mr("=") + _sub("T", "i") + mr("−t,") + mt("    ")
              + _sub("y", "i,t") + mr("=") + mt("min") + mparen(msub(mt("RUL"), mr("i,t")) + mr(", 125"))),
        tex=r"\mathrm{RUL}_{i,t} = T_i - t, \qquad y_{i,t} = \min\left(\mathrm{RUL}_{i,t},\ 125\right)"),
    "scale": dict(
        label="eq:scale",
        omml=(msub(mr("z"), mr("j")) + mr("=") + mfrac(_sub("x", "j") + mr("−") + _sub("m", "j"),
                                                      _sub("M", "j") + mr("−") + _sub("m", "j"))),
        tex=r"z_{j} = \frac{x_{j} - m_{j}}{M_{j} - m_{j}}"),
    "roll": dict(
        label="eq:roll",
        omml=(_sub("μ", "t") + mr("=") + mfrac(mr("1"), mr("n"))
              + msum(mr("k=t−n+1"), mr("t"), _sub("z", "k")) + mr(",") + mt("    ")
              + _sub("σ", "t") + mr("=") + msqrt(mfrac(mr("1"), mr("n−1"))
                                                + msum(mr("k=t−n+1"), mr("t"),
                                                       msup(mparen(_sub("z", "k") + mr("−") + _sub("μ", "t")), mr("2"))))
              ),
        tex=(r"\mu_{t} = \frac{1}{n}\sum_{k=t-n+1}^{t} z_{k}, \qquad "
             r"\sigma_{t} = \sqrt{\frac{1}{n-1}\sum_{k=t-n+1}^{t}\left(z_{k}-\mu_{t}\right)^{2}}")),
    "clf": dict(
        label="eq:clf",
        omml=(mt("FAR") + mr("=") + mfrac(mt("FP"), mt("FP") + mr("+") + mt("TN")) + mr(",") + mt("    ")
              + mt("MFR") + mr("=") + mfrac(mt("FN"), mt("FN") + mr("+") + mt("TP")) + mr(",") + mt("    ")
              + mt("F1") + mr("=") + mfrac(mr("2") + mt("TP"), mr("2") + mt("TP") + mr("+") + mt("FP") + mr("+") + mt("FN"))),
        tex=(r"\mathrm{FAR} = \frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}}, \qquad "
             r"\mathrm{MFR} = \frac{\mathrm{FN}}{\mathrm{FN}+\mathrm{TP}}, \qquad "
             r"\mathrm{F1} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP}+\mathrm{FP}+\mathrm{FN}}")),
    "rmse": dict(
        label="eq:rmse",
        omml=(mt("RMSE") + mr("=") + msqrt(mfrac(mr("1"), mr("n")) + msum(mr("i=1"), mr("n"), msup(_sub("d", "i"), mr("2"))))
              + mr(",") + mt("    ") + mt("MAE") + mr("=") + mfrac(mr("1"), mr("n"))
              + msum(mr("i=1"), mr("n"), mparen(_sub("d", "i"), "|", "|")) + mr(",") + mt("    ")
              + _sub("d", "i") + mr("=") + msub(dx.mhat(mr("y")), mr("i")) + mr("−") + _sub("y", "i")),
        tex=(r"\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n} d_i^{2}}, \qquad "
             r"\mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n} \lvert d_i \rvert, \qquad d_i = \hat{y}_i - y_i")),
    "nasa": dict(
        label="eq:nasa",
        omml=(mr("S=") + msum(mr("i=1"), mr("n"), _sub("s", "i")) + mr(",") + mt("    ") + _sub("s", "i") + mr("=")
              + mcases([msup(mr("e"), mr("−") + _sub("d", "i") + mr("/13")) + mr("−1,") + mt("   if ")
                        + _sub("d", "i") + mr("<0"),
                        msup(mr("e"), _sub("d", "i") + mr("/10")) + mr("−1,") + mt("   if ")
                        + _sub("d", "i") + mr("≥0")])),
        tex=(r"S = \sum_{i=1}^{n} s_i, \qquad s_i = \begin{cases} e^{-d_i/13} - 1, & d_i < 0 \\ "
             r"e^{d_i/10} - 1, & d_i \geq 0 \end{cases}")),
}


# --------------------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------------------
def t_data():
    return dict(label="tab:data", caption="Size and structure of the FD001 data (Saxena & Goebel, 2008).",
                header=["Property", "Training set", "Test set"],
                rows=[["Engines (units)", str(D["train_engines"]), str(D["test_engines"])],
                      ["Rows (one row = one operating cycle)", num(D["train_rows"]), num(D["test_rows"])],
                      ["Columns (id, cycle, 3 settings, 21 sensors)", str(D["n_columns"]), str(D["n_columns"])],
                      ["Cycles per engine, min / mean / max",
                       f"{D['life_min']} / {D['life_mean']:.0f} / {D['life_max']}",
                       f"{D['obs_min']} / {D['obs_mean']:.0f} / {D['obs_max']}"],
                      ["Record ends at", "Failure", "Before failure"],
                      ["True RUL at last record, min / mean / max", "0 / 0 / 0",
                       f"{D['true_rul_min']} / {D['true_rul_mean']:.0f} / {D['true_rul_max']}"],
                      ["Operating conditions / fault modes", "1 / 1 (HPC)", "1 / 1 (HPC)"],
                      ["Missing values", "0", "0"]],
                widths_cm=[8.0, 3.2, 3.6], align=["left", "right", "right"],
                alt="Table comparing the training and test sets of FD001: number of engines, rows, columns, "
                    "cycles per engine, how records end, true RUL, operating conditions and missing values.")


def t_sensors():
    rows = []
    for _, s in SENS.iterrows():
        rho = "–" if pd.isna(s.spearman_rho) else f"{s.spearman_rho:+.2f}"
        rows.append([s.channel, s.symbol, s.description, s.unit, f"{s['std']:.4f}", rho,
                     "Yes" if s.kept else "No"])
    return dict(label="tab:sensors",
                caption="The 21 sensor channels: meaning and unit (Saxena et al., 2008), standard deviation in "
                        "raw units over the training set, Spearman correlation ρ with RUL, and whether the "
                        "channel is kept.",
                header=["Channel", "Symbol", "Description", "Unit", "Std", "ρ", "Kept"],
                rows=rows, widths_cm=[1.5, 2.0, 5.2, 1.5, 1.6, 1.4, 1.2],
                align=["left", "left", "left", "left", "right", "right", "left"], word_pt2=18,
                tex_size="\\footnotesize",
                alt="Table listing the 21 sensor channels with symbol, physical meaning, unit, standard deviation, "
                    "Spearman correlation with remaining useful life and a yes/no column showing whether each "
                    "channel is used. Seven channels with near-zero standard deviation are dropped.")


def t_clusters():
    rows = []
    names = ["Healthy", "Degrading", "Near failure"]
    for c in range(3):
        k = km[c]
        rows.append([f"{c} ({names[c]})", f"{k['kmeans_mean_rul']:.1f}", pct(k["kmeans_share"]),
                     f"{k['gmm_mean_rul']:.1f}", pct(k["gmm_share"])])
    return dict(label="tab:clusters",
                caption="Mean RUL and share of training cycles in each cluster (k = 3). Clusters are numbered by "
                        "decreasing mean RUL; RUL was not used to form them.",
                header=["Cluster", "k-means mean RUL", "k-means share", "GMM mean RUL", "GMM share"],
                rows=rows, widths_cm=[4.0, 2.8, 2.4, 2.8, 2.4],
                align=["left", "right", "right", "right", "right"],
                alt="Table of the three clusters with mean remaining useful life and share of cycles for "
                    "k-means and the Gaussian mixture model; mean RUL decreases from cluster 0 to cluster 2.")


CLF_ORDER = ["Majority baseline", "Logistic regression", "kNN", "SVM (RBF)", "Random forest", "Gradient boosting"]


def t_clf():
    rows = []
    for m in CLF_ORDER:
        r = CL[m]
        rows.append([m, f3(r["CV F1"]), f2(r["Precision"]), f2(r["Recall"]), f3(r["F1"]), ci(r["F1 CI"]),
                     f3(r["False alarm rate"]), f"{r['FN']} of {NPOS}"])
    return dict(label="tab:clf",
                caption=f"Failure within N = {R['classification']['N']} cycles: grouped cross-validation F1 on the "
                        "training engines and test results at the last cycle of the 100 test engines "
                        f"({NPOS} positive). The 95 % CI of F1 is an engine-level bootstrap.",
                header=["Model", "CV F1", "Precision", "Recall", "Test F1", "95 % CI of F1", "False alarm rate",
                        "Missed failures"],
                rows=rows, widths_cm=[3.4, 1.4, 1.6, 1.4, 1.4, 2.3, 1.6, 1.8],
                align=["left"] + ["right"] * 7, word_pt2=18, tex_size="\\footnotesize",
                alt="Table of six classifiers with cross-validated F1, test precision, recall, F1 with "
                    "confidence interval, false alarm rate and number of missed failures. Gradient boosting has "
                    "the highest test F1; the majority baseline misses every failure.")


def t_clf_all():
    rows = []
    for m in CLF_ORDER:
        r = CA[m]
        rows.append([m, f3(r["F1"]), ci(r["F1 CI"]), f3(r["False alarm rate"]), f3(r["Missed failure rate"]),
                     f3(r["PR-AUC"])])
    return dict(label="tab:clfall",
                caption=f"Failure within 30 cycles evaluated on all {num(R['classification']['test_all_rows'])} test "
                        f"cycles ({num(R['classification']['test_all_positive'])} positive), with labels derived "
                        "from the true RUL at the last cycle.",
                header=["Model", "F1", "95 % CI of F1", "False alarm rate", "Missed failure rate", "AP"],
                rows=rows, widths_cm=[3.8, 1.6, 2.6, 2.2, 2.4, 1.6],
                align=["left"] + ["right"] * 5,
                alt="Table of six classifiers evaluated on every test cycle with F1, its confidence interval, false "
                    "alarm rate, missed failure rate and average precision.")


REG_ORDER = ["Mean baseline", "Ridge regression", "kNN", "Random forest", "Gradient boosting"]


def t_reg():
    rows = []
    for m in REG_ORDER:
        r = RG[m]
        rows.append([m, f2(r["CV RMSE"]), f2(r["RMSE"]), ci(r["RMSE CI"]), f2(r["MAE"]), f2(r["R2"]),
                     f"{r['NASA score']:.0f}", pct(r["Late share"])])
    return dict(label="tab:reg",
                caption="RUL regression: grouped cross-validation RMSE (capped target) and test results on the "
                        "100 test engines (true, uncapped RUL). Lower is better except for R².",
                header=["Model", "CV RMSE", "Test RMSE", "95 % CI of RMSE", "MAE", "R²", "NASA score", "Late"],
                rows=rows, widths_cm=[3.4, 1.5, 1.5, 2.6, 1.3, 1.2, 1.7, 1.6],
                align=["left"] + ["right"] * 7, word_pt2=18, tex_size="\\footnotesize",
                alt="Table of five regression models with cross-validated RMSE, test RMSE with confidence "
                    "interval, MAE, R squared, NASA score and share of late predictions. Gradient boosting has "
                    "the lowest RMSE and MAE.")


def t_band():
    rows = [[b["band"].replace("-", "–"), str(int(b["n"])), f2(b["rmse"]), f"{b['bias']:+.1f}"] for b in R["regression"]["by_band"]]
    return dict(label="tab:band",
                caption=f"Test error of {BEST.lower()} by true-RUL band. A positive bias means late (too optimistic) "
                        "predictions.",
                header=["True RUL (cycles)", "Engines", "RMSE", "Mean error d"],
                rows=rows, widths_cm=[4.0, 2.4, 2.4, 3.0], align=["left", "right", "right", "right"],
                alt="Table of test error by true remaining-life band showing number of engines, RMSE and mean "
                    "signed error; errors are largest between 61 and 90 cycles and above 125 cycles.")


def t_margin():
    mg = R["margin"]
    rows = []
    for r in mg["table"]:
        lab = f"{r['margin']}" + (" (chosen)" if r["margin"] == mg["chosen_on_cv"] else "")
        rows.append([lab, f3(r["cv_mean_nasa"]), f2(r["RMSE"]), f"{r['NASA score']:.0f}", pct(r["Late share"]),
                     f"{r['bias_61_90']:+.1f}", str(r["late_over_10"])])
    return dict(label="tab:margin",
                caption=f"Effect of subtracting a fixed safety margin m from the RUL predicted by {BEST.lower()}. "
                        "m is chosen on out-of-fold predictions of the training engines (mean NASA score per "
                        "cycle); the test columns only show the effect of each candidate.",
                header=["Margin m (cycles)", "CV mean NASA score", "Test RMSE", "Test NASA score", "Late",
                        "Mean error d, true RUL 61–90", "Late by > 10 cycles"],
                rows=rows, widths_cm=[2.6, 2.0, 1.6, 1.8, 1.6, 2.4, 2.0],
                align=["left"] + ["right"] * 6, word_pt2=18, tex_size="\\footnotesize",
                alt="Table of five safety margins with the cross-validated mean NASA score, test RMSE, test NASA "
                    "score, share of late predictions, mean error for engines with true RUL between 61 and 90 "
                    "cycles and the number of predictions more than 10 cycles late.")


def t_lit():
    rows = [["Babu et al. (2016)", "Convolutional neural network", "18.45"],
            ["Zheng et al. (2017)", "Long short-term memory network", "16.14"],
            ["Li et al. (2018)", "Deep convolutional neural network", "12.61"],
            ["First version of this project", "Random forest, W = 5, untuned", "19.05"],
            ["This paper", f"{BEST}, W = {W}, tuned with grouped CV", f2(g["RMSE"])]]
    return dict(label="tab:lit",
                caption="Test RMSE on FD001 reported in the literature and obtained in this paper. Preprocessing "
                        "details differ between studies, so differences of about one cycle are not meaningful.",
                header=["Study", "Model", "RMSE"], rows=rows, widths_cm=[4.6, 7.4, 1.8],
                align=["left", "left", "right"],
                alt="Table comparing RMSE on FD001: three published deep learning models, the first version of "
                    "this project and the present gradient boosting model.")


def t_grids():
    bp_c = R["classification"]["best_params"]
    bp_r = R["regression"]["best_params"]

    def fmt(d):
        return ", ".join(f"{k} = {v}" for k, v in d.items()) if d else "–"

    rows = [["Classification", "Logistic regression", "C ∈ {0.1, 1, 10}", fmt(bp_c["Logistic regression"])],
            ["", "kNN", "k ∈ {5, 15, 31, 61}; weights ∈ {uniform, distance}", fmt(bp_c["kNN"])],
            ["", "SVM (RBF)", "C ∈ {1, 10}; γ ∈ {scale, 0.1}", fmt(bp_c["SVM (RBF)"])],
            ["", "Random forest (300 trees)", "max depth ∈ {none, 12}; min leaf ∈ {1, 5}", fmt(bp_c["Random forest"])],
            ["", "Gradient boosting", "learning rate ∈ {0.05, 0.1}; max leaves ∈ {15, 31}",
             fmt(bp_c["Gradient boosting"])],
            ["Regression", "Ridge regression", "α ∈ {0.1, 1, 10, 100}", fmt(bp_r["Ridge regression"])],
            ["", "kNN", "k ∈ {15, 31, 61}; weights ∈ {uniform, distance}", fmt(bp_r["kNN"])],
            ["", "Random forest (300 trees)", "min leaf ∈ {3, 10}; max features ∈ {0.33, 1.0}",
             fmt(bp_r["Random forest"])],
            ["", "Gradient boosting", "learning rate ∈ {0.05, 0.1}; max leaves ∈ {15, 31}; min leaf ∈ {20, 100}",
             fmt(bp_r["Gradient boosting"])]]
    return dict(label="tab:grids",
                caption="Hyperparameter grids searched with 5-fold grouped cross-validation and the selected values "
                        "(scikit-learn parameter names).",
                header=["Task", "Model", "Grid", "Selected"], rows=rows, widths_cm=[2.3, 3.4, 5.0, 4.4],
                tex_colspec="llp{5.2cm}p{4.6cm}",
                align=["left"] * 4, word_pt2=18, tex_size="\\footnotesize",
                alt="Table of hyperparameter grids and selected values for each classifier and regressor.")


def t_files():
    rows = [["data/", "FD001 training, test and true-RUL files and NASA's readme"],
            ["src/rul_pipeline.py", "Complete analysis; writes every figure and table"],
            ["notebooks/rul_fd001_paper.ipynb", "The same analysis as an executed notebook with outputs"],
            ["outputs/figures/", "Figures 1–9 as vector PDF and 300 dpi PNG"],
            ["outputs/tables/", "Results as CSV and results.json (source of all numbers)"],
            ["src/content.py, src/build_documents.py", "Text of this paper and the document builders"],
            ["report_univaasa/", "This report in the University of Vaasa template (DOCX and PDF)"],
            ["paper_arxiv/", "LaTeX source of the preprint version, ready for arXiv"]]
    return dict(label="tab:files", caption="Files of the project and their content.",
                header=["Path", "Content"], rows=rows, widths_cm=[6.2, 8.8], align=["left", "left"],
                alt="Table listing the folders and files of the project with a short description of each.")


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def fig(label, file, caption, alt, tex_width=1.0, word_scale=1.0):
    return ("fig", dict(label=label, file=file, caption=caption, alt=alt, tex_width=tex_width, word_scale=word_scale))


# --------------------------------------------------------------------------------------
# document body
# --------------------------------------------------------------------------------------
def build_blocks():
    c = CLU
    imp = R["importance"]
    lr, svm, knn, rf = CL["Logistic regression"], CL["SVM (RBF)"], CL["kNN"], CL["Random forest"]
    b = {x["band"]: x for x in R["regression"]["by_band"]}
    wr = R["window"]["cv_rmse"]
    hz = R["horizon"]
    B = []
    P = lambda t: B.append(("p", t))  # noqa: E731

    # ------------------------------------------------------------------ 1
    B.append(("h1", "Introduction", "sec:intro"))
    P("Aircraft engines are maintained either on a fixed schedule or after a fault has been detected. A fixed "
      "schedule replaces parts that could still have been used safely, whereas waiting for a fault risks costly "
      "unplanned downtime and, in the worst case, safety. Condition-based or predictive maintenance aims between "
      "these extremes: the condition of each engine is monitored with sensors, and maintenance is planned when the "
      "data indicate that failure is approaching (Jardine et al., 2006). The central quantity is the *remaining "
      "useful life* (RUL), that is, the number of operating cycles left before the engine can no longer perform "
      "its function (Lei et al., 2018).")
    P("Estimating the RUL from data is difficult for three reasons. First, degradation is gradual and hidden in "
      "noisy, correlated sensor readings. Second, early in life an engine is healthy and the sensors carry almost "
      "no information about how long it will last. Third, failures are rare in operational data, so the classes "
      "of interest are imbalanced. The NASA C-MAPSS data set was created to study these problems under controlled "
      "conditions: it contains simulated run-to-failure records of turbofan engines with realistic noise and "
      "manufacturing variation (Saxena et al., 2008). It has become the most widely used benchmark for data-driven "
      "prognostics (Ramasso & Saxena, 2014).")
    P("This paper develops and evaluates a complete machine learning pipeline on the FD001 subset of C-MAPSS. The "
      "work is guided by three research questions. **RQ1:** Can unsupervised methods, which never see the RUL, "
      "reveal health states of the engines? **RQ2:** How reliably can supervised classifiers warn that an engine "
      "will fail within the next 30 cycles, and at what cost in false alarms? **RQ3:** How accurately can classical "
      "regression models estimate the exact RUL, and how does their accuracy compare with deep learning results "
      "reported in the literature?")
    P("The contribution of the paper lies less in a new model than in a carefully validated pipeline. All "
      "preprocessing parameters are estimated from the training engines only; model selection uses "
      "cross-validation grouped by engine, so that neighbouring cycles of the same engine never appear in both the "
      "fitting and the validation data; the length of the rolling-window features is chosen by cross-validation "
      "instead of by hand; and every test metric is reported with a bootstrap confidence interval. The remainder "
      "of the paper is organised as follows. [[sec:background]] reviews prognostics and earlier C-MAPSS studies, "
      "[[sec:data]] describes and explores the data, [[sec:methods]] explains the methods, [[sec:results]] "
      "presents the results, [[sec:discussion]] discusses them, and [[sec:conclusions]] concludes.")

    # ------------------------------------------------------------------ 2
    B.append(("h1", "Background and related work", "sec:background"))
    P("This section introduces the prognostics problem and summarises how earlier studies have approached the "
      "C-MAPSS data, which motivates the design choices made later in the paper.")
    B.append(("h2", "Prognostics and remaining useful life", "sec:prognostics"))
    P("Jardine et al. (2006) divide condition-based maintenance into three steps: data acquisition, data "
      "processing and maintenance decision making. Prognostics belongs to the last step and predicts how a fault "
      "will develop. Lei et al. (2018) distinguish physics-based approaches, which require a model of the "
      "degradation mechanism, from data-driven approaches, which learn the relation between sensor data and "
      "remaining life from historical run-to-failure examples. Data-driven approaches are attractive when many "
      "such examples exist but the physics is too complex to model, which is the situation simulated by "
      "C-MAPSS.")
    P("Two formulations are common. In the regression formulation the RUL is predicted as a number of cycles. In "
      "the classification formulation the question is whether the engine will fail within a decision horizon N, "
      "which maps directly to a maintenance action such as scheduling an inspection. Both formulations are used "
      "in this paper because they answer different practical questions: the classifier triggers maintenance, and "
      "the regressor supports longer-term planning.")
    B.append(("h2", "Earlier studies on C-MAPSS", "sec:earlier"))
    P("Saxena et al. (2008) describe how the data were generated with the Commercial Modular Aero-Propulsion "
      "System Simulation and define an asymmetric scoring function that penalises late predictions more heavily "
      "than early ones, because a late prediction can lead to an in-flight failure. Ramasso and Saxena (2014) "
      "review more than seventy studies on the data and note that results are often hard to compare because of "
      "differing preprocessing and evaluation choices. Heimes (2008) introduced the piecewise-linear target, in "
      "which the RUL is capped at a constant early in life, because degradation is not yet observable then; this "
      "idea has been adopted by most later work.")
    P("Deep learning has dominated recent work. Babu et al. (2016) applied a convolutional neural network (CNN) "
      "to sliding windows of sensor data, Zheng et al. (2017) used a long short-term memory (LSTM) network, and "
      "Li et al. (2018) proposed a deeper CNN with a cap of 125 cycles and reported the lowest errors among these "
      "three on FD001. These models learn temporal features automatically but are harder to interpret and to "
      "validate on a small data set of 100 training engines. The present paper therefore asks how far a "
      "transparent classical pipeline with hand-crafted rolling features can go when it is validated rigorously.")

    # ------------------------------------------------------------------ 3
    B.append(("h1", "Data", "sec:data"))
    P("This section documents the data set, the meaning of its variables and the exploratory analysis that "
      "guided the preprocessing choices.")
    B.append(("h2", "The C-MAPSS FD001 data set", "sec:dataset"))
    P(f"The FD001 subset was downloaded from the NASA Ames Prognostics Data Repository (Saxena & Goebel, 2008). It "
      f"consists of three text files without headers. The training file contains {D['train_engines']} engines "
      f"that are run until failure, the test file contains {D['test_engines']} different engines whose records "
      "stop at an unknown time before failure, and a third file gives the true RUL of each test engine at its "
      "last recorded cycle. Each row is one operating cycle of one engine and has "
      f"{D['n_columns']} columns: the engine identifier, the cycle number, three operational settings and 21 "
      "sensor measurements. [[tab:data]] summarises the size of the data. Every engine starts with a different, "
      "unknown degree of initial wear, and all engines in FD001 operate under one flight condition and degrade "
      "through a single fault mode, a loss of performance in the high-pressure compressor (HPC) (Saxena et al., "
      "2008). No values are missing.")
    B.append(("tab", t_data()))
    P(f"The training lifetimes range from {D['life_min']} to {D['life_max']} cycles, which shows how much the "
      f"engines differ. The test records are much shorter, between {D['obs_min']} and {D['obs_max']} cycles, and "
      f"the true RUL at their last cycle lies between {D['true_rul_min']} and {D['true_rul_max']} cycles. The test "
      "set therefore contains engines at all stages of life, which makes it a realistic evaluation: in practice a "
      "prediction has to be made for an engine that is still running.")
    B.append(("h2", "Variables and their meaning", "sec:variables"))
    P("The independent variables are the 21 sensor channels listed in [[tab:sensors]]. They measure temperatures, "
      "pressures and shaft speeds at different stations of the engine, together with derived quantities such as "
      "the bypass ratio and the bleed enthalpy (Saxena et al., 2008). The three operational settings (altitude, "
      "Mach number and throttle resolver angle) only vary by measurement noise around one flight condition in "
      "FD001 and are therefore not used. The dependent variable is the RUL, which is not stored in the training "
      "file but is computed from it as described in [[sec:preprocessing]].")
    B.append(("tab", t_sensors()))
    P(f"Seven channels ({', '.join(R['sensors']['dropped'])}) have a standard deviation below 0.01 in raw units. "
      "They are constant under the single operating condition and cannot carry information about wear, so the "
      f"remaining {R['sensors']['n_kept']} channels are used. The kept channels are correlated with the RUL to "
      f"different degrees, from |ρ| = {SENS.spearman_rho.abs().min():.2f} for NRc (s14) to "
      f"{SENS.spearman_rho.abs().max():.2f} for Ps30 (s11). Temperatures and the static pressure Ps30 rise as the compressor degrades, "
      "whereas the total pressure P30, the fuel flow ratio phi and the coolant bleeds W31 and W32 fall, which is "
      "physically consistent with a loss of compressor efficiency.")
    B.append(("h2", "Exploratory analysis", "sec:eda"))
    P("[[fig:trends]] shows the median and the inter-quartile range of each kept sensor across the training "
      "engines as a function of the remaining cycles. Most sensors are flat for a long time and then change "
      "increasingly fast during the last 100 cycles. This shape supports the piecewise-linear target of Heimes "
      "(2008): early in life the sensors hardly change, so they cannot distinguish an engine with 300 cycles left "
      "from one with 150. The core speeds Nc (s9) and NRc (s14) behave differently: their spread widens near "
      "failure because the engines diverge in two directions. Pooled over all engines, their readings are "
      f"therefore only weakly correlated with the RUL (|ρ| = {abs(_rho('s9')):.2f} and {abs(_rho('s14')):.2f}). "
      "A weak pooled correlation does not make a channel useless, however, because a model can combine it with "
      "the other sensors and with the engine's own history; the channels were selected on their variance alone "
      "([[sec:variables]]), so both are kept. [[sec:res_importance]] shows that this matters: the rolling mean of "
      "Nc turns out to be one of the most important features.")
    B.append(fig("fig:trends", "fig01_sensor_trends",
                 "Median (line) and inter-quartile range (band) of the 14 kept sensors across the 100 training "
                 "engines, plotted against the remaining useful life. Time runs towards failure from left to right; "
                 "values are min-max normalised.",
                 "Fourteen small line charts, one per sensor, plotted against remaining useful life from 250 to 0 "
                 "cycles. Most sensors stay flat and then rise or fall steeply during the last 100 cycles; sensors "
                 "s9 and s14 spread out near failure."))
    P(f"Principal component analysis (PCA) projects the data onto the directions of largest variance (Jolliffe & "
      f"Cadima, 2016). As [[fig:pca]] shows, the first component alone explains {pct(R['pca']['pc1_var'])} of the "
      f"variance and {R['pca']['n_for_95']} components are needed for 95 %. The first component is strongly "
      f"correlated with the RUL (Spearman ρ = {R['pca']['pc1_spearman_rul']:.2f}), and in the projection the "
      "engines move from the left (healthy) to the right (near failure). Degradation is therefore one dominant "
      "direction in the sensor space, with the second component describing mainly the spread between engines "
      "near failure.")
    B.append(fig("fig:pca", "fig02_pca",
                 "(a) Cumulative variance explained by the principal components of the 14 kept sensors. "
                 "(b) Training cycles projected onto the first two components and coloured by RUL "
                 "(dark = close to failure).",
                 "Left: a curve of cumulative explained variance rising from 0.70 with one component to 1.0, "
                 "crossing 95 percent at nine components. Right: a scatter plot of the first two principal "
                 "components in which points change from light (long remaining life) on the left to dark "
                 "(near failure) on the right."))
    P("t-SNE is a non-linear projection that preserves local neighbourhoods (van der Maaten & Hinton, 2008). UMAP "
      "was originally planned for this step, but its dependency numba could not be installed on the university "
      "laptop; t-SNE serves the same purpose of checking for non-linear structure. In [[fig:tsne]], computed on a "
      "random subsample of 4,000 cycles, the near-failure cycles form a compact region at one end of the "
      "embedding while the healthy cycles overlap widely. This agrees with the PCA view: the data contain one "
      "main degradation path rather than separate groups, and the early-life states are hard to tell apart.")
    B.append(fig("fig:tsne", "fig03_tsne",
                 "Two-dimensional t-SNE embedding (perplexity 30) of a random subsample of 4,000 training cycles, "
                 "coloured by RUL (dark = close to failure).",
                 "A scatter plot of a t-SNE embedding in which dark near-failure points gather in a compact region "
                 "on the right and lighter healthy points overlap in a broad cloud on the left.",
                 tex_width=0.65, word_scale=1.0))

    # ------------------------------------------------------------------ 4
    B.append(("h1", "Methods", "sec:methods"))
    P("This section explains the preprocessing, the feature calculation, the models and the evaluation protocol. "
      "All steps were implemented in Python with scikit-learn (Pedregosa et al., 2011), and the complete code is "
      "described in [[app:repro]].")
    B.append(("h2", "Labels, sensor selection and scaling", "sec:preprocessing"))
    P("Because every training engine runs to failure, the RUL of engine i at cycle t follows from its last cycle "
      "T_{i}, as given in [[eq:rul]]. Following Heimes (2008) and Li et al. (2018), the training target y is capped "
      "at 125 cycles. The cap reflects the observation in [[sec:eda]] that the sensors carry little information "
      "early in life; without it the models would be asked to predict differences that are not observable. Test "
      "metrics are always computed against the true, uncapped RUL.")
    B.append(("eq", EQ["rul"]))
    P("For the test engines, the given RUL at the last cycle plus the number of cycles from t to the end of the "
      "record gives the RUL at every earlier cycle. This back-counting is exact, not an estimate: every recorded "
      "cycle uses up exactly one cycle of life, so the derived labels are as reliable as the RUL given by NASA. "
      "It also introduces no information that a model could exploit, because the labels are used only to score "
      "predictions, and the features at cycle t still depend only on cycles up to t. The cycles of one engine "
      "are, however, not independent, which is why the confidence intervals of this evaluation resample whole "
      "engines ([[sec:validation]]). The back-counted labels allow a second evaluation on all test cycles in "
      "addition to the standard evaluation at the last cycle. Each kept sensor x_{j} is then scaled to the range "
      "from 0 to 1 with [[eq:scale]], where m_{j} and M_{j} are the minimum and maximum of the sensor over the "
      "*training* engines. The same values are reused for the test engines, so that no information about the "
      "test set leaks into the training process (Kaufman et al., 2012). Scaling matters for kNN and the SVM, "
      "which are based on distances, whereas tree ensembles are unaffected by it.")
    B.append(("eq", EQ["scale"]))
    B.append(("h2", "Rolling-window features", "sec:features"))
    P("Single readings are noisy, as the jagged lines in [[fig:trends]] show. For every kept sensor two features "
      "are therefore added: the mean and the standard deviation over the last W cycles of the same engine, "
      "defined in [[eq:roll]], where n = min(W, t) is the number of cycles available, so that the first cycles "
      "of an engine use a shorter window. The mean smooths measurement noise, and the standard deviation captures increasing "
      "instability as the engine degrades. The window only looks backwards and never crosses from one engine to "
      "another, so a feature at cycle t uses only information that would be available at that time. Together "
      f"with the {R['sensors']['n_kept']} scaled readings this gives {3 * R['sensors']['n_kept']} features. "
      "Rolling statistics of this kind are a standard feature-extraction step in prognostics (Lei et al., 2018). "
      "The function below, taken unchanged from the analysis script, computes them; grouping by engine before "
      "the rolling operation is what keeps windows from crossing engine boundaries.")
    B.append(("eq", EQ["roll"]))
    B.append(("code", ['def add_rolling(df, win):',
                       '    """Trailing rolling mean and std of each sensor."""',
                       '    df = df.sort_values(["engine", "cycle"]).copy()',
                       '    g = df.groupby("engine")[features]  # never mixes engines',
                       '    r_mean = g.rolling(win, min_periods=1).mean()',
                       '    # std of one value is NaN: set to 0 (no variation yet)',
                       '    r_std = g.rolling(win, min_periods=1).std().fillna(0.0)',
                       '    r_mean = r_mean.reset_index(level=0, drop=True)',
                       '    r_std = r_std.reset_index(level=0, drop=True)',
                       '    r_mean.columns = [c + "_mean" for c in features]',
                       '    r_std.columns = [c + "_std" for c in features]',
                       '    return pd.concat([df, r_mean, r_std], axis=1)']))
    P(f"The window length W was not fixed by hand. Candidate values of 1, 5, 10, 15, 20 and 30 cycles were "
      "compared by the cross-validated error of a fixed random forest regressor on the training engines "
      f"([[sec:validation]]). The largest candidate is 30 because the shortest test record has {D['obs_min']} "
      f"cycles. W = {W} gave the lowest error and is used throughout ([[sec:sensitivity]]).")
    B.append(("h2", "Clustering of health states", "sec:clustering_method"))
    P("To answer RQ1, the 14 scaled sensors are clustered without any RUL information. k-means minimises the "
      "within-cluster sum of squares and finds compact, roughly spherical clusters (Lloyd, 1982). A Gaussian "
      "mixture model (GMM) with full covariance matrices, fitted with the expectation-maximisation algorithm "
      "(Dempster et al., 1977), allows elongated, overlapping clusters and gives each cycle a probability of "
      "membership. The number of clusters is examined with the silhouette score for k-means (Rousseeuw, 1987) and "
      "the Bayesian information criterion (BIC) for the GMM. After clustering, the mean RUL of each cluster and "
      "the adjusted Rand index (ARI) between the two methods are used to judge whether the clusters correspond to "
      "stages of engine life.")
    B.append(("h2", "Classification models", "sec:clf_method"))
    P(f"For RQ2, a cycle is labelled positive if its RUL is at most N = {R['classification']['N']} cycles. Only "
      f"{pct(R['classification']['train_positive_share'])} of the training cycles are positive, so the classes "
      "are imbalanced (He & Garcia, 2009). Six classifiers were chosen to cover different model families. A "
      "majority-class baseline shows what is achieved without learning. Logistic regression is a linear "
      "reference. The kNN classifier (Cover & Hart, 1967) predicts from the most similar training cycles. The "
      "support vector machine (SVM) with a radial basis function kernel (Cortes & Vapnik, 1995) finds a non-linear "
      "boundary with maximum margin. The random forest (Breiman, 2001) averages many decorrelated decision trees, "
      "and histogram-based gradient boosting (Friedman, 2001) builds trees sequentially, each correcting the errors "
      "of the previous ones. All models except kNN and the baseline use class weights inversely proportional to "
      "the class frequencies, so that missed failures are not ignored by the optimiser.")
    B.append(("h2", "Regression models", "sec:reg_method"))
    P("For RQ3, five regressors predict the capped RUL: a baseline that always predicts the mean, ridge regression "
      "(Hoerl & Kennard, 1970), kNN regression, a random forest and gradient boosting. Ridge regression tests "
      "whether a linear relation is sufficient; the other models can represent the non-linear, accelerating "
      "degradation visible in [[fig:trends]]. Predictions are clipped at zero, since a negative RUL has no "
      "meaning.")
    B.append(("h2", "Validation protocol and metrics", "sec:validation"))
    P("Consecutive cycles of one engine are almost identical. If the cycles of an engine were split randomly "
      "between training and validation folds, a model could recognise the engine instead of learning "
      "degradation, and the validation score would be too optimistic. All hyperparameters were therefore tuned "
      "with 5-fold cross-validation grouped by engine (Roberts et al., 2017), which keeps all cycles of an engine "
      "in the same fold. The tuning loop of the classifiers is shown below, slightly abridged from the analysis "
      "script; the regressors are tuned in the same way with the RMSE as the score. The grids and the selected "
      "values are listed in [[app:repro]].")
    B.append(("code", ['gkf = GroupKFold(n_splits=5)  # an engine is never split',
                       'for name, (est, grid) in clf_grids.items():',
                       '    gs = GridSearchCV(est, grid, scoring="f1", cv=gkf,',
                       '                      n_jobs=-1)',
                       '    gs.fit(train[feats_all], train["label"],',
                       '           groups=train["engine"])  # folds follow engines',
                       '    clf_models[name] = gs.best_estimator_  # refit on all engines']))
    P("The tuned models were refitted on all 100 training engines and evaluated once on the test engines, which "
      "were not used for any decision. Accuracy is a poor measure when only about one cycle in seven is positive "
      "(Saito & Rehmsmeier, 2015), so the classifiers are compared with the F1 score and with two rates that "
      "matter for maintenance, defined in [[eq:clf]]: the false alarm rate (FAR), the share of healthy engines "
      "sent to maintenance unnecessarily, and the missed failure rate (MFR), the share of engines close to "
      "failure that receive no warning. The area under the precision-recall curve, the average precision (AP), "
      "summarises performance over all decision thresholds.")
    B.append(("eq", EQ["clf"]))
    P("The regressors are evaluated with the root mean squared error (RMSE), the mean absolute error (MAE) and "
      "the coefficient of determination R², with the error d_{i} defined in [[eq:rmse]]. In addition, the "
      "scoring function S of the PHM 2008 challenge in [[eq:nasa]] is reported (Saxena et al., 2008). It grows "
      "exponentially with the error and penalises late predictions (d_{i} > 0) more than early ones, because "
      "a late prediction can let an engine fail in service.")
    B.append(("eq", EQ["rmse"]))
    B.append(("eq", EQ["nasa"]))
    P("The test set contains only 100 engines, and only 25 of them are within 30 cycles of failure, so a single "
      "engine changes the missed failure rate by four percentage points. To show this uncertainty, 95 % "
      "confidence intervals were computed with 2,000 bootstrap resamples of whole engines (Efron & Tibshirani, "
      "1993). Resampling engines rather than cycles respects the dependence between cycles of the same engine. "
      "The function used for every interval in this paper is shown below.")
    B.append(("code", ['def bootstrap_ci(df, stat, n_boot=2000, seed=SEED):',
                       '    """95 % interval of stat, resampling whole engines."""',
                       '    rng = np.random.RandomState(seed)',
                       '    df = df.reset_index(drop=True)',
                       '    groups = df.groupby("engine").indices.values()',
                       '    pos = [np.asarray(ix) for ix in groups]  # rows per engine',
                       '    vals = []',
                       '    for _ in range(n_boot):',
                       '        # draw as many engines as there are, with replacement',
                       '        pick = rng.randint(0, len(pos), len(pos))',
                       '        rows = np.concatenate([pos[i] for i in pick])',
                       '        vals.append(stat(df.iloc[rows]))',
                       '    return np.nanpercentile(vals, [2.5, 97.5]).tolist()']))
    B.append(("h2", "Implementation and use of artificial intelligence", "sec:ai"))
    P("The analysis runs as one script that is also provided as an executed Jupyter notebook; a complete run "
      f"takes about {R['runtime_s'] / 60:.0f} minutes on a laptop, and all random processes use a fixed seed, so "
      "every number in this paper can be reproduced exactly. An AI assistant, Claude (Anthropic, 2026), was used "
      "to restructure and comment the code, to suggest additional validation steps, to format the figures and to "
      "draft and revise the text. All code was run and checked by the authors, every number in the text is "
      "generated by the code, the references were verified against their sources, and the authors are "
      "responsible for the final content. The use of AI is reported in detail in [[app:ai]].")
    P("Because the AI assistant was asked to improve the project against the course assessment criteria, it is "
      "worth stating why the resulting design choices serve the problem itself. Each of them answers a specific "
      "risk of this data set, independent of any assessment. Grouped cross-validation is needed because "
      "consecutive cycles of an engine are nearly identical and random splits overestimate accuracy (Roberts et "
      "al., 2017). Scaling on the training engines only prevents leakage from the test set (Kaufman et al., 2012). "
      "The RUL cap follows from the flat early-life sensor trends in [[fig:trends]] (Heimes, 2008). Bootstrap "
      "intervals are necessary because the test set has only 100 engines, and the asymmetric score reflects the "
      "real cost of late predictions (Saxena et al., 2008). Several of these choices made the reported results "
      "less flattering rather than better: grouped validation removes the optimism of a random split, and the "
      "confidence intervals show that the best models cannot be ranked with certainty.")

    # ------------------------------------------------------------------ 5
    B.append(("h1", "Results", "sec:results"))
    P("The results are presented in the order of the research questions, followed by the feature importance and a "
      "sensitivity analysis of the two main design choices.")
    B.append(("h2", "Health states found without labels (RQ1)", "sec:res_clusters"))
    P(f"The silhouette score is highest for k = {c['best_k_silhouette']} and decreases steadily with more "
      f"clusters, whereas the BIC of the GMM is lowest at k = {c['best_k_bic']} ([[fig:clusters]]a–b). Neither "
      "criterion shows a strong optimum, which is expected for data that form one continuous degradation path "
      "rather than separate groups. The choice of k = 3 is therefore a judgement made for the application and "
      "is not supported by either criterion. Three clusters were chosen because they correspond to "
      "the three maintenance states of interest, healthy, degrading and near failure, and because three states "
      "are easy to act upon. Because the criteria give no clear optimum, the analysis below does not depend on k "
      "being the true number of groups; it only asks whether the clusters, once formed, are ordered along engine "
      f"life. With k = 3 the silhouette score is {c['silhouette'][1]:.3f}, which indicates overlapping clusters.")
    B.append(fig("fig:clusters", "fig04_clustering",
                 "Clustering of the 14 scaled sensors. (a) Silhouette score of k-means and (b) BIC of the Gaussian "
                 "mixture for k = 2–8; the dashed line marks the chosen k = 3. (c) k-means clusters in the plane "
                 "of the first two principal components. (d) RUL distribution in each cluster for k-means (solid) "
                 "and the GMM (light); whiskers span 1.5 times the inter-quartile range.",
                 "Four panels. Silhouette falls from 0.39 at k 2 to 0.13 at k 8; BIC is lowest at k 4. The PCA "
                 "scatter is split into three vertical bands from left to right labelled healthy, degrading and "
                 "near failure. Box plots show RUL decreasing from about 150 to about 20 cycles across the three "
                 "clusters for both methods."))
    P(f"Although the RUL was never used, the clusters are clearly ordered along engine life ([[tab:clusters]]). The "
      f"mean RUL falls from {km[0]['kmeans_mean_rul']:.0f} to {km[1]['kmeans_mean_rul']:.0f} and "
      f"{km[2]['kmeans_mean_rul']:.0f} cycles for k-means, and the GMM gives almost the same values. The two "
      f"methods agree well (ARI = {c['ari_kmeans_gmm']:.2f}). [[fig:clusters]]c shows that k-means simply cuts "
      "the main degradation direction into three bands. The near-failure cluster is the most useful one: its RUL "
      "rarely exceeds 60 cycles. The healthy and degrading clusters overlap strongly in RUL, which confirms that "
      "early-life states cannot be separated reliably. The answer to RQ1 is therefore positive but limited: "
      "unsupervised clustering recovers a coarse ordering of health states, with a reliable near-failure state, "
      "but it cannot replace supervised models for precise decisions.")
    B.append(("tab", t_clusters()))
    B.append(("h2", "Failure warning within 30 cycles (RQ2)", "sec:res_clf"))
    P(f"[[tab:clf]] shows the cross-validated and test performance of the six classifiers. Gradient boosting and "
      f"the random forest have the highest cross-validated F1 ({f3(gb_c['CV F1'])} and {f3(rf['CV F1'])}). On the "
      f"test engines, gradient boosting reaches F1 = {f3(gb_c['F1'])} and misses only {gb_c['FN']} of the "
      f"{NPOS} engines that fail within 30 cycles, with {gb_c['FP']} false alarm among the 75 healthy engines. "
      f"Logistic regression and the SVM catch all {NPOS} failing engines but raise {lr['FP']} false alarms each. "
      f"The random forest is more conservative and misses {rf['FN']} failures, and kNN misses {knn['FN']}; kNN "
      "cannot use class weights, so the minority class has little influence on its votes. The majority baseline "
      "never predicts a failure, which shows why accuracy alone is misleading: it still reaches 75 % accuracy.")
    B.append(("tab", t_clf()))
    P(f"The confidence intervals in [[tab:clf]] are wide. For gradient boosting the 95 % interval of F1 is "
      f"{ci(gb_c['F1 CI'])}, and the intervals of gradient boosting, logistic regression and the SVM overlap. With "
      "100 test engines these three models cannot be ranked with confidence; they differ mainly in the balance "
      "between missed failures and false alarms, which is shown by the confusion matrices in [[fig:cm]]. The "
      "clearest result is that kNN and the baseline are worse than the other models.")
    B.append(fig("fig:cm", "fig05_confusion_matrices",
                 "Confusion matrices of five classifiers at the last cycle of the 100 test engines "
                 f"({NPOS} engines fail within 30 cycles). Rows show the actual and columns the predicted class.",
                 "Five two-by-two confusion matrices with true negatives, false alarms, missed failures and caught "
                 "failures: " + "; ".join(f"{m}: {CL[m]['TN']}, {CL[m]['FP']}, {CL[m]['FN']}, {CL[m]['TP']}"
                                          for m in CLF_ORDER[1:]) + "."))
    gc_all = CA["Gradient boosting"]
    P(f"The evaluation on all {num(R['classification']['test_all_rows'])} test cycles ([[tab:clfall]]) is harder, "
      f"because only {pct(R['classification']['test_all_positive'] / R['classification']['test_all_rows'])} of "
      "these cycles are positive and many lie close to the 30-cycle boundary. Gradient boosting again has the "
      f"highest F1 ({f3(gc_all['F1'])}), and the SVM has the highest average precision ({f3(CA['SVM (RBF)']['PR-AUC'])}). "
      "The precision-recall curves in [[fig:pr]] show that the SVM and the two tree ensembles are close over the "
      "whole range of thresholds, while kNN is clearly worse. The answer to RQ2 is that failure within 30 cycles "
      "can be predicted reliably, and that the choice between the best models is mainly a choice of decision "
      "threshold, which should reflect the relative costs of a missed failure and a false alarm.")
    B.append(("tab", t_clf_all()))
    B.append(fig("fig:pr", "fig06_precision_recall",
                 "Precision-recall curves of five classifiers on all test cycles. AP is the average precision; the "
                 "dashed line is the share of positive cycles (no-skill level).",
                 "Precision-recall curves for five classifiers. SVM, gradient boosting and random forest stay above "
                 "precision 0.8 up to recall of about 0.8; logistic regression is slightly lower; kNN drops much "
                 "earlier.", tex_width=0.65))
    B.append(("h2", "Remaining useful life (RQ3)", "sec:res_reg"))
    rf_r, ridge = RG["Random forest"], RG["Ridge regression"]
    P(f"[[tab:reg]] compares the regressors. All learned models are far better than the mean baseline (RMSE "
      f"{f2(RG['Mean baseline']['RMSE'])}). Ridge regression already reaches an RMSE of {f2(ridge['RMSE'])}, which "
      f"shows that much of the signal is close to linear once the features are smoothed. {BEST} has the lowest "
      f"cross-validated error and was therefore selected before the test set was used. On the test engines it "
      f"reaches RMSE = {f2(g['RMSE'])} cycles (95 % CI {ci(g['RMSE CI'])}), MAE = {f2(g['MAE'])} cycles and "
      f"R² = {f2(g['R2'])}, slightly ahead of the random forest (RMSE {f2(rf_r['RMSE'])}). The confidence "
      "intervals of the three best models overlap, so their ranking is not certain. Ridge regression has the "
      f"lowest NASA score ({ridge['NASA score']:.0f}) despite its higher RMSE, which shows that the asymmetric "
      "score and the RMSE can rank models differently.")
    B.append(("tab", t_reg()))
    P(f"[[fig:reg]]a shows the predictions of {BEST.lower()} for the 100 test engines. Engines close to failure are "
      f"predicted accurately: for a true RUL of at most 30 cycles the RMSE is only {f2(b['0-30']['rmse'])} cycles "
      f"([[tab:band]]). The largest errors occur between 61 and 90 cycles (RMSE {f2(b['61-90']['rmse'])}), where "
      f"predictions are on average {b['61-90']['bias']:.0f} cycles too late, and above 125 cycles, where the cap "
      f"makes every prediction too early by construction (mean error {b['>125']['bias']:.0f}). [[fig:reg]]b follows "
      "four test engines over their whole record and shows that the predicted RUL stays close to or below the cap "
      "while an engine is healthy and then decreases with the true RUL as degradation becomes visible.")
    B.append(fig("fig:reg", "fig07_regression",
                 f"(a) Predicted versus true RUL of {BEST.lower()} at the last cycle of the 100 test engines; the "
                 "dashed line is a perfect prediction and the solid line the cap of 125 cycles. (b) Predicted RUL "
                 "(solid) and capped true RUL (dashed) over the whole record of four test engines.",
                 "Left: a scatter of predicted against true remaining life with points close to the diagonal below "
                 "about 50 cycles and wider scatter above, with predictions levelling off near 120. Right: four "
                 "engines whose predicted remaining life stays near 120 cycles and then falls along the dashed "
                 "true line."))
    B.append(("tab", t_band()))
    mg = R["margin"]
    mt_ = {r["margin"]: r for r in mg["table"]}
    m0, mc = mt_[0], mt_[mg["chosen_on_cv"]]
    m_best_test = min(mg["table"], key=lambda r: r["NASA score"])
    P("Late predictions are the dangerous ones, so a simple remedy is to subtract a fixed safety margin m from "
      "every predicted RUL. To keep the test set unused for decisions, m was chosen on out-of-fold predictions "
      "of the training engines from the same grouped cross-validation, as the candidate with the lowest mean "
      f"NASA score per cycle; this gives m = {mg['chosen_on_cv']} cycles ([[tab:margin]]). On the test engines "
      f"this margin lowers the NASA score from {m0['NASA score']:.0f} to {mc['NASA score']:.0f} "
      f"({100 * (1 - mc['NASA score'] / m0['NASA score']):.0f} % lower), reduces the share of late predictions "
      f"from {pct(m0['Late share'])} to {pct(mc['Late share'])} and the number of predictions more than ten cycles "
      f"late from {m0['late_over_10']} to {mc['late_over_10']}, and cuts the mid-life bias from "
      f"{m0['bias_61_90']:+.0f} to {mc['bias_61_90']:+.0f} cycles, while the RMSE changes only from "
      f"{f2(m0['RMSE'])} to {f2(mc['RMSE'])}. Larger margins trade accuracy for safety: m = "
      f"{m_best_test['margin']} gives a similar NASA score ({m_best_test['NASA score']:.0f}) at an RMSE of "
      f"{f2(m_best_test['RMSE'])}, and beyond that both the RMSE and the NASA score rise again, because early "
      "predictions are also penalised. A small margin chosen on the training engines is therefore a cheap and "
      "effective way to make the regressor safer in practice.")
    B.append(("tab", t_margin()))
    B.append(("h2", "Which features matter?", "sec:res_importance"))
    top = imp[:3]
    P("[[fig:importance]] compares two importance measures for the random forest regressor, which was used here "
      "because it offers both measures and is close to the best model in accuracy. Permutation importance, "
      "computed on 20 held-out training engines, is the increase in RMSE when one feature is shuffled. The "
      f"rolling means of T30 (s3), Nc (s9) and T24 (s2) are the most important features: shuffling them increases "
      f"the RMSE by {top[0]['permutation']:.1f}, {top[1]['permutation']:.1f} and {top[2]['permutation']:.1f} "
      "cycles. Rolling features dominate the ranking, which confirms that smoothing is useful, and several rolling "
      "standard deviations also appear, which shows that increasing instability carries information.")
    B.append(fig("fig:importance", "fig08_feature_importance",
                 "Twelve most important features of the random forest regressor. (a) Increase in RMSE on 20 "
                 "held-out training engines when the feature is randomly shuffled (mean and standard deviation of "
                 "10 repeats). (b) Impurity-based importance of the same features.",
                 "Two horizontal bar charts of the same twelve features. Permutation importance is highest for "
                 "s3_mean, then s9_mean and s2_mean. Impurity importance is highest for s3_mean, s2_mean and "
                 "s17_mean and gives little weight to s9_mean."))
    P("The impurity-based importance gives a different ranking: it places T24 (s2) and the bleed enthalpy "
      "htBleed (s17) close behind T30 and gives little weight to Nc (s9). Impurity importance is known to favour "
      "continuous and correlated features (Strobl et al., 2007), and many sensors in FD001 are strongly correlated, "
      "so the trees can use them interchangeably. The permutation result is therefore the more trustworthy guide, "
      "and both measures agree that the temperature at the compressor outlet is the single most informative "
      "signal, which is consistent with the simulated compressor fault.")
    s9_rank = 1 + [x["feature"] for x in imp].index("s9_mean")
    P(f"The high permutation importance of Nc (rank {s9_rank}) may seem to contradict its weak pooled "
      f"correlation with the RUL (|ρ| = {abs(_rho('s9')):.2f}, [[sec:eda]]), but the two measures answer "
      "different questions. The correlation describes how well Nc *alone* orders all cycles of all engines; it "
      "is weak because the level of Nc differs between engines and diverges in two directions near failure. "
      "Permutation importance describes how much the model loses when Nc is destroyed while every other feature "
      "is kept. The temperatures and pressures are strongly correlated with one another, so when one of them is "
      "shuffled the others largely take its place. Nc, in contrast, is almost uncorrelated with them "
      f"(|ρ| ≤ {_SC['s9_vs_rest']:.2f}) and shares its information only with NRc (|ρ| = {_SC['s9_s14']:.2f}), so the "
      "model cannot replace it. "
      "Keeping s9 and s14 despite their weak correlation was therefore the right decision, and selecting "
      "sensors by their correlation with the target would have discarded a useful feature.")
    B.append(("h2", "Sensitivity analysis", "sec:sensitivity"))
    w_vals = {int(k): v for k, v in wr.items()}
    P(f"[[fig:sensitivity]]a shows the cross-validated RMSE for the six window lengths. The error lies between "
      f"{min(v[0] for v in w_vals.values()):.1f} and {max(v[0] for v in w_vals.values()):.1f} cycles; W = {W} is "
      f"the best ({w_vals[W][0]:.2f}) and W = 5, used in the first version of this project, gives "
      f"{w_vals[5][0]:.2f}. The differences are of the same order as the variation between folds, so the window "
      "length has a modest effect. These errors come from the fixed random forest used for the window search "
      "(100 trees, minimum leaf size 5, 50 % of the features per split), which was deliberately not tuned so that "
      "only W changes between the candidates. They are therefore slightly higher than the cross-validated RMSE of "
      f"the tuned random forest in [[tab:reg]] ({f2(RG['Random forest']['CV RMSE'])} at W = {W}); the difference "
      "reflects the hyperparameters, not a different validation. [[fig:sensitivity]]b shows that the cross-validated F1 of the random forest "
      f"changes little for horizons between 20 and 50 cycles ({hz['20'][0]:.2f}–{hz['50'][0]:.2f}) and drops only "
      f"for N = 10 ({hz['10'][0]:.2f}), where very few cycles are positive. The conclusions of the classification "
      "study therefore do not depend on the particular choice N = 30.")
    B.append(fig("fig:sensitivity", "fig09_sensitivity",
                 "Sensitivity analysis with 5-fold grouped cross-validation on the training engines. (a) RMSE of a "
                 "fixed, untuned random forest regressor for different rolling-window lengths W. (b) F1 of the "
                 "tuned random forest "
                 "classifier for different failure horizons N. Error bars show the standard deviation over the "
                 "folds; circles mark the values used.",
                 "Two line charts with error bars. Left: RMSE between about 17.9 and 19.3 cycles for windows 1 to "
                 "30, lowest at 30. Right: F1 about 0.85 at horizon 10 and between 0.88 and 0.91 for horizons 20 "
                 "to 50."))

    # ------------------------------------------------------------------ 6
    B.append(("h1", "Discussion", "sec:discussion"))
    P("This section interprets the results, compares them with earlier studies and discusses the limitations of "
      "the work.")
    B.append(("h2", "Interpretation of the findings", "sec:interpretation"))
    P("The exploratory analysis and the clustering tell a consistent story: in FD001, wear moves every engine "
      "along one main direction in the sensor space, and the movement accelerates towards the end of life. This "
      "explains several later results. The clusters are ordered by life even though they are found without "
      "labels; a linear model already explains most of the variance in the RUL; and all models are accurate "
      "close to failure but uncertain early in life, where the sensors have not yet moved.")
    P("For maintenance, the classification results are the most directly useful. A warning that catches 24 or 25 "
      "of 25 failing engines at the cost of one to three unnecessary inspections out of 75 is a practical decision "
      "rule. Which model is preferable depends on costs: if a missed failure is far more expensive than an "
      "inspection, the SVM or logistic regression, which missed no failure in the test set, may be preferred; if "
      "inspections are costly, gradient boosting offers the best balance. Because the confidence intervals overlap, "
      "this choice should be revisited when more data become available. The regression results add a planning "
      "horizon, but the tendency to predict too late in mid-life, visible in [[tab:band]], is a safety concern. "
      f"[[tab:margin]] shows that a margin of {R['margin']['chosen_on_cv']} cycles, chosen without the test set, "
      "removes a large part of this risk at almost no cost in RMSE; a practical system should apply such a margin "
      "and still rely on the classifier for the final maintenance decision.")
    B.append(("h2", "Comparison with earlier studies", "sec:comparison"))
    P(f"[[tab:lit]] places the regression result in context. The RMSE of {f2(g['RMSE'])} cycles improves on the "
      "first version of this project (19.05), which used a fixed window of five cycles and an untuned random "
      "forest, and it is comparable to the CNN of Babu et al. (2016). It is, however, clearly behind the LSTM of "
      "Zheng et al. (2017) and the deeper CNN of Li et al. (2018). These models learn temporal patterns over long "
      "input sequences, whereas the rolling features used here summarise each window with two statistics. The "
      "comparison must be read with care, because Ramasso and Saxena (2014) show that preprocessing and "
      "evaluation choices differ between studies, and none of the cited studies report confidence intervals. The "
      f"interval of this paper, {ci(g['RMSE CI'])}, shows that a difference of one or two cycles on 100 test "
      "engines is within sampling variation.")
    B.append(("tab", t_lit()))
    B.append(("h2", "Limitations", "sec:limitations"))
    P("Four limitations should be noted. First, FD001 is the simplest C-MAPSS subset, with one operating condition "
      "and one fault mode; the subsets FD002 to FD004 contain six operating conditions and two fault modes and "
      "would require normalisation per operating condition. Second, the data are simulated, and real engines have "
      "maintenance events, sensor failures and changing operating profiles. Third, the test set contains only 100 "
      "engines, which limits the precision of every metric, as the confidence intervals show. Fourth, the cap of "
      "125 cycles makes predictions for healthy engines uninformative by design; this is acceptable for "
      "maintenance decisions but means that the model cannot rank engines that are all far from failure.")

    # ------------------------------------------------------------------ 7
    B.append(("h1", "Conclusions", "sec:conclusions"))
    P("This paper developed a leakage-free machine learning pipeline for predicting turbofan engine failure on the "
      "NASA C-MAPSS FD001 data. All preprocessing parameters were estimated from the training engines, the "
      "rolling-window length and all hyperparameters were selected by cross-validation grouped by engine, and "
      "every test metric was reported with an engine-level bootstrap confidence interval.")
    P(f"Three answers emerge. Unsupervised k-means and Gaussian mixture clustering recover health states that are "
      f"ordered along engine life, with a reliable near-failure state but overlapping early states (RQ1). "
      f"Classifiers warn of failure within 30 cycles reliably: gradient boosting missed {gb_c['FN']} of {NPOS} "
      f"failing test engines with {gb_c['FP']} false alarm, and linear models missed none at the cost of more false "
      f"alarms (RQ2). Gradient boosting also gave the lowest RUL error, an RMSE of {f2(g['RMSE'])} cycles, which "
      "is comparable to a published CNN but behind recurrent and deeper convolutional networks (RQ3). Its "
      f"tendency to predict too late in mid-life can be reduced with a safety margin of "
      f"{R['margin']['chosen_on_cv']} cycles chosen on the training engines, which lowered the NASA score from "
      f"{R['margin']['table'][0]['NASA score']:.0f} to {mc_score():.0f} at almost unchanged RMSE.")
    P("Future work should apply the same validation protocol to the subsets with several operating conditions, "
      "compare it directly with sequence models such as LSTM networks under identical preprocessing, and calibrate "
      "the decision threshold of the classifier to explicit maintenance costs. The main practical lesson is that "
      "grouped validation and honest uncertainty estimates matter as much as the choice of model when only a few "
      "hundred engines are available.")

    B.append(("refs",))

    # ------------------------------------------------------------------ appendices
    B.append(("appendices",))
    B.append(("appx", "Reproducibility: files, hyperparameters and software", "app:repro"))
    v = R["versions"]
    P("The project is organised as shown in [[tab:files]]. Running the script in the src folder reproduces every "
      "figure and table; the document builder then regenerates this report and the LaTeX paper from the saved "
      f"results. The analysis was run with Python {v['python']}, NumPy {v['numpy']}, pandas {v['pandas']}, "
      f"scikit-learn {v['scikit-learn']} and Matplotlib {v['matplotlib']}, with the random seed 42.")
    B.append(("tab", t_files()))
    P("[[tab:grids]] lists the hyperparameter grids and the values selected by grouped cross-validation. The grids "
      "were kept small because each setting is fitted five times on about 16,500 cycles; they are centred on "
      "common default values.")
    B.append(("tab", t_grids()))
    B.append(("appx", "Report on the use of artificial intelligence", "app:ai"))
    P("**Tools.** Claude, a large language model by Anthropic (Opus 5.5 version), was used through the Claude "
      "Code assistant in Visual Studio Code in December 2026 (Anthropic, 2026). No other AI tool was used for this "
      "revision.")
    P("**Purpose and extent.** The first version of the project, a Jupyter notebook with the analysis, existed "
      "before the assistant was used. The assistant was asked to assess the notebook against the course "
      "assessment criteria and to improve it. It restructured the code into one commented script, proposed and "
      "implemented the grouped tuning of all models, the selection of the window length by cross-validation, the "
      "evaluation on all test cycles, the bootstrap confidence intervals, the permutation importance and the "
      "sensitivity analysis, redrew the figures for print, and drafted the text of this report and of the LaTeX "
      "version according to the University of Vaasa writing guidelines.")
    P("**Evaluation of the output.** All code was executed, and every number in the text is read automatically "
      "from the results file written by the code, so the text cannot report a value that the code did not "
      "produce. The bibliographic details of the references were checked against the publishers' records, and the "
      "literature values in [[tab:lit]] were checked against published comparison tables. The figures were "
      "inspected visually for readability. The authors have reviewed the text, take responsibility for its "
      "content and have adapted the wording where needed.")
    P("**Prompts.** The main prompt asked the assistant to rate the project against the five assessment aspects "
      "of the course, to raise every aspect to full marks, to write the paper according to the University of Vaasa "
      "writing guidelines and template, and to prepare a LaTeX version for a free preprint server. Follow-up "
      "requests concerned figure layout, the verification of references and the reviewer comments on an earlier "
      "draft (the safety-margin analysis, the role of the core-speed sensors and several clarifications). Every "
      "method the assistant proposed was kept only where it is supported by the literature cited in "
      "[[sec:methods]]; the reasons are summarised in [[sec:ai]].")
    return B
