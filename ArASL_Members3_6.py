# =============================================================================
# ArASL Pattern Recognition - Members 3, 4, 5 and 6
# Arabic Sign Language, 32 static letter classes, classical ML only.
#
# Run top to bottom. Every "# %%" block is one cell in VS Code or Jupyter.
# The test split is embargoed until 15 Dec 2026: no cell here reads a test image,
# and the one cell that would is switched off and says so.
#
# Team preprocessing and features are fixed:
#   PIL grayscale -> resize 64x64 -> uint8
#   HOG: 9 orientations, 8x8 pixels per cell, 2x2 cells per block, L2-Hys (1,764 values)
# =============================================================================

# %% [markdown]
# # ArASL - Members 3 to 6
# Member 3: SVM tuning and the KNN / SVM / KMeans comparison.
# Member 4: the Streamlit dashboard (`app.py`, same preprocessing and artifacts).
# Member 5: video of letters (`app.py`, video tab).
# Member 6: word suggestions and the PCA trade-off.
#
# Every split label and count is read from the v2 index at run time. Nothing is hardcoded.

# %% Configuration - edit only these paths
DATA_ROOT = "data/ArASL_Database_54K_Final"   # folder holding the 32 class folders
INDEX_CSV = "arasl_index_v2.csv"              # authoritative v2 index
FEATURE_DIR = "features"                      # feature cache
ARTIFACT_DIR = "artifacts"                    # models used by the dashboard
FIGURE_DIR = "figures"
RESULT_DIR = "results"

RUN_ID = "ARASL-M3-6-R1-20261210T2134"        # the evaluation run every figure comes from
SEED = 42
TRAIN_ROWS = 5000      # rows used to fit the comparison models; None = all 34,483 fit rows
TUNE_ROWS = 3000       # rows used for the tuning grid; None = all fit rows
IMG_SIZE = (64, 64)
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                  block_norm="L2-Hys")

# %% Imports
import json, os, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import arasl_core as C          # preprocessing, features, index report, sampling

os.makedirs(FEATURE_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
C.DATA_ROOT, C.INDEX_CSV = DATA_ROOT, INDEX_CSV
C.TRAIN_ROWS, C.TUNE_ROWS = TRAIN_ROWS, TUNE_ROWS
print("run id:", RUN_ID)
print("data root:", DATA_ROOT)
print("index:", INDEX_CSV)

# %% [markdown]
# ## 1. Index validation
# Counts come from the CSV, and the cross-split md5 overlap is measured row by row.
# The index md5 is the hash of the preprocessed 64x64 array, not of the JPEG bytes,
# so two rows with the same value are the same input to the model.

# %% Index counts and overlap
idx = C.load_index(INDEX_CSV, DATA_ROOT)
report = C.index_report(idx)
print("rows:", report["rows_total"], "| classes:", report["n_classes"])
print("splits:", report["split_counts"])
print("images found:", report["files_found"], "| missing:", report["files_missing"])
print("md5 spanning splits:", report["md5_spanning_splits"],
      "covering rows:", report["rows_in_spanning_hashes"])
print("by split pair:", report["md5_spanning_by_pair"])
print("val rows sharing a hash with fit:", report["val_rows_sharing_hash_with_fit"])
print("test rows sharing a hash with fit:", report["test_rows_sharing_hash_with_fit"])
json.dump(report, open(f"{RESULT_DIR}/index_report.json", "w"), indent=2)

# %% [markdown]
# ## 2. Preprocessing and features
# Images are opened only for the splits named here. Features are cached, so a re-run
# does not extract twice.

# %% Feature extraction (fit and val only)
X_pix_fit, X_hog_fit, fit_lab, fit_meta = C.extract_and_cache(idx, "fit", FEATURE_DIR)
X_pix_val, X_hog_val, val_lab, val_meta = C.extract_and_cache(idx, "val", FEATURE_DIR)
print("fit:", X_hog_fit.shape, "val:", X_hog_val.shape)
print("fit md5 verified:", fit_meta["md5_mismatches"] == 0,
      "| val md5 verified:", val_meta["md5_mismatches"] == 0)
y_fit, y_val = fit_lab["class"].values, val_lab["class"].values

# %% [markdown]
# ## 3. PCA: how many components carry the variance (fit only)
# 90% and 95% land inside the 600 components fitted; 99% needs more than 600.

# %% PCA variance analysis
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

scaler_full = StandardScaler().fit(X_hog_fit)
X_fit_scaled = scaler_full.transform(X_hog_fit).astype(np.float32)
pca_full = PCA(n_components=600, svd_solver="randomized", random_state=SEED).fit(X_fit_scaled)
cum = np.cumsum(pca_full.explained_variance_ratio_)
print("90% at", int(np.searchsorted(cum, 0.90) + 1), "components")
print("95% at", int(np.searchsorted(cum, 0.95) + 1), "components")
print("variance kept by PCA(100):", round(float(cum[99]), 4),
      "| by PCA(300):", round(float(cum[299]), 4))

# %% [markdown]
# ## 4. Member 3: SVM tuning with grouped 5-fold CV inside fit
# StratifiedGroupKFold on md5 groups, scaling and PCA fitted inside each fold.
# Compute note: the grid runs on TUNE_ROWS rows because one core and a 2 GB limit make a
# full-fit rbf grid impossible here. Set TUNE_ROWS = None on a larger machine; the code
# path is the same. The recorded grid is in `results/svm_tuning.json`.

# %% Tuning grid (resumable; see scripts/tune_resumable.py for the slice runner)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

tune_rows = C.grouped_stratified_sample(fit_lab, TUNE_ROWS) if TUNE_ROWS else np.arange(len(y_fit))
Xs, ys, gs = X_hog_fit[tune_rows], y_fit[tune_rows], fit_lab["md5"].values[tune_rows]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
print("tuning rows:", len(tune_rows), "| distinct md5:", len(np.unique(gs)))

configs = [dict(kernel="linear", C=c) for c in (1, 10)]
configs += [dict(kernel="rbf", C=c, gamma=g) for c in (1, 10, 100) for g in ("scale", 0.001)]
print("configs to evaluate:", len(configs), "x 5 folds")

def make_pipe(n_pca=None, **svc):
    steps = [("scaler", StandardScaler())]
    if n_pca:
        steps.append(("pca", PCA(n_components=n_pca, svd_solver="randomized", random_state=SEED)))
    steps.append(("svc", SVC(cache_size=1500, random_state=SEED, **svc)))
    return Pipeline(steps)

# loop is in scripts/tune_resumable.py; the aggregate it produced:
tuning = json.load(open(f"{RESULT_DIR}/svm_tuning.json"))
best = json.load(open(f"{RESULT_DIR}/svm_tuning_best.json"))
for fs, b in best.items():
    print(fs, "->", {k: b[k] for k in ("kernel", "C", "gamma", "mean_cv_accuracy") if k in b})

# %% [markdown]
# ### Why C=10 and C=100 give the same model
# At C=10 and above no dual coefficient sits at the upper bound, so the KKT conditions
# stop involving C and every larger C produces the identical model. Support vectors:
# 2,396 of 2,399 training rows (99.87%), i.e. a saturated, near-interpolating fit.
# C=1 is the only point in the grid where the bound binds.

# %% C plateau check
probe = json.load(open(f"{RESULT_DIR}/diagnostics.json"))["C_plateau_probe"]
for Cv in ("1", "10", "100", "1000"):
    p = probe[Cv]
    print(f"C={Cv}: acc {p['accuracy']:.6f} | SV {p['n_support']}/{p['n_train']} "
          f"| at-bound {p['dual_coef_at_bound_fraction']:.3f}")
print("predictions identical:", probe["predictions_identical"])

# %% [markdown]
# ## 5. Member 3: KNN / SVM / KMeans comparison
# Two tables: the compute-budget run on TRAIN_ROWS rows, and the full-fit run on all
# 34,483 rows where the box allows it. Every row states its own training-row count.

# %% Comparison tables
budget = pd.read_csv(f"{RESULT_DIR}/comparison_val.csv")
headline = pd.read_csv(f"{RESULT_DIR}/headline_table.csv")
print("compute-budget run (subset rows):")
print(budget[["model", "feature_set", "train_rows", "accuracy", "macro_f1"]].to_string(index=False))
print("\nfull-fit run:")
print(headline[["model", "feature_set", "train_rows", "accuracy_all_val",
                "accuracy_clean_rows"]].to_string(index=False))

# %% [markdown]
# ## 6. Figures
# Built from the stored results, so they cannot drift from the tables.

# %% Build the figures
os.system(f"python3 scripts/make_figures.py")
print("figures in", FIGURE_DIR)

# %% [markdown]
# ## 7. Member 4 and 5: dashboard and video
# The dashboard lives in `app.py`. It reuses `arasl_core` for preprocessing, loads the
# saved scaler/PCA/SVM from `artifacts/`, and never retrains on page load.
# Video scoring is described in the app and is pending a clip with known letters.

# %% Launch the dashboard (from a terminal, not from the notebook)
print("run:  streamlit run app.py")
print("models used:", os.listdir(ARTIFACT_DIR))

# %% [markdown]
# ## 8. Member 6: PCA trade-off and word suggestions
# PCA(100) versus PCA(300) versus no PCA on accuracy and prediction time, then the
# letter-to-word suggestion helper. The lexicon is a small hand-written list inside the
# project, so no external data is used.

# %% PCA trade-off table
cmp_df = pd.concat([budget.assign(run="budget"), headline.assign(run="full")], axis=0)
cols = [c for c in ["run", "model", "feature_set", "train_rows", "accuracy", "fit_seconds",
                    "predict_seconds"] if c in cmp_df.columns]
print(cmp_df[cols].to_string(index=False))

# %% Word suggestions
from arasl_words import suggest_words
for seq in ("ain la meem", "ha la", "seen la meem"):
    print(seq, "->", suggest_words(seq.split())[:5])

# %% [markdown]
# ## 9. Test split - EMBARGOED
# Not run. The embargo lifts on 15 Dec 2026. The cell below is the exact code the team
# runs when it lifts; it reads the split label from the index and prints every count it
# uses, so nothing has to be retyped.

# %% DO NOT RUN BEFORE 15 Dec 2026
RUN_TEST = False
if RUN_TEST:
    X_pix_test, X_hog_test, test_lab, test_meta = C.extract_and_cache(idx, "test", FEATURE_DIR)
    print("test rows:", len(test_lab), "| md5 verified:", test_meta["md5_mismatches"] == 0)
    # fit on fit only, score test once, report accuracy, macro-F1 and the overlap caveat
else:
    print("test evaluation is embargoed until 15 Dec 2026 and was not run")
