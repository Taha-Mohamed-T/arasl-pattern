# =============================================================================
# ArASL - full-fit SVM (rbf) for the team's own machine / Colab
#
# Paste this whole file into ONE Colab cell and run it. Self-contained: it imports
# nothing from our project and needs only the v2 index CSV and the image folder.
#
# What it does
#   1. reads the authoritative v2 index and keeps only fit and val rows; the test
#      split is never read, listed, hashed or opened
#   2. extracts the fixed features with the team's preprocessing, cached in .npy with
#      a JSON sidecar (no pickle), keyed to the data root and a content fingerprint
#   3. fits one SVC (rbf, C=10, gamma=scale) on ALL fit rows with the recorded seed
#   4. scores the val split only
#   5. writes one row whose columns match results/headline_table.csv exactly, plus a
#      separate manifest holding run id, versions, hardware, timings and cache state
#
# By default this runs ONE rbf fit and stops. Section 9 (full-fit LinearSVC, its own row)
# is off unless you set RUN_LINEAR_SVC = True at the top of that section.
#
# Timing on your machine is NOT comparable with ours.
# =============================================================================

# STATUS: UNTESTED CODE. This cell has been syntax-checked only. It has never been
# executed end to end, on our machine or any other: full fit does not fit in our
# compute budget, so neither the rbf fit nor the LinearSVC section has run. Treat the
# first Colab run as its first test and check the printed split counts and the
# convergence flag before trusting a row it writes.
# -----------------------------------------------------------------------------

# %% ---------------------------------------------------------------------------
# 1. Configuration
# -----------------------------------------------------------------------------
DATA_ROOT = "data/ArASL_Database_54K_Final"   # folder containing the 32 class folders
INDEX_CSV = "arasl_index_v2.csv"              # authoritative v2 index
CACHE_DIR = "arasl_cache"                     # .npy feature cache
OUT_CSV = "fullfit_svm_rbf_row.csv"           # one row, headline_table.csv schema
OUT_MANIFEST = "fullfit_svm_rbf_manifest.json"

SEED = 42
SVC_C = 10
SVC_GAMMA = "scale"
IMG_SIZE = (64, 64)
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                  block_norm="L2-Hys")
HOG_DIM = 1764
# Full-content fingerprint is slower but notices an image edited without changing its
# size. Set False for a fast (name, size) fingerprint.
FINGERPRINT_CONTENT = True
HEADLINE_HEADER = ["run_id", "model", "model_label", "feature_set", "train_rows", "train_mode",
                   "eval_split", "eval_rows", "fit_seconds", "predict_seconds", "params",
                   "accuracy_all_val", "macro_f1_all_val", "accuracy_shared_rows",
                   "n_shared_rows", "accuracy_clean_rows", "n_clean_rows"]

# %% ---------------------------------------------------------------------------
# 2. Imports and run identity
# -----------------------------------------------------------------------------
import hashlib, json, os, platform, time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import skimage
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RUN_ID = f"ARASL-COLAB-RBF-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
VERSIONS = {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "scikit-image": skimage.__version__}
print("run id:", RUN_ID)
print("library versions:", VERSIONS)
print("timing note: fit and predict times are from this machine only and are not "
      "comparable with the times in our tables.")

# %% ---------------------------------------------------------------------------
# 3. Index, path resolution and containment check
# -----------------------------------------------------------------------------
if not os.path.exists(INDEX_CSV):
    raise FileNotFoundError(f"index not found: {INDEX_CSV}")
root = os.path.realpath(DATA_ROOT)
if not os.path.isdir(root):
    raise FileNotFoundError(f"data root not found: {DATA_ROOT}")

idx = pd.read_csv(INDEX_CSV, dtype=str, keep_default_na=False)
need = {"image_id", "file_name", "class", "md5", "split"}
if need - set(idx.columns):
    raise ValueError(f"index is missing columns: {sorted(need - set(idx.columns))}")

active = idx[idx["split"].isin(["fit", "val"])].copy()
assert set(active["split"].unique()) <= {"fit", "val"}, "only fit and val may be read"

def resolve_image(row):
    rel = row["rel_path"] if "rel_path" in row and row["rel_path"] else f"{row['class']}/{row['file_name']}"
    path = os.path.realpath(os.path.join(root, *str(rel).split("/")))
    # containment: the resolved path must sit inside the resolved data root
    if os.path.commonpath([root, path]) != root:
        raise ValueError(f"path escapes the data root: {rel}")
    return path

active["path"] = active.apply(resolve_image, axis=1)
missing = int((~active["path"].map(os.path.exists)).sum())
if missing:
    raise FileNotFoundError(f"{missing} images not found under {DATA_ROOT!r}")

print("\nsplit counts read from the index (all rows):")
print(idx["split"].value_counts().to_string())
print(f"\nrows this cell will open: {len(active)} "
      f"(fit {(active['split'] == 'fit').sum()}, val {(active['split'] == 'val').sum()})")
print("the test split is excluded here and is never opened by this cell")
print("all image paths resolve inside the data root")

# %% ---------------------------------------------------------------------------
# 4. Cache fingerprint
#    Invalidated by: a different data root, a different index file, different
#    preprocessing or HOG settings, or any image whose name/size (or content, when
#    FINGERPRINT_CONTENT is on) changed. Editing an image without changing its size is
#    only noticed with FINGERPRINT_CONTENT = True.
# -----------------------------------------------------------------------------
def image_fingerprint(df):
    h = hashlib.sha256()
    for rel, path in sorted(zip(df["path"], df["path"])):
        st = os.stat(path)
        h.update(os.path.basename(rel).encode())
        h.update(str(st.st_size).encode())
        if FINGERPRINT_CONTENT:
            with open(path, "rb") as fh:
                h.update(hashlib.sha256(fh.read()).digest())
    return h.hexdigest()

index_sha = hashlib.sha256(open(INDEX_CSV, "rb").read()).hexdigest()
cfg = {"root": root, "index_sha256": index_sha, "img_size": IMG_SIZE,
       "hog": {k: (list(v) if isinstance(v, tuple) else v) for k, v in HOG_PARAMS.items()},
       "hog_dim": HOG_DIM, "fingerprint_content": FINGERPRINT_CONTENT}
os.makedirs(CACHE_DIR, exist_ok=True)

# %% ---------------------------------------------------------------------------
# 5. Feature extraction with a validated cache
# -----------------------------------------------------------------------------
def load_gray(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize(IMG_SIZE), dtype=np.uint8)

def build_split(df, split, fingerprint):
    part = df[df["split"] == split].reset_index(drop=True)
    key = hashlib.sha256(json.dumps({**cfg, "split": split, "images": fingerprint},
                                    sort_keys=True).encode()).hexdigest()[:16]
    npy = os.path.join(CACHE_DIR, f"hog_{split}_{key}.npy")
    ids_path = os.path.join(CACHE_DIR, f"hog_{split}_{key}_ids.json")

    if os.path.exists(npy) and os.path.exists(ids_path):
        X = np.load(npy, allow_pickle=False)
        cached_ids = json.load(open(ids_path))["image_ids"]
        same_ids = [str(x) for x in cached_ids] == [str(x) for x in part["image_id"].tolist()]
        if X.shape == (len(part), HOG_DIM) and X.dtype == np.float32 and same_ids:
            print(f"  {split}: cache hit -> {X.shape}")
            return X, part
        print(f"  {split}: cache did not validate (shape {X.shape}, ids match {same_ids}); rebuilding")

    X = np.zeros((len(part), HOG_DIM), dtype=np.float32)
    t0 = time.time()
    for i, path in enumerate(part["path"]):
        X[i] = hog(load_gray(path), **HOG_PARAMS).astype(np.float32)
        if (i + 1) % 5000 == 0:
            print(f"  {split}: {i+1}/{len(part)} ({time.time()-t0:.0f}s)", flush=True)
    np.save(npy, X)
    json.dump({"image_ids": [str(x) for x in part["image_id"].tolist()], "shape": list(X.shape),
               "dtype": "float32", "key": key}, open(ids_path, "w"))
    print(f"  {split}: extracted {X.shape} in {time.time()-t0:.1f}s and cached")
    return X, part

print("\nextracting features")
fingerprint = image_fingerprint(active)
X_fit, fit_part = build_split(active, "fit", fingerprint)
X_val, val_part = build_split(active, "val", fingerprint)
y_fit = fit_part["class"].values
y_val = val_part["class"].values

# %% ---------------------------------------------------------------------------
# 6. One fit on all fit rows, score val only
#    Precision parity with our recorded run: HOG is float32 from uint8 images, the
#    scaler is fitted on float32 and the transform is cast back to float32, and the SVC
#    receives the same float32 matrix our run fed it. No resampling, no normalisation
#    change.
# -----------------------------------------------------------------------------
scaler = StandardScaler().fit(X_fit)
X_fit_s = scaler.transform(X_fit).astype(np.float32)
X_val_s = scaler.transform(X_val).astype(np.float32)
print(f"\nfitting SVC(rbf, C={SVC_C}, gamma={SVC_GAMMA}) on {len(y_fit)} fit rows, "
      f"input dtype {X_fit_s.dtype}")
t0 = time.time()
svc = SVC(kernel="rbf", C=SVC_C, gamma=SVC_GAMMA, cache_size=1000, random_state=SEED)
svc.fit(X_fit_s, y_fit)
fit_seconds = time.time() - t0

t0 = time.time()
pred = svc.predict(X_val_s)
predict_seconds = time.time() - t0

acc = float(accuracy_score(y_val, pred))
macro_f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
print(f"val accuracy {acc:.4f} | macro-F1 {macro_f1:.4f} "
      f"| fit {fit_seconds:.1f}s | predict {predict_seconds:.1f}s | support vectors {svc.n_support_.sum()}")

# %% ---------------------------------------------------------------------------
# 7. Overlap check
# -----------------------------------------------------------------------------
fit_hashes = set(fit_part["md5"].values)
shared = val_part["md5"].isin(fit_hashes).values
acc_shared = float(accuracy_score(y_val[shared], pred[shared])) if shared.any() else None
acc_clean = float(accuracy_score(y_val[~shared], pred[~shared]))
print(f"\nval rows sharing an md5 with the {len(fit_part)} fit rows used here: "
      f"{int(shared.sum())} of {len(y_val)}")
print(f"accuracy on those overlapping rows: {acc_shared}")
print(f"accuracy on the remaining {int((~shared).sum())} rows: {acc_clean:.4f}")
print("observations from this check, not a correction applied to the headline")

# %% ---------------------------------------------------------------------------
# 8. Export: one row in the headline_table.csv schema, manifest separate
# -----------------------------------------------------------------------------
row = {"run_id": RUN_ID, "model": "svm_rbf", "model_label": "SVM (rbf, tuned, full fit)",
       "feature_set": "hog", "train_rows": int(len(y_fit)), "train_mode": "full",
       "eval_split": "val", "eval_rows": int(len(y_val)),
       "fit_seconds": round(fit_seconds, 1), "predict_seconds": round(predict_seconds, 1),
       "params": json.dumps({"kernel": "rbf", "C": SVC_C, "gamma": SVC_GAMMA, "seed": SEED}),
       "accuracy_all_val": acc, "macro_f1_all_val": macro_f1,
       "accuracy_shared_rows": acc_shared, "n_shared_rows": int(shared.sum()),
       "accuracy_clean_rows": acc_clean, "n_clean_rows": int((~shared).sum())}
out = pd.DataFrame([row])[HEADLINE_HEADER]
out.to_csv(OUT_CSV, index=False)

manifest = {"run_id": RUN_ID, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "library_versions": VERSIONS, "hardware": platform.platform(),
            "cpu_count": os.cpu_count(), "timings": {"fit_seconds": round(fit_seconds, 1),
                                                     "predict_seconds": round(predict_seconds, 1)},
            "cache": {"dir": CACHE_DIR, "fingerprint": fingerprint,
                      "fingerprint_content": FINGERPRINT_CONTENT},
            "index_sha256": index_sha, "data_root_resolved": root,
            "train_rows": int(len(y_fit)), "eval_rows": int(len(y_val)),
            "test_split_read": False, "scoring": "validation only",
            "note": "timing is host-specific and not comparable with other machines"}
json.dump(manifest, open(OUT_MANIFEST, "w"), indent=2)

print(f"\nwrote {OUT_CSV} and {OUT_MANIFEST}")
print(out.T.to_string())

# %% ---------------------------------------------------------------------------
# 9. OPTIONAL: separate full-fit LinearSVC run (own row, same scope and schema)
#    Off by default so a normal run does one rbf fit and stops. To switch it on, set
#    RUN_LINEAR_SVC = True below.
#    This is the linear SVM baseline. The 30-epoch SGD hinge result in our tables stays
#    an exploratory row, not this baseline. If the solver does not converge the row is
#    still written but flagged, and it is left out of the headline comparison.
# -----------------------------------------------------------------------------
RUN_LINEAR_SVC = False   # set True to also fit the full-fit LinearSVC and write its row

if not RUN_LINEAR_SVC:
    print("\nLinearSVC section skipped (RUN_LINEAR_SVC = False): one rbf fit only.")
else:
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.svm import LinearSVC

    LIN_MAX_ITER = 5000
    LIN_C = 1.0
    lin_run_id = RUN_ID.replace("-RBF-", "-LINEAR-")
    print(f"\nfitting LinearSVC(C={LIN_C}, max_iter={LIN_MAX_ITER}) on {len(y_fit)} fit rows")
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        lin = LinearSVC(C=LIN_C, loss="hinge", dual=True, max_iter=LIN_MAX_ITER, tol=1e-4,
                        random_state=SEED)
        lin.fit(X_fit_s, y_fit)
    lin_fit_seconds = time.time() - t0
    conv_warn = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    n_iter = int(getattr(lin, "n_iter_", -1))
    converged = (n_iter < LIN_MAX_ITER) and not conv_warn
    print(f"  n_iter={n_iter} of max_iter={LIN_MAX_ITER}; converged={converged}")
    if not converged:
        print("  NOT CONVERGED - this row is flagged and excluded from the headline comparison.")
        for m in conv_warn:
            print("  warning:", m)
    t0 = time.time()
    lin_pred = lin.predict(X_val_s)
    lin_predict_seconds = time.time() - t0
    lin_acc = float(accuracy_score(y_val, lin_pred))
    lin_f1 = float(f1_score(y_val, lin_pred, average="macro", zero_division=0))
    lin_shared = float(accuracy_score(y_val[shared], lin_pred[shared])) if shared.any() else None
    lin_clean = float(accuracy_score(y_val[~shared], lin_pred[~shared]))
    print(f"  val accuracy {lin_acc:.4f} | macro-F1 {lin_f1:.4f}")
    lin_row = {"run_id": lin_run_id, "model": "svm_linear", "model_label": "LinearSVC (full fit)",
               "feature_set": "hog", "train_rows": int(len(y_fit)),
               "train_mode": "full" if converged else "full (not converged)",
               "eval_split": "val", "eval_rows": int(len(y_val)),
               "fit_seconds": round(lin_fit_seconds, 1),
               "predict_seconds": round(lin_predict_seconds, 1),
               "params": json.dumps({"loss": "hinge", "C": LIN_C, "max_iter": LIN_MAX_ITER,
                                     "n_iter": n_iter, "converged": converged, "seed": SEED}),
               "accuracy_all_val": lin_acc, "macro_f1_all_val": lin_f1,
               "accuracy_shared_rows": lin_shared, "n_shared_rows": int(shared.sum()),
               "accuracy_clean_rows": lin_clean, "n_clean_rows": int((~shared).sum())}
    LIN_OUT_CSV = "fullfit_linearsvc_row.csv"
    pd.DataFrame([lin_row])[HEADLINE_HEADER].to_csv(LIN_OUT_CSV, index=False)
    lin_manifest = {**manifest, "run_id": lin_run_id, "model": "svm_linear",
                    "converged": converged, "n_iter": n_iter, "max_iter": LIN_MAX_ITER,
                    "in_headline_comparison": converged,
                    "timings": {"fit_seconds": round(lin_fit_seconds, 1),
                                "predict_seconds": round(lin_predict_seconds, 1)}}
    LIN_OUT_MANIFEST = "fullfit_linearsvc_manifest.json"
    json.dump(lin_manifest, open(LIN_OUT_MANIFEST, "w"), indent=2)
    print(f"\nwrote {LIN_OUT_CSV} and {LIN_OUT_MANIFEST}")
