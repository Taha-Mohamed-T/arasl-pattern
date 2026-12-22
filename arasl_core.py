"""
ArASL Pattern Recognition - shared pipeline module (Members 3-6).

One definition of preprocessing, features and split loading, used by both the
notebook cells and the Streamlit dashboard, so training and serving cannot drift.

Team preprocessing (fixed, do not change):
    PIL grayscale -> resize to 64x64 -> uint8
Team HOG (fixed):
    orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys"

The split is NEVER rebuilt here. Every split label and count is read from the
authoritative v2 index CSV at run time.
"""

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog

# ---------------------------------------------------------------------------
# Configurable constants. No absolute paths anywhere in this project.
# ---------------------------------------------------------------------------
DATA_ROOT = "data/ArASL_Database_54K_Final"      # image root: <DATA_ROOT>/<class>/<file_name>
INDEX_CSV = "arasl_index_v3.csv"                 # authoritative v3 split index
FEATURE_DIR = "features"
ARTIFACT_DIR = "artifacts"
FIGURE_DIR = "figures"

IMG_SIZE = (64, 64)
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
)
PCA_COMPONENTS = (100, 300)
ACTIVE_SPLITS = ("fit", "val", "test")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Run-size controls. The code is correct at full scale; only these defaults are
# reduced so the whole pipeline fits on one CPU core in short slices.
# Set TRAIN_ROWS = None to train every model on all 34,483 fit rows.
# ---------------------------------------------------------------------------
TRAIN_ROWS = 5000        # rows used to fit the comparison models (None = all 34,483 fit rows)
TUNE_ROWS = 3000         # rows used for the SVM tuning grid (None = all fit rows)
SILHOUETTE_SAMPLE = 2000 # rows sampled to estimate silhouette per feature space


def resolve_root(root_hint=None):
    """Return a directory that actually holds INDEX_CSV, searching upward from the cwd.

    Keeps the project runnable whether the notebook is opened in the project root
    or one level below it, without any absolute path.
    """
    if root_hint:
        return os.path.abspath(root_hint)
    here = os.path.abspath(os.getcwd())
    for cand in [here] + [os.path.dirname(here)] * 0 + _parents(here):
        if os.path.exists(os.path.join(cand, INDEX_CSV)):
            return cand
    return here


def _parents(path):
    out = []
    p = path
    while True:
        parent = os.path.dirname(p)
        if parent == p:
            break
        out.append(parent)
        p = parent
    return out


def load_index(index_csv=INDEX_CSV, data_root=DATA_ROOT, check_paths=True):
    """Load the authoritative v2 index and verify that every row's image exists."""
    df = pd.read_csv(index_csv, dtype=str, keep_default_na=False)
    required = {"image_id", "file_name", "class", "md5", "split"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"index is missing columns: {sorted(missing_cols)}")
    if "rel_path" in df.columns and (df["rel_path"] != "").all():
        df["path"] = df["rel_path"].map(lambda r: os.path.join(data_root, *str(r).split("/")))
    else:
        df["path"] = df.apply(
            lambda r: os.path.join(data_root, r["class"], r["file_name"]), axis=1
        )
    if check_paths:
        exists = df["path"].map(os.path.exists)
        df["file_exists"] = exists
    return df


def index_report(df):
    """Counts and overlap figures measured from the index itself (no hardcoding)."""
    rep = {}
    rep["rows_total"] = int(len(df))
    rep["n_classes"] = int(df["class"].nunique())
    rep["classes"] = sorted(df["class"].unique().tolist())
    rep["split_counts"] = {k: int(v) for k, v in df["split"].value_counts().items()}
    rep["per_class_split"] = pd.crosstab(df["class"], df["split"]).to_dict()
    if "file_exists" in df.columns:
        rep["files_found"] = int(df["file_exists"].sum())
        rep["files_missing"] = int((~df["file_exists"]).sum())

    act = df[df["split"].isin(ACTIVE_SPLITS)]
    per_hash = act.groupby("md5")["split"].agg(lambda s: sorted(set(s)))
    spanning = per_hash[per_hash.map(len) > 1]
    rep["md5_distinct_active"] = int(act["md5"].nunique())
    rep["md5_spanning_splits"] = int(len(spanning))
    rep["rows_in_spanning_hashes"] = int(act[act["md5"].isin(spanning.index)].shape[0])
    pairs = {}
    from itertools import combinations
    for _, splits in spanning.items():
        for a, b in combinations(splits, 2):
            pairs[f"{a}-{b}"] = pairs.get(f"{a}-{b}", 0) + 1
    rep["md5_spanning_by_pair"] = pairs
    for s in ACTIVE_SPLITS:
        own = act[act["split"] == s]
        other_hashes = act[act["split"] != s]["md5"]
        shared = own[own["md5"].isin(other_hashes)]
        rep[f"{s}_rows_sharing_hash_other_splits"] = int(len(shared))
        rep[f"{s}_distinct_md5"] = int(own["md5"].nunique())
        rep[f"{s}_duplicate_rows_within_split"] = int(len(own) - own["md5"].nunique())
    for s in ("val", "test"):
        fit_hashes = act[act["split"] == "fit"]["md5"]
        rep[f"{s}_rows_sharing_hash_with_fit"] = int(
            act[(act["split"] == s) & (act["md5"].isin(fit_hashes))].shape[0]
        )
    return rep


# ---------------------------------------------------------------------------
# Image loading and features
# ---------------------------------------------------------------------------
def load_gray(path):
    """Team preprocessing: PIL grayscale, resize to 64x64, uint8."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize(IMG_SIZE), dtype=np.uint8)


def hog_features(gray_uint8):
    """HOG descriptor for one 64x64 uint8 image (1764 values)."""
    return hog(gray_uint8, **HOG_PARAMS).astype(np.float32)


def md5_of_preprocessed(gray_uint8):
    """MD5 of the preprocessed 64x64 uint8 array.

    The team's v2 index stores this hash (not the hash of the JPEG bytes), so two
    rows sharing a value really are the same 64x64 input to the model.
    """
    return hashlib.md5(np.ascontiguousarray(gray_uint8).tobytes()).hexdigest()


def build_split_features(df, split, verbose=True, verify_md5=True, log_every=2000):
    """Read images for one split and return raw pixels, HOG, labels and group ids.

    Only the splits you pass in are ever opened, so the test split stays untouched.
    """
    part = df[df["split"] == split].reset_index(drop=True)
    n = len(part)
    X_pix = np.zeros((n, IMG_SIZE[0] * IMG_SIZE[1]), dtype=np.uint8)
    X_hog = np.zeros((n, 1764), dtype=np.float32)
    md5_mismatch, unreadable = [], []
    pixel_md5 = np.empty(n, dtype=object)
    t0 = time.time()
    for i in range(n):
        row = part.iloc[i]
        path = row["path"]
        try:
            gray = load_gray(path)
        except Exception as exc:  # unreadable / corrupt file
            unreadable.append((row["image_id"], str(exc)))
            continue
        X_pix[i] = gray.reshape(-1)
        X_hog[i] = hog_features(gray)
        if verify_md5:
            # the index stores the hash of the preprocessed 64x64 uint8 array
            got = hashlib.md5(gray.tobytes()).hexdigest()
            pixel_md5[i] = got
            if got != row["md5"]:
                md5_mismatch.append(row["image_id"])
        if verbose and (i + 1) % log_every == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"  {split}: {i+1}/{n} images | {rate:.0f} img/s | {time.time()-t0:.0f}s", flush=True)
    if verbose:
        print(f"  {split}: done {n} images in {time.time()-t0:.1f}s", flush=True)
    meta = {
        "split": split,
        "rows": int(n),
        "seconds": round(time.time() - t0, 1),
        "md5_verified": bool(verify_md5),
        "md5_mismatches": int(len(md5_mismatch)),
        "md5_mismatch_ids": md5_mismatch[:20],
        "unreadable": int(len(unreadable)),
        "unreadable_ids": unreadable[:20],
        "md5_kind": "md5 of decoded pixel array (matches the v2 index column)",
    }
    return X_pix, X_hog, part, meta


def cache_paths(split, feature_dir=FEATURE_DIR):
    os.makedirs(feature_dir, exist_ok=True)
    return {
        "pix": os.path.join(feature_dir, f"{split}_pix.npy"),
        "hog": os.path.join(feature_dir, f"{split}_hog.npy"),
        "meta": os.path.join(feature_dir, f"{split}_meta.json"),
        "labels": os.path.join(feature_dir, f"{split}_labels.csv"),
    }


def extract_and_cache(df, split, feature_dir=FEATURE_DIR, verify_md5=True):
    """Extract features for one split and cache them; reuse the cache when it exists."""
    paths = cache_paths(split, feature_dir)
    if all(os.path.exists(p) for p in paths.values()):
        X_pix = np.load(paths["pix"])
        X_hog = np.load(paths["hog"])
        labels = pd.read_csv(paths["labels"], dtype={"image_id": str})
        with open(paths["meta"]) as fh:
            meta = json.load(fh)
        print(f"  {split}: loaded cache {X_pix.shape[0]} rows from {feature_dir}/", flush=True)
        return X_pix, X_hog, labels, meta
    X_pix, X_hog, labels, meta = build_split_features(df, split, verify_md5=verify_md5)
    np.save(paths["pix"], X_pix)
    np.save(paths["hog"], X_hog)
    labels.to_csv(paths["labels"], index=False)
    with open(paths["meta"], "w") as fh:
        json.dump(meta, fh, indent=2)
    return X_pix, X_hog, labels, meta


def grouped_stratified_sample(labels, n_total, seed=RANDOM_STATE):
    """Pick n_total fit rows, roughly proportional per class, never two rows of one md5.

    Used to keep a compute-bounded but md5-disjoint training set: duplicate images
    never straddle the training rows and the rows they are scored against.
    """
    rng = np.random.RandomState(seed)
    y = labels["class"].values
    md5 = labels["md5"].values
    classes = np.unique(y)
    chosen, seen = [], set()
    for c in classes:
        quota = int(round(n_total * (y == c).sum() / len(y)))
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        taken = 0
        for i in idx:
            if md5[i] in seen:
                continue
            chosen.append(i); seen.add(md5[i]); taken += 1
            if taken >= quota:
                break
    return np.array(sorted(chosen))


# ---------------------------------------------------------------------------
# Pickle-free artifact serialisation.
# artifacts/model_arrays.npz holds the plain arrays needed to rebuild the
# estimator; nothing in it is executed on load. Use this when you do not want
# to unpickle a joblib file.
# ---------------------------------------------------------------------------
ARRAY_ARTIFACT = os.path.join("artifacts", "model_arrays.npz")


def export_model_arrays(model, path=ARRAY_ARTIFACT, run_id="", meta=None):
    """Write scaler/PCA/SVC arrays to a plain .npz. Returns the path."""
    import numpy as np
    steps = list(model.steps)
    scaler = steps[0][1]
    pca = steps[1][1]
    svc = steps[2][1]
    payload = {
        "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
        "pca_components": pca.components_, "pca_mean": pca.mean_,
        "pca_explained_variance": pca.explained_variance_,
        "pca_explained_variance_ratio": pca.explained_variance_ratio_,
        "pca_singular_values": pca.singular_values_,
        "svc_support_vectors": svc.support_vectors_,
        "svc_dual_coef": svc.dual_coef_, "svc_intercept": svc.intercept_,
        "svc_n_support": svc.n_support_.astype(np.int32),
        "svc_support": svc.support_.astype(np.int32),
        "svc_probA": svc.probA_, "svc_probB": svc.probB_,
        "svc_probability": np.array([bool(svc.probability)]),
        "svc_classes": np.array(list(svc.classes_), dtype="<U32"),
        "svc_gamma": np.array([svc._gamma]), "svc_C": np.array([svc.C]),
        "run_id": np.array([run_id], dtype="<U64"),
        "classes": np.array(list(svc.classes_), dtype="<U32"),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def load_model_from_arrays(path=ARRAY_ARTIFACT):
    """Rebuild the estimator from the .npz without unpickling anything.

    The arrays are plain numbers, loaded with allow_pickle=False. Because the fitted
    attributes are restored by hand rather than by fit(), this loader depends on
    private sklearn internals and can break on a version change. Verified against
    scikit-learn 1.7.2 with these attributes:

      StandardScaler: mean_, scale_, var_, n_features_in_
      PCA:            components_, mean_, explained_variance_,
                      explained_variance_ratio_, singular_values_,
                      n_components_, n_features_in_
      SVC:            support_vectors_, support_, _n_support (n_support_ is a
                      read-only property over it), _sparse, dual_coef_ and
                      _dual_coef_, intercept_ and _intercept_, _gamma, _probA,
                      _probB, probability, classes_, n_features_in_, shape_fit_

    If sklearn changes any of these, rebuild with scripts/build_artifact.py instead
    of patching this function.
    """
    import numpy as np
    from sklearn.base import BaseEstimator
    from sklearn.decomposition import PCA
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    z = np.load(path, allow_pickle=False)
    scaler = StandardScaler()
    scaler.mean_ = z["scaler_mean"]
    scaler.scale_ = z["scaler_scale"]
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = scaler.mean_.shape[0]
    pca = PCA(n_components=int(z["pca_components"].shape[0]))
    pca.components_ = z["pca_components"]
    pca.mean_ = z["pca_mean"]
    pca.n_features_in_ = pca.mean_.shape[0]
    pca.n_components_ = pca.components_.shape[0]
    pca.explained_variance_ = z["pca_explained_variance"]
    pca.explained_variance_ratio_ = z["pca_explained_variance_ratio"]
    pca.singular_values_ = z["pca_singular_values"]
    svc = SVC(C=float(z["svc_C"][0]), kernel="rbf", gamma=float(z["svc_gamma"][0]),
              probability=bool(z["svc_probability"][0]))
    svc.support_vectors_ = z["svc_support_vectors"]
    svc._sparse = False
    svc.dual_coef_ = z["svc_dual_coef"]
    svc._dual_coef_ = z["svc_dual_coef"]
    svc.intercept_ = z["svc_intercept"]
    svc._intercept_ = z["svc_intercept"]
    svc._n_features_in = svc.support_vectors_.shape[1]
    svc.support_ = z["svc_support"].astype(np.int32)
    svc._probA = z["svc_probA"]
    svc._probB = z["svc_probB"]
    svc._n_support = z["svc_n_support"].astype(np.int32)
    svc.classes_ = z["svc_classes"]
    svc._gamma = float(z["svc_gamma"][0])
    svc.shape_fit_ = svc.support_vectors_.shape
    svc.n_features_in_ = svc.support_vectors_.shape[1]
    return Pipeline([("scale", scaler), ("pca", pca), ("svc", svc)]), str(z["run_id"][0])
