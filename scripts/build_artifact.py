#!/usr/bin/env python3
"""Rebuild the demo artifact from the v2 index and the images, deterministically.

No network, no pickles. Writes artifacts/model_arrays.npz (plain arrays, loaded with
allow_pickle=False) and artifacts/meta.json.
-Run from the extracted archive root, with the images unzipped to the DATA_ROOT path:

    python3 scripts/build_artifact.py
    python3 scripts/build_artifact.py --data-root /path/to/ArASL_Database_54K_Final

It fits exactly the demo configuration recorded in the run manifest: HOG on the fixed
64x64 uint8 preprocessing, StandardScaler, PCA(100), SVC(rbf, C=10, gamma=scale,
probability=True) on the 5,001-row grouped sample of the fit split (seed 42), then
scores the val split and prints the accuracy so the reproduction can be checked against
the recorded 0.887718. The test split is never read.

Feature caching: pass --feature-dir to reuse or fill a cache of HOG matrices. Without
it every image is read and described again, which is slower but leaves nothing behind.
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import arasl_core as C

RECORDED_VAL_ACCURACY = 0.8877180658002576
N_TRAIN_ROWS = 5000          # grouped_stratified_sample returns 5,001 for this value
SEED = 42


def hog_matrix(df, feature_dir=None, tag=""):
    """HOG for every row of df, reusing <feature_dir>/<tag>_hog.npy when present."""
    if feature_dir:
        path = os.path.join(feature_dir, f"{tag}_hog.npy")
        if os.path.exists(path):
            X = np.load(path, allow_pickle=False)
            if X.shape == (len(df), 1764):
                print(f"  {tag}: cache hit {X.shape}")
                return X
    X = np.zeros((len(df), 1764), dtype=np.float32)
    t0 = time.time()
    for i, p in enumerate(df["path"]):
        X[i] = C.hog_features(C.load_gray(p))
        if (i + 1) % 2000 == 0:
            print(f"  {tag}: {i+1}/{len(df)} ({time.time()-t0:.0f}s)", flush=True)
    if feature_dir:
        os.makedirs(feature_dir, exist_ok=True)
        np.save(os.path.join(feature_dir, f"{tag}_hog.npy"), X)
    print(f"  {tag}: extracted {X.shape} in {time.time()-t0:.1f}s")
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--index-csv", default=C.INDEX_CSV)
    ap.add_argument("--feature-dir", default=None)
    ap.add_argument("--out", default=C.ARRAY_ARTIFACT)
    a = ap.parse_args()

    root = C.resolve_root(a.data_root)
    idx = C.load_index(a.index_csv, data_root=root)
    fit = idx[idx["split"] == "fit"].reset_index(drop=True)
    val = idx[idx["split"] == "val"].reset_index(drop=True)
    print(f"fit {len(fit)} rows, val {len(val)} rows (test split never read)")

    sub = C.grouped_stratified_sample(fit, N_TRAIN_ROWS, seed=SEED)
    fit_sub = fit.iloc[sub].reset_index(drop=True)
    print(f"grouped sample: {len(fit_sub)} fit rows, no repeated md5 inside it")

    Xf = hog_matrix(fit_sub, a.feature_dir, "demo_fit")
    Xv = hog_matrix(val, a.feature_dir, "demo_val")

    from sklearn.decomposition import PCA
    from sklearn.metrics import accuracy_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=100, random_state=SEED)),
        ("svc", SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=SEED)),
    ])
    t0 = time.time()
    model.fit(Xf, fit_sub["class"].values)
    fit_seconds = time.time() - t0
    acc = float(accuracy_score(val["class"].values, model.predict(Xv)))
    print(f"val accuracy {acc:.6f} | recorded {RECORDED_VAL_ACCURACY:.6f} "
          f"| difference {abs(acc - RECORDED_VAL_ACCURACY):.2e} | fit {fit_seconds:.1f}s")
    if abs(acc - RECORDED_VAL_ACCURACY) > 1e-6:
        print("WARNING: this run does not reproduce the recorded val accuracy. Check the "
              "index version, the data root and the library versions before shipping.")

    run_id = "ARASL-M3-6-R1-20261210T2134"
    path = C.export_model_arrays(model, a.out, run_id=run_id)
    meta = {
        "model": "SVC(rbf, C=10, gamma=scale) on StandardScaler+PCA(100) of HOG",
        "serialization": "numpy .npz, plain arrays, allow_pickle=False",
        "img_size": list(C.IMG_SIZE),
        "hog_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in C.HOG_PARAMS.items()},
        "classes": sorted(val["class"].unique().tolist()),
        "train_rows": int(len(fit_sub)), "trained_on": "fit", "val_rows": int(len(val)),
        "val_accuracy": acc, "recorded_val_accuracy": RECORDED_VAL_ACCURACY,
        "run_id": run_id, "seed": SEED, "probability": True,
        "preprocess": "PIL grayscale, resize 64x64, uint8",
        "index_csv": os.path.basename(a.index_csv), "data_root": root,
        "sklearn_version": __import__("sklearn").__version__,
        "numpy_version": np.__version__,
    }
    with open(os.path.join(os.path.dirname(a.out), "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"wrote {path} and {os.path.join(os.path.dirname(a.out), 'meta.json')}")


if __name__ == "__main__":
    main()
