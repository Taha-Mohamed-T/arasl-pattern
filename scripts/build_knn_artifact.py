#!/usr/bin/env python3
"""Rebuild artifacts/knn_fit_arrays.npz - the second model behind the Predict tab.

No network, no pickles. Reads the images with the bundle's own preprocessing
(arasl_core.load_gray / hog_features), takes the same 5,001-row grouped fit sample the
shipped SVM artifact was fitted on (grouped_stratified_sample, seed 42), and transforms it
with the shipped artifact's StandardScaler and PCA(100) arrays, so both models read exactly
the same 100-d space.

Writes plain arrays only: fit_features (5,001 x 100 float32), fit_labels, knn_k,
val_accuracy, macro_f1. The app rebuilds the estimator with fit() on those arrays; nothing in
the file is executed on load.

k=1 is the setting Member 2's tuning search picked, so it is the neighbour model the team
uses. The accuracy stored here is measured for this artifact on the val split at build time;
no stored table carries a k=1 row at this training size, which is why the app says so in the
caption and in results/MODEL_SELECTOR.md.

Checks before it writes anything:
  - the fit sample has the expected row count and no repeated md5
  - the shipped SVM artifact still scores 0.8877180658002576 on the val split with these
    features (proves the feature pipeline matches the bundle)
  - KNN k=5 scores 0.7232174218475589 on the val split, the comparison_val.csv row for
    this feature space and training size (proves the KNN path matches the bundle)
If either number moves, the script stops instead of writing an artifact whose displayed
accuracy would disagree with the stored tables.

    python3 scripts/build_knn_artifact.py
    python3 scripts/build_knn_artifact.py --data-root /path/to/ArASL_Database_54K_Final
"""
import argparse
import hashlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import arasl_core as C  # noqa: E402

RECORDED_SVM_VAL_ACCURACY = 0.8877180658002576   # artifacts/meta.json
RECORDED_KNN_K5_VAL_ACCURACY = 0.7232174218475589  # results/comparison_val.csv, hog_pca100, 5,001 rows
RECORDED_KNN_K1_VAL_ACCURACY = 0.8618428755415056   # measured for this artifact, same rows
N_TRAIN_ROWS = 5000        # grouped_stratified_sample returns 5,001 for this value
SEED = 42
K = 1
OUT = os.path.join(C.ARTIFACT_DIR, "knn_fit_arrays.npz")


def hog_matrix(df, feature_dir=None, tag=""):
    if feature_dir:
        path = os.path.join(feature_dir, f"{tag}_hog.npy")
        if os.path.exists(path):
            X = np.load(path, allow_pickle=False)
            if X.shape == (len(df), 1764):
                print(f"  {tag}: cache hit {X.shape}")
                return X
    X = np.zeros((len(df), 1764), dtype=np.float32)
    bad = 0
    t0 = time.time()
    for i, row in enumerate(df.itertuples(index=False)):
        gray = C.load_gray(row.path)
        X[i] = C.hog_features(gray)
        if hashlib.md5(np.ascontiguousarray(gray).tobytes()).hexdigest() != row.md5:
            bad += 1
        if (i + 1) % 2000 == 0:
            print(f"  {tag}: {i+1}/{len(df)} ({time.time()-t0:.0f}s)", flush=True)
    print(f"  {tag}: extracted {X.shape} in {time.time()-t0:.1f}s | md5 mismatches {bad}")
    if feature_dir:
        os.makedirs(feature_dir, exist_ok=True)
        np.save(os.path.join(feature_dir, f"{tag}_hog.npy"), X)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--index-csv", default=C.INDEX_CSV)
    ap.add_argument("--feature-dir", default=None)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()

    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neighbors import KNeighborsClassifier

    root = C.resolve_root(a.data_root)
    idx = C.load_index(a.index_csv, data_root=root)
    fit = idx[idx["split"] == "fit"].reset_index(drop=True)
    val = idx[idx["split"] == "val"].reset_index(drop=True)
    sub = C.grouped_stratified_sample(fit, N_TRAIN_ROWS, seed=SEED)
    fit_sub = fit.iloc[sub].reset_index(drop=True)
    print(f"fit sample {len(fit_sub)} rows, {fit_sub['md5'].nunique()} distinct md5 | "
          f"val {len(val)} rows (test split never read)")
    if len(fit_sub) != 5001 or fit_sub["md5"].nunique() != len(fit_sub):
        sys.exit("fit sample is not the expected 5,001 md5-disjoint rows - stopping")

    Xf_hog = hog_matrix(fit_sub, a.feature_dir, "knn_fit")
    Xv_hog = hog_matrix(val, a.feature_dir, "knn_val")

    z = np.load(os.path.join(C.ARTIFACT_DIR, "model_arrays.npz"), allow_pickle=False)
    mean, scale = z["scaler_mean"], z["scaler_scale"]
    comp, pmean = z["pca_components"], z["pca_mean"]

    def to_pca100(X):
        return np.ascontiguousarray(((X - mean) / scale - pmean) @ comp.T, dtype=np.float32)

    Xf, Xv = to_pca100(Xf_hog), to_pca100(Xv_hog)
    yf, yv = fit_sub["class"].values, val["class"].values

    svm, run_id = C.load_model_from_arrays(os.path.join(C.ARTIFACT_DIR, "model_arrays.npz"))
    svm_acc = float(accuracy_score(yv, svm.predict(Xv_hog)))
    print(f"parity: SVM artifact val accuracy {svm_acc:.6f} | recorded {RECORDED_SVM_VAL_ACCURACY:.6f}")
    if abs(svm_acc - RECORDED_SVM_VAL_ACCURACY) > 1e-9:
        sys.exit("the shipped SVM does not reproduce its recorded val accuracy with these "
                 "features - check the index, the data root and the library versions. Stopping.")

    accs, f1s = {}, {}
    for k in (K, 5):
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean", algorithm="brute")
        knn.fit(Xf, yf)
        t0 = time.time()
        pred = knn.predict(Xv)
        accs[k] = float(accuracy_score(yv, pred))
        f1s[k] = float(f1_score(yv, pred, average="macro"))
        print(f"KNN k={k}: val accuracy {accs[k]:.6f} macro-F1 {f1s[k]:.6f} "
              f"(predict {time.time()-t0:.2f}s)")
    print(f"parity: KNN k=5 {accs[5]:.6f} | recorded {RECORDED_KNN_K5_VAL_ACCURACY:.6f}")
    if abs(accs[5] - RECORDED_KNN_K5_VAL_ACCURACY) > 1e-9:
        sys.exit("KNN k=5 does not reproduce the comparison_val.csv number for this space, so the "
                 "KNN path here is not the bundle's. Stopping.")
    print(f"k=1 (written to the artifact): {accs[1]:.6f} | last build {RECORDED_KNN_K1_VAL_ACCURACY:.6f}")

    np.savez_compressed(
        a.out,
        fit_features=Xf, fit_labels=np.asarray(yf, dtype="<U32"),
        knn_k=np.array([K], dtype=np.int32),
        val_accuracy=np.array([accs[K]], dtype=np.float64),
        macro_f1=np.array([f1s[K]], dtype=np.float64),
        classes=z["classes"],
        source=np.array(["HOG + PCA(100) (shipped artifact scaler and PCA) of the 5001-row "
                         "grouped_stratified_sample(seed=42) of the v2 fit split"]),
        run_id=np.array([run_id], dtype="<U64"),
    )
    print(f"wrote {a.out} | k={K} val accuracy {accs[K]:.6f} macro-F1 {f1s[K]:.6f}")
    print(f"for reference, KNN k=5 on the same space and rows scores {accs[5]:.6f}; that is the "
          "comparison_val.csv row, a different k from the one shipped.")


if __name__ == "__main__":
    main()
