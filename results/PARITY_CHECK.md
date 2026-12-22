# Parity check: pickle-free artifact against the pickled model

Run id ARASL-M3-6-R1-20261210T2134. Environment: scikit-learn 1.7.2, numpy 2.2.6, Python 3.10.

## What was compared

`artifacts/model_arrays.npz` (plain arrays, loaded with `allow_pickle=False`) was rebuilt into an
estimator by `arasl_core.load_model_from_arrays` and compared against the original pickled pipeline
(`StandardScaler -> PCA(100) -> SVC(rbf, C=10, gamma=scale, probability=True)`) on the full val split,
using the cached HOG matrix for the 8,541 val rows.

## Result

| Check | Result |
|---|---|
| Rows compared | 8,541 (the whole val split) |
| Predicted-label mismatches | 0 |
| Maximum absolute difference in `predict_proba` | 0.0 |
| Class order identical (`classes_`) | yes |
| Val accuracy of the rebuilt estimator | 0.8877180658002576 (matches the recorded value) |

## Regeneration

`scripts/build_artifact.py` refits the same configuration from `arasl_index_v2.csv` and the images
(5,001-row grouped sample of fit, seed 42, no network) and writes the npz from its own fit. It printed
val accuracy 0.887718 against the recorded 0.887718, difference 0.00e+00.

Honest limits:

- That run used the HOG feature cache, so the script's raw image-to-HOG step was exercised through the
  cache on this machine rather than by re-reading all 13,542 images. The cache itself was produced by the
  same extractor (`arasl_core.hog_features`) from the same images.
- The pickled model was deleted after this check, so the comparison above is documented evidence and is
  not re-runnable from the archive. Rebuilding with `scripts/build_artifact.py` and re-scoring val is the
  route that can be repeated.
- The loader restores fitted SVC internals by hand and depends on private scikit-learn attributes. The
  list is in its docstring; a scikit-learn upgrade is the thing most likely to break it.
