# Model selector on the Predict tab

The Predict tab runs either of two models on the same uploaded image. Both read the image through
the bundle's own preprocessing (PIL grayscale, resize 64x64, uint8), the same HOG descriptor
(9 orientations, 8x8 cells, 2x2 blocks, L2-Hys) and the same `StandardScaler` + `PCA(100)` fitted on
the 5,001-row fit sample. They differ after that point.

| Selector entry | Estimator | Fit rows | Val accuracy | Where the number comes from |
|---|---|---|---|---|
| HOG + PCA(100) + rbf SVM | `SVC(rbf, C=10, gamma=scale)`, shipped artifact | 5,001 | 0.8877 | `artifacts/meta.json`, `val_accuracy` |
| KNN (k=1) on HOG + PCA(100) | `KNeighborsClassifier(k=1, euclidean, brute)` on stored 100-d vectors | 5,001 | 0.8618 (macro-F1 0.8638) | measured for this artifact when `scripts/build_knn_artifact.py` built it; stored in `artifacts/knn_fit_arrays.npz` |

Both are compute-budget models fitted on the same grouped 5,001-row sample of the fit split
(`grouped_stratified_sample`, seed 42, no repeated md5). Neither is a full-fit number and neither
is a test number. The val split is the same 8,541 rows for both.

## Why k=1, and how the number is labelled

k=1 is the neighbour setting Member 2's tuning search picked, so it is the neighbour model the team
actually uses; `members/member2_KNN_TUNING_RESULTS.md` records that search. The app therefore serves
k=1, not k=5.

The KNN number in the selector is **not** a row from a stored table: no bundle table has a k=1 row
at 5,001 training rows. It was measured for this artifact on the val split at build time and stored
in the artifact, and the app says so in the caption above the uploader and under the chart. The
comparison table's neighbour row for this feature space is **k=5 at 0.7232**
(`results/comparison_val.csv`), a different k. The two numbers describe different models; they are
not two measurements of the same one, and neither overrides the other.

## Parity checks run when the KNN arrays were built

Rebuild with `python3 scripts/build_knn_artifact.py`. It refuses to write the artifact unless:

- the fit sample is 5,001 rows with 5,001 distinct md5 values;
- every fit and val image's preprocessed md5 matches the v2 index (0 mismatches);
- the shipped SVM artifact scores **0.8877180658002576** on the val split with these features,
  exactly the value in `meta.json`. This proves the feature pipeline here is the pipeline the
  bundle was built with;
- KNN k=5 scores **0.7232174218475589** on the val split, exactly the `comparison_val.csv` row for
  this feature space and training size. k=5 is checked even though k=1 is what gets written,
  because that row is the only recorded neighbour number for this space and it is the parity test
  for the KNN path.

The k=1 accuracy is recomputed on every build rather than copied forward: last build 0.8618 val,
macro-F1 0.8638.

## What the chart shows for each model

- **SVM**: top three classes by fitted probability, axis `probability`, x range 0 to 1.
- **KNN k=1**: the three nearest *letters* (the nearest stored image of each of the three closest
  classes) with their **distances** in the 100-d space, axis `distance in the 100-d space (lower =
  closer)`. At k=1 a vote share is 0 or 1, so a probability chart would show a single bar at 100%
  and imply a confidence the model does not have. A distance chart shows what actually matters
  here: how far the nearest image is and how close the runner-up letter is.

## Cost of the second model

- `artifacts/knn_fit_arrays.npz` is 1.8 MB (5,001 x 100 float32 plus labels); the SVM artifact is
  3.3 MB. Plain arrays, `allow_pickle=False`, no pickle or joblib anywhere.
- Single-image prediction on one CPU core: 0.9 ms for the SVM, 1.4 ms for KNN k=1. KNN compares the
  image with all 5,001 stored vectors on every prediction.
- The two models agree on 88.2% of the 8,541 val rows, so switching the selector does change
  predictions on about one image in nine, not only the labels.

## How the tab behaves

- The selector shows each model's val accuracy in its own label, so the choice is informed before
  any prediction is made.
- The caption above the uploader repeats the selected model, its fit rows, its val accuracy and how
  that accuracy was obtained, plus the run id; the prediction heading names the model too.
- The list, the bar chart, its axis and its numbers all follow the selection.
- The KNN caption says in the app that k=1 has no calibrated confidence, that it is the team's tuned
  setting, that the comparison table's row is k=5, and that it scans every stored vector per image.
- The video tab still runs the shipped SVM and says so.

## Where the images came from

The bundle ships no images. The 5,001 fit and 8,541 val images used to build `knn_fit_arrays.npz`
came from the public Hugging Face mirror `pain/ArASL_Database_Grayscale` (54,049 rows, same file
names as the index), because Mendeley's `public-files/.../file_downloaded` endpoint answered this
build box with a Cloudflare challenge. The mirror was verified, not trusted: 300 random images
matched the v2 index md5 exactly, then every one of the 5,001 fit and 8,541 val images matched with
0 mismatches, and the shipped SVM reproduced its recorded val accuracy from those images.
