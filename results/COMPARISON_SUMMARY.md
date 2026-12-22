# ArASL comparison run ARASL-M3-6-R1-20261210T2134 - val split (Members 3-6)

Every number below comes from this one run. Nothing here is a test-split number:
the test split is embargoed until 15 Dec 2026 and no test image was opened.

## Run setup

- Run id: **ARASL-M3-6-R1-20261210T2134** (manifest: `results/RUN_MANIFEST.json`)
- Index: `arasl_index_v2.csv`, sha256 `a3e01fe8ce21609d...`, read at run time
- Splits from the index: {'fit': 34483, 'test': 10853, 'val': 8541, 'excluded': 172}
- Comparison models fitted on **5,001 fit rows** (5,001 distinct md5), evaluated on **8,541 val rows**
- Tuning grid on **3,000 fit rows**, StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), groups = md5, seed 42
- Sampling: for each class in sorted order, rows are shuffled with numpy RandomState(seed); rows are taken in that order until the class quota n_total*class_share is met, skipping any row whose md5 was already taken, so the result contains no two rows with the same md5; the final list is sorted by row index
- Selected ids stored at: `results/run_ids/tune_rows.csv`, `results/run_ids/train_rows.csv`
- Full-data mode: set TRAIN_ROWS = None and TUNE_ROWS = None in arasl_core.py to use every fit row

## Duplicate overlap that affects these numbers

- Val rows sharing an md5 with the **5,001 rows these models were trained on**: **474 of 8,541** (5.55%, 143 distinct hashes). This is the overlap that applies to the table below.
- Val rows sharing an md5 with the **whole v2 fit split** (the known limitation of the team's split): 756 rows. This is a different quantity and does not describe the models in this table.
- Val rows sharing an md5 with the tuning rows only: 326 rows.
- Grouped CV keeps one md5 inside a single fold. It does not make val independent of the training rows.

## Val results

> Note on the deployment artifact: the shipped `artifacts/model_arrays.npz` is the same configuration fitted separately on its own 5,001-row grouped sample (seed 42), and measures val accuracy 0.887718. The 0.8883 row below is this comparison run's own fit of that configuration, not the artifact. The two are different fits and are not interchangeable.


| Model | Feature set | Train rows | Val accuracy | Val macro-F1 | Fit s | Predict s |
|---|---|---|---|---|---|---|
| KMeans (baseline, 32 clusters) | pixels | 5,001 | 0.1147 | 0.1059 | 7.8 | 0.1 |
| KNN (baseline, k=5) | pixels | 5,001 | 0.5977 | 0.6052 | 0.0 | 7.2 |
| KMeans (baseline, 32 clusters) | hog | 5,001 | 0.1949 | 0.1988 | 3.3 | 0.0 |
| KNN (baseline, k=5) | hog | 5,001 | 0.7270 | 0.7296 | 0.0 | 3.0 |
| SVM (rbf, tuned) | hog | 5,001 | 0.8796 | 0.8794 | 21.3 | 59.4 |
| KMeans (baseline, 32 clusters) | hog_pca100 | 5,001 | 0.1739 | 0.1693 | 0.2 | 0.0 |
| KNN (baseline, k=5) | hog_pca100 | 5,001 | 0.7232 | 0.7270 | 0.0 | 0.3 |
| SVM (rbf, tuned) | hog_pca100 | 5,001 | 0.8883 | 0.8883 | 1.2 | 4.1 |
| KMeans (baseline, 32 clusters) | hog_pca300 | 5,001 | 0.1893 | 0.1901 | 0.5 | 0.0 |
| KNN (baseline, k=5) | hog_pca300 | 5,001 | 0.7220 | 0.7254 | 0.0 | 0.6 |
| SVM (rbf, tuned) | hog_pca300 | 5,001 | 0.8824 | 0.8822 | 3.5 | 8.7 |

KNN and KMeans are baselines: KNN uses k=5 with euclidean distance and uniform weights, KMeans uses 32 clusters with the cluster-to-label map learned on fit rows only. Neither is a tuned result, and neither should be read as the team's tuned KNN figure.

## KMeans: cluster geometry, not label agreement

| Feature set | Silhouette (fit sample) | Inertia | Mapped clusters |
|---|---|---|---|
| pixels | 0.0511 | 5,994,184 | 32 |
| hog | 0.0234 | 7,175,819 | 32 |
| hog_pca100 | 0.0498 | 4,109,580 | 32 |
| hog_pca300 | 0.0332 | 5,962,672 | 32 |

Silhouette measures how well separated the clusters are in feature space, not whether they agree with the labels. Inertia is a sum of squared distances, so it scales with the magnitude of the feature space and cannot be compared between raw pixels, HOG and the PCA spaces. Compare silhouette across spaces at most cautiously, and never compare inertia.

## Weakest classes - SVM (rbf, tuned) on hog_pca100 (val accuracy 0.8883)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| zay | 0.848 | 0.707 | 0.771 | 205 |
| aleff | 0.962 | 0.739 | 0.836 | 310 |
| ra | 0.898 | 0.809 | 0.851 | 283 |
| gaaf | 0.882 | 0.830 | 0.856 | 289 |
| taa | 0.899 | 0.834 | 0.866 | 332 |

_Run id ARASL-M3-6-R1-20261210T2134. Split: fit -> val. Test untouched._

