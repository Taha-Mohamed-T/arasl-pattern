# Members 1 and 2: files and where their numbers come from

Both members' figures are their own runs. Neither is a recomputation of anything in
`results/`, and neither used the shipped `arasl_index_v2.csv` byte for byte.

| File | What it is | Run it belongs to |
|---|---|---|
| `member1_kmeans_config_comparison.csv` | Purity, ARI, NMI, silhouette, inertia and seconds for K-Means (k=32) on pixels, HOG, HOG+PCA(100), HOG+PCA(300) | Member 1's run: n_init=10, random_state=0, every fit row of their index snapshot |
| `member1_kmeans_cluster_table.csv` | The cluster-to-letter table: for each of the 32 clusters, its size, dominant letter, second letter and purity | Same run, best configuration (hog_pca300). Transcribed from the notebook's last cell output; cluster sizes sum to 34,543 rows |
| `member1_KMEANS_notebook.ipynb` | Member 1's notebook as delivered, with its saved outputs | Member 1 |
| `member2_knn_tuning_summary.json` | Member 2's CV grid, distance comparison, PCA-dimension sweep, val check and top confusions, in a form the dashboard can read | Member 2's run |
| `member2_KNN_TUNING_RESULTS.md` | Member 2's English write-up as delivered | Member 2 |
| `member2_KNN_TUNING_AR.md` | The same write-up in Arabic, as delivered | Member 2 |
| `member2_knn_tuning.ipynb` | Member 2's notebook as delivered, with its saved outputs | Member 2 |
| `check_split.py` | Member 2's duplicate check over the index. Reads the `md5` column only; opens no image | Member 2 |

## Why their numbers are labelled and kept separate

- **Index snapshot.** Member 2's notebook prints `fit: 34,543 / val: 8,552`. Member 1's cluster
  sizes sum to 34,543. The shipped `arasl_index_v2.csv` holds `fit: 34,483 / val: 8,541`. Both
  members therefore read an earlier snapshot of the same split design, 60 fit and 11 val rows
  larger than the file in this archive. Their figures are not interchangeable with the bundle's.
- **What the `md5` column means.** The v2 index hashes the preprocessed 64x64 array, so two rows
  sharing a hash really are the same model input. Member 2's duplicate check hashed the JPEG
  bytes instead, which is why their overlap counts (9.0% of val with an identical copy in fit)
  differ from the 474 and 756 rows quoted in `results/`. Neither check is wrong; they measure
  different things.
- **Different question.** Member 1 reports how well clusters agree with letters on the fit rows
  (purity, ARI, NMI) and how the clusters are shaped (silhouette, inertia). The bundle's KMeans
  baseline in `results/comparison_val.csv` instead maps clusters to letters on fit rows and
  scores the map on val. Same algorithm, different measurement.

## Reproducing them

Member 1: open `member1_KMEANS_notebook.ipynb`, set `ROOT` to the folder holding the class
folders, set `INDEX_CSV` to an index CSV, run all cells. The first cells keep the fit split only.

Member 2: open `member2_knn_tuning.ipynb`, edit `ROOT` in the settings cell, run all cells. It
loads fit and val only and never reads the test split.
