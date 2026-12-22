# Member numbers for the report, with the run each one comes from

`REPORT_SKELETON.md` says Member 1's and Member 2's figures were "measured on the superseded
split and are cited as history only". That wording is now too strong, and this file replaces it:
their numbers are usable, provided every table says which run it came from. The runs do not all sit
on the same index, and Member 1's own files disagree with each other: their notebook prints 34,483
fit rows, the shipped v2 count, while their cluster-detail table sums to 34,543, the earlier
snapshot. So the metric table and the cluster table are tagged as separate runs below. These runs
exist in this project:

| Tag | Run | Index | Rows | Where the numbers live |
|---|---|---|---|---|
| **R1** | Bundle run `ARASL-M3-6-R1-20261210T2134` | `arasl_index_v2.csv` | fit 34,483 / val 8,541 | `results/` |
| **R2** | Deployment artifact (HOG + PCA(100) + rbf SVM) | `arasl_index_v2.csv` | 5,001 fit rows, val accuracy 0.887718 | `artifacts/meta.json`, `results/PARITY_CHECK.md` |
| **R3** | Member 1 K-Means | `arasl_index_v2.csv`, per the notebook's own printed output | fit 34,483 | `members/member1_kmeans_config_comparison.csv` |
| **R3b** | Member 1's cluster-detail table | earlier snapshot | fit 34,543 (the 32 cluster sizes sum to it) | `members/member1_kmeans_cluster_table.csv` |
| **R4** | Member 2 KNN tuning | their snapshot | fit 34,543 / val 8,552 | `members/member2_knn_tuning_summary.json` |

## Section 2, table T2 (split counts): which index

Quote the shipped v2 counts (fit 34,483 / val 8,541 / test 10,853 / excluded 172), and add one
sentence: Member 2 ran on an earlier snapshot of the same design, 60 fit and 11 val rows larger,
so their totals differ from this table by those amounts; Member 1's notebook prints these same v2
counts, but one of their saved tables was computed on that earlier snapshot.

## Section 4.3, table T5 (model comparison): KNN tuning, R4

Member 2 chose `k`, the distance and the vote weighting by 5-fold StratifiedGroupKFold inside
`fit` (72 settings, k up to 31), then checked once on `val`.

| Setting | CV accuracy (5 grouped folds) | Val accuracy | Val macro-F1 | Val, no byte-identical copy in fit |
|---|---|---|---|---|
| Default (euclidean, k=5, uniform) | 87.42 ± 0.62% | 92.40% | 92.49% | 93.10% |
| Tuned (euclidean, k=1) | 88.86 ± 0.38% | 95.14% | 95.20% | 94.79% |

Caption to use: "R4, Member 2's run, fit 34,543 / val 8,552. Not comparable with the R1 rows in
the same section without saying so: R1 fitted on the shipped v2 index and its KNN rows are k=1 at
full fit (0.9519 on HOG, 0.9528 on HOG+PCA(300))."

Three sentences of analysis belong here:

- The distance matters far less than `k`: euclidean 88.86%, cosine 88.49%, manhattan 88.39%,
  chebyshev 88.28% by CV.
- Accuracy falls as `k` grows (about 76-78% at k=31 with uniform votes), which is what you expect
  when the nearest image is usually a near-duplicate shot of the same sign.
- Val sits about 6 points above CV. Byte-identical copies do not explain it (94.79% without them);
  the likeliest reason, unverified, is that the val model trains on all of `fit` while each CV
  fold sees 25% less.

PCA width for KNN (R4): 25 components 88.60%, 50 89.14%, 100 88.98%, 200 88.91%, 300 88.87% by
CV. The differences are the size of fold-to-fold variation, so 50 would have been enough; the team
setting of 300 was kept.

## Section 4.6, table T7 (K-Means): R3, next to R1

R3, Member 1, k=32, n_init=10, random_state=0, on the fit rows their notebook prints, 34,483:

| Feature space | Purity | ARI | NMI | Silhouette | Inertia | Seconds |
|---|---|---|---|---|---|---|
| pixels | 0.1393 | 0.0457 | 0.1850 | 0.0553 | 2,072,892.8 | 371.2 |
| hog | 0.2338 | 0.1112 | 0.3100 | 0.0281 | 49,529,436.0 | 192.3 |
| hog_pca100 | 0.2164 | 0.0983 | 0.2929 | 0.0498 | 28,017,288.0 | 10.5 |
| hog_pca300 | 0.2246 | 0.1092 | 0.3079 | 0.0358 | 40,688,800.0 | 36.9 |

R1's KMeans baseline, in the same section and clearly separated (5,001 fit rows, n_init=1, val
accuracy after mapping each cluster to its most common fit letter): pixels 0.1147, hog 0.1949,
hog_pca100 0.1739, hog_pca300 0.1893.

The two tables answer different questions and both belong: R3 says how far the clusters agree
with the letters (purity, ARI, NMI) and how they are shaped (silhouette, inertia) on the fit rows
themselves; R1 says what a cluster-to-letter map scores on val. Purity is 0.14-0.23 against
chance 0.031, so the clusters are far from random and far from the supervised models.

Cluster-to-letter detail for the report body (R3b, hog_pca300): the best cluster is 31 with purity
0.546 (sheen 540 of 989 images, second letter la), then cluster 3 at 0.498 (ta 525 of 1,054, then
dha). The worst are cluster 20 at 0.078 (taa 70 of 897, then thaa) and cluster 23 at 0.098 (toot
79 of 809, then ya). Full 32-row table: `members/member1_kmeans_cluster_table.csv`.

Caption to use: "R3b, Member 1's cluster-detail table, computed on 34,543 fit rows, the earlier
snapshot, while the metric table above comes from a 34,483-row execution of the same notebook.
Cluster ids are arbitrary; purity is the dominant letter's share of that cluster and is not
comparable with the size-weighted purity in the table above."

## What still must not appear

- Any test-split number. The embargo runs to 15 Dec 2026.
- A video accuracy. No clip with known letters was available to measure one.
- R4's val figure quoted as a v2-index result, or R3's purity quoted as a validation score.
- R3's metric table and R3b's cluster table presented as one run: they come from executions on
  two different index snapshots, 34,483 and 34,543 fit rows.
