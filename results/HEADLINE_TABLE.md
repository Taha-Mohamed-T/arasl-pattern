# ArASL headline table - ARASL-M3-6-R1-20261210T2134

One evaluation run. All rows scored on the same 8,541 val rows from the v2 index.
No test image was opened and no test number appears here.

## Full-fit rows (trained on all 34,483 v2 fit rows)

| Model | Feature set | Train rows | Val accuracy | Macro-F1 | Acc on overlap rows | Acc, no exact fit hash match | Fit s | Predict s |
|---|---|---|---|---|---|---|---|---|
| KNN (k=1, tuned) | pixels | 34,483 | 0.9372 | 0.9376 | 1.0000 (756) | 0.9311 (7785) | 0.1 | 47.8 |
| KMeans (32 clusters, baseline) | hog | 34,483 | 0.1739 | 0.1708 | 0.0847 (756) | 0.1825 (7785) | 10.2 | 0.1 |
| KNN (k=1, tuned) | hog | 34,483 | 0.9519 | 0.9525 | 1.0000 (756) | 0.9472 (7785) | 0.0 | 20.3 |
| SVM (linear, SGD hinge) | hog | 34,483 | 0.8170 | 0.8159 | 0.8320 (756) | 0.8155 (7785) | 75.5 | 0.0 |
| KMeans (32 clusters, baseline) | hog_pca100 | 34,483 | 0.2036 | 0.2019 | 0.1574 (756) | 0.2081 (7785) | 0.6 | 0.0 |
| KNN (k=1, tuned) | hog_pca100 | 34,483 | 0.9506 | 0.9511 | 1.0000 (756) | 0.9458 (7785) | 0.0 | 1.8 |
| KMeans (32 clusters, baseline) | hog_pca300 | 34,483 | 0.2003 | 0.1940 | 0.1481 (756) | 0.2054 (7785) | 1.7 | 0.0 |
| KNN (k=1, tuned) | hog_pca300 | 34,483 | 0.9528 | 0.9534 | 1.0000 (756) | 0.9482 (7785) | 0.0 | 4.0 |

## Compute-budget rows (kept separate, never stand in for a full-fit number)

| Model | Feature set | Train rows | Val accuracy | Macro-F1 | Acc on overlap rows | Acc, no exact fit hash match | Fit s |
|---|---|---|---|---|---|---|---|
| SVM (rbf, tuned) | hog | 8,000 | 0.9182 | 0.9179 | 1.0000 (567) | 0.9123 (7974) | 55.4 |
| SVM (rbf, tuned) | hog | 5,001 | 0.8796 | 0.8794 | - | - | 21.3 |
| SVM (rbf, tuned) | hog_pca100 | 5,001 | 0.8883 | 0.8883 | - | - | 1.2 |
| SVM (rbf, tuned) | hog_pca300 | 5,001 | 0.8824 | 0.8822 | - | - | 3.5 |

## Labels and exclusions that belong with this table

- KNN k=1 is the tuned neighbour model (k chosen by Member 2's tuning) and it holds the highest observed validation score in this table. That is an observation about this table, not evidence that it generalises best. KNN k=5 appears only in the 5,001-row comparison run and is labelled a baseline there.
- Terminology: the non-overlapping subset is labelled "no exact fit hash match" and is not described as duplicate-free. Removing exact md5 matches does not remove near-duplicates from the same signer or capture session, and that is unmeasured here.
- Future work, not yet done and not evidence we have: a nearest-neighbour distance audit on the no-match subset, and a session-group or signer-group split. Neither has been collected or run.
- Deployment model behind the dashboard and the video tab: the saved artifact, HOG + PCA(100) + rbf SVM, fitted separately on its own 5,001-row grouped sample (seed 42). Its measured val accuracy is 0.887718. That is a different fit from the 0.8883 hog_pca100 row in the 5,001-row comparison table above, which is the same configuration fitted once on its own sample: the two must not be merged, and 0.8883 does not describe the shipped artifact. Both are compute-budget numbers, kept separate from the full-fit rows above and never quoted as a full-fit result. The 1.2 s fit and 4.1 s predict figures belong to that comparison fit, not to the artifact. The artifact scores below every full-fit KNN k=1 row (0.9372 to 0.9528) and above the SGD hinge row (0.8170). It was chosen for inference storage and speed, not for the highest score: KNN k=1 has to keep all 34,483 training vectors and its val predict pass took 20.3 s on HOG and 47.8 s on pixels. Limits: it is not a full-fit result, and the team's own full-fit check is HOG-only rbf, a different configuration. Both PCA sizes, 100 and 300, are named wherever the comparison appears.
- SVM (linear, SGD hinge) is a separate estimator from LinearSVC. LinearSVC did not finish inside one compute slice on this box, so there is no LinearSVC row; the two must not be merged.
- SVM (rbf) at full fit is not in this table. The team runs it on their own machine with the standalone cell; its row arrives with its own run id and non-comparable timing.
- KMeans on raw pixels at full fit is excluded: Lloyd on 4,096 dimensions needs a float64 working copy that exceeds this box's 2 GB limit.
- The SGD hinge linear model is reported as observed at 30 epochs, with a convergence warning. That is a statement about this run only: more epochs would need to be measured, and need not improve validation accuracy.

## Overlap that applies to this table

- 756 of 8,541 val rows share an md5 with the full fit split. For full-fit rows that is the applicable overlap.
- For the 5,001-row comparison run the applicable overlap is 474 val rows.
- Grouped CV keeps one md5 inside a fold. It does not make val independent of the training rows, so neither number makes the table leakage-free.
- On the overlapping rows, KNN k=1 scores 1.000 in all four feature spaces. That is a property of nearest-neighbour lookup: the query row has an identical preprocessed image in the training set, so the single neighbour is itself.
- The 8,000-row budget rbf SVM also scores 1.000 on its 567 shared rows, for a different reason: with almost every training point a support vector and an interior solution, the model reproduces training inputs it has already seen.
- Neither mechanism generalises. The same overlapping rows score 0.8320 for the full-fit SGD hinge model and 0.0847 / 0.1481 / 0.1574 for KMeans on hog / pca300 / pca100.
- On the rows with no exact fit hash match the range differs by model family: KNN k=1 0.9312 to 0.9482, SGD hinge 0.8155, KMeans 0.1825 to 0.2081, budget rbf 0.9123. These are observations from this check, not a correction applied to the headline.

## Why the tuning CV score and the val score differ (matched-size check)

With the same pipeline trained on 2,399 rows, the score on its own CV fold was 0.795341 and the score on the full val split was 0.789720, so at equal training size the evaluation set did not produce the higher number. At 5,001 rows the same model reached 0.887718 on val, and on the val rows with no exact fit hash match 0.881121. The gap between the 3,000-row tuning CV (0.778323 mean for that configuration) and the val scores is therefore dominated by training size in this check. Limits: it is a single model family and a single fold, it does not rule out evaluation-set effects in general, and the val split is not independent of the training rows because of the md5 overlap above.

_Run id ARASL-M3-6-R1-20261210T2134. Split: fit -> val. Test untouched._

