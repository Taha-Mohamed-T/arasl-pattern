# KNN tuning: results and analysis

## Method
Features: 64x64 grayscale, HOG (1,764 values), StandardScaler, PCA (300). We tested 72 settings (k = 1 to 31, four distances, two weightings) with 5-fold StratifiedGroupKFold inside `fit`, keeping byte-identical images in the same fold. The `test` set was not used.

## Results
| Setting | CV accuracy | Val accuracy | Val without duplicates |
|---|---|---|---|
| Default (euclidean, k=5, uniform) | 87.42 ± 0.62% | 92.40% | 93.10% |
| Tuned (euclidean, k=1) | 88.86 ± 0.38% | 95.14% (macro-F1 95.20%) | 94.79% |

With k=1 there is a single voter, so `uniform` and `distance` weighting give the same predictions.

## Effect of k
Accuracy falls steadily as k grows. With uniform voting it drops to about 76-78% at k=31. Distance weighting slows the drop (about 83-86% at k=31) because far neighbours count less. A likely reason is that the nearest image is usually a very similar shot of the same sign, while further neighbours more often belong to other classes.

## Effect of the distance
| Distance | Best CV accuracy |
|---|---|
| euclidean | 88.86% |
| cosine | 88.49% |
| manhattan | 88.39% |
| chebyshev | 88.28% |

The distance matters much less than k: the four best results are within 0.6 points.

## PCA components (extra)
At k=1, accuracy is about 88.6% with 25 components, 89.1% with 50 and 88.9% with 100 to 300. The differences are about as large as the fold-to-fold variation, so 50 components would be enough for KNN. The team setting (300) was kept.

## Errors on val
Most classes are above 90% recall; `aleff` is the weakest (about 82%).

| True | Predicted | Images |
|---|---|---|
| ain | ghain | 26 |
| dal | thal | 23 |
| aleff | laam | 20 |
| aleff | seen | 20 |
| ta | dha | 14 |

Part of the ta/dha confusion comes from the data: 10 val images (7 ta, 3 dha) are byte-identical to a `fit` image stored under the other class.

## Validation is higher than CV
Val accuracy is about 6 points above CV. Byte-identical copies do not explain it (94.79% without them). A likely reason, not yet verified, is that the val model trains on all of `fit`, 25% more images than in each CV fold, and 1-NN gains a lot when very similar shots are in the training set.

## Limitations
- The split is made per image, not per signer, so accuracy on a new person is likely to be lower.
- 9.0% of val images have a byte-identical copy in `fit`.
- 43 image hashes appear under two classes, and the rows marked `excluded` do not match them. This was found with `check_split.py`.
