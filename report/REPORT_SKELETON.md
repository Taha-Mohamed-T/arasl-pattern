# ArASL Pattern Recognition - Report Skeleton (Members 3-6)

Status: structure for review, before prose. Every number in the final report comes from the
identified evaluation run named in section 10. Placeholders are written as `[T#]` for tables and
`[F#]` for figures so the section order can be agreed before anything is written.

Voice and shape: English, university project report. Method, then a results table, then a short
analysis paragraph, then limitations, matching the style of Member 2's KNN write-up.

---

## Front matter

| Item | Target |
|---|---|
| Title page, group members, course, date | 1 page |
| Table of contents, list of figures, list of tables | 1-2 pages |
| Abstract (problem, method, headline validation number, what is pending) | 150-200 words |

## 1. Introduction and problem statement (Member 6) - 500-650 words

Scope: Arabic Sign Language (ArSL) alphabet recognition as a 32-class still-image
classification problem; why a classical pipeline (features plus classical classifiers) is a
reasonable engineering choice for a course project and a small team; what this report covers
(Members 3-6) and what it does not (Members 1-2's K-Means and KNN tuning are cited, not
reproduced).
No figures. One table is not needed here.

## 2. Dataset and preprocessing (Member 6) - 700-900 words

2.1 Source and licence - the ArASL database, one permitted copy, what it contains, CC BY 4.0.
2.2 Class inventory - 32 classes, per-class counts, the class imbalance (smallest and largest
    class). `[T1]` per-class counts derived from the v2 index at run time.
2.3 Preprocessing - PIL grayscale, resize 64x64, uint8; why grayscale is enough for static
    hand shapes; the HOG parameters and what each one controls.
2.4 Split design and the known overlap - the team's fixed v2 split, counts read from the file,
    the md5 content hash (and that it is the hash of the preprocessed array, verified against
    every fit and val image), the cross-split overlap measured row by row. `[T2]` split counts
    and overlap table. `[F1]` one figure: class distribution across splits, or a small montage
    of sample images per class.

## 3. Feature representations (shared, Member 3 lead) - 500-650 words

3.1 Raw pixels - 4,096 values, why it is the baseline and what it cannot express.
3.2 HOG - 1,764 values, what the descriptor measures, why it suits hand shapes.
3.3 PCA - how many components carry 90/95/99% of the variance, what PCA(100) and PCA(300)
    retain. `[F2]` cumulative explained variance with the 90/95/99% lines marked. `[T3]`
    component counts at each threshold and the retained variance at 100 and 300.

## 4. Member 3: Model tuning and comparison - 1,400-1,800 words (the core section)

4.1 Protocol - grouped 5-fold stratified CV inside fit, grouped by md5, scaling and PCA fitted
    inside each fold, val used for the final decision, test untouched. The compute bound: which
    models trained on which rows, and the full-data switch the team can run on a larger machine.
4.2 SVM tuning - kernel, C and gamma on HOG and on HOG+PCA. `[T4]` tuning table (mean CV
    accuracy and spread per configuration). `[F3]` heat map of C against gamma per feature set.
    Analysis: the C plateau and what it says about the fit.
4.3 Model comparison - KNN, SVM (rbf and linear), KMeans across the four feature sets.
    `[T5]` one table: accuracy, macro-F1, fit time, predict time, training rows per model.
    `[F4]` accuracy and macro-F1 by model and feature set.
4.4 Per-class behaviour - `[T6]` weakest classes by recall; `[F5]` per-class precision and
    recall for the chosen model.
4.5 Confusion matrices - `[F6]` normalised confusion matrix for the chosen model; `[F7]` a
    compact set of matrices for the comparison models (small multiples).
4.6 KMeans and what unsupervised metrics can and cannot say - why silhouette measures cluster
    geometry rather than agreement with labels, why inertia is not comparable across feature
    spaces, and how the cluster-to-label map was learned on fit rows only. `[T7]` KMeans
    silhouette and inertia per feature space.
4.7 Limitations - the reduced training rows, the val-overlap caveat, one signer-vs-image split
    issue, the duplicate content in the data.

## 5. Member 4: Streamlit dashboard - 700-900 words

5.1 Requirements and architecture - five tabs, shared preprocessing module, no retraining on
    page load.
5.2 Single-image prediction - upload, crop, top-3 probabilities, how to read them.
5.3 Dataset explorer - browsing the index and the images by class and split.
5.4 Comparison and confusion-matrix tabs - reading the stored run, not recomputing it.
5.5 Caching and artifact reuse - models and features cached, same preprocessing as training.
`[F8]` annotated screenshot of each tab (four or five panels). `[T8]` tab-by-tab function map.
Limitations: no signer-independent check, upload quality affects results, no confidence
calibration.

## 6. Member 5: Video of letters - 700-900 words

6.1 Pipeline - frame extraction with OpenCV, hand region cropping, per-frame prediction,
    merging consecutive repeated predictions into a letter sequence with a minimum-run rule.
6.2 Why the still-image score does not establish video accuracy - different domain, motion
    blur, crop errors, temporal merging errors, and the fact that a video frame is not a
    dataset image.
6.3 What was measured and what was not - a real video clip was not available for scoring, so
    video accuracy is explicitly pending, with the exact protocol that would measure it.
`[F9]` pipeline diagram or a frame grid with per-frame predictions. `[T9]` worked example on
one clip if one is available, otherwise the table is marked pending.

## 7. Member 6: Word suggestions and the PCA trade-off - 700-900 words

7.1 From letters to words - the lexicon approach, why it needs no external data, matching rule
    (prefix and edit distance), and its limits as a demonstration aid.
7.2 The PCA trade-off - accuracy and prediction speed against components, using the same run.
    `[T10]` PCA(100) versus PCA(300) versus no PCA, with accuracy and time.
7.3 Limitations - the lexicon is small and hand-written, no language model, no diacritics.

## 8. Overall limitations and threats to validity - 350-450 words

Reduced training rows; the fixed split's known overlap; duplicate content in the dataset; one
signer per image not modelled; the test split not evaluated in this report (embargoed until
15 Dec 2026, with the protocol ready).

## 9. Future work - 250-350 words

Test evaluation once the embargo lifts; a signer-grouped split; a larger tuning budget; a
calibrated confidence estimate; a video dataset with per-letter ground truth.

## 10. Reproducibility appendix - 400-600 words

Run identifiers (run name, date, rows per split, library versions), file map, how to point the
notebook at a different data root, how to switch on full-data mode, and how to reproduce every
figure from the stored results.

---

## Figure and table budget

| Kind | Count | Notes |
|---|---|---|
| Tables | 10 | T1-T10 above; each fits on one page |
| Figures | 9 | F1-F9 above; each with a caption stating the split it comes from |
| Total length | 6,000-7,500 words | about 20-24 pages with figures |

## What is deliberately not in the report yet

- Any test-split number. The embargo runs to 15 Dec 2026; the code path exists and is marked.
- Video accuracy as a measured quantity. The pipeline is described and the protocol is given;
  a score is only added if a clip with known letters is supplied.
- Any team number from the earlier write-ups (Member 2's KNN figures, Member 1's PCA(300)
  K-Means figures). They were measured on the superseded split and are cited as history only.

## Decisions for Taha to confirm before prose

1. Chapter order above, or Members 5 and 6 before the dashboard.
2. Target length 6,000-7,500 words for our sections; adjust if the group's total page budget
   is fixed.
3. Whether the report should present PCA(300) as the headline feature space or leave the
   headline choice to the validation table.
4. Whether a pending-results table (clearly marked) is acceptable in place of test numbers.
