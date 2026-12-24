# ArASL: Arabic Sign Language Letter Recognition

Pattern Recognition course project (Fall 2026). We classify 32 static Arabic sign-language letters from the public ArASL database using classical machine learning only: HOG features with KNN, SVM and K-Means, plus PCA, served through a Streamlit dashboard. No deep learning and no pretrained models, per the course rules.

Team **Silent Letters**, six members. Submitted 22 December 2026.

## Results

Final numbers, re-scored on the leak-free `arasl_index_v3.csv` split (accuracy):

| Feature set | Validation | Test |
|---|---|---|
| HOG | 0.8979 | 0.8852 |
| HOG + PCA(100) | 0.8980 | 0.8905 |
| HOG + PCA(300) | 0.9003 | 0.8916 |

Each row is one baseline configuration, and the estimator for each row is named in the submitted report and in `results/`. HOG keeps the shape of the hand and PCA keeps most of that information: 300 components buy about 0.002 accuracy over 100 and cost several times the fit time.

What the rebuild changed, and why it matters: on the earlier v2 split the same baselines reached up to 0.9528 validation (KNN k=1 on HOG, all 34,483 fit rows). That number is inflated. 756 of the 8,541 val rows shared a hash with the fit split, and KNN k=1 scores 1.000 on rows whose identical image it has already seen; on the rows with no matching hash the same model scores 0.9472. `results/HEADLINE_TABLE.md` keeps the v2 numbers with those labels, and the v3 rows above replace them.

K-Means with k = 32, fitted on the fit split only (Member 1's run, `members/member1_kmeans_config_comparison.csv`):

| Feature space | Purity | ARI | NMI | Silhouette | Fit (s) |
|---|---|---|---|---|---|
| Pixels | 0.1393 | 0.0457 | 0.1850 | 0.0553 | 371.2 |
| HOG | 0.2338 | 0.1112 | 0.3100 | 0.0281 | 192.3 |
| HOG + PCA(100) | 0.2164 | 0.0983 | 0.2929 | 0.0498 | 10.5 |
| HOG + PCA(300) | 0.2246 | 0.1092 | 0.3079 | 0.0358 | 36.9 |

The clusters group look-alike letter families (dal / jeem / thal, seen / sheen / nun), not single letters. That is what the numbers say: purity about seven times the 1/32 chance level, far below the supervised models. HOG keeps the global hand shape and loses the finger detail that separates those families. Silhouette is not a usable guide here; it is highest on raw pixels, the worst feature space.

## Data and the split

The dataset contains many duplicate images, and duplicates across splits inflate every score. This is what we did about it.

- Images: the permitted Mendeley copy of the ArASL database, unzipped so the 32 class folders sit inside one folder (for example `ArASL_Database_54K_Final`). 54,049 images, 32 classes, imbalanced (`ain` is the largest class with 2,114 images). Not uniform in size: 53,401 are 64x64 grayscale, 638 are 256x256, 10 are 768x1024 RGB. Everything is resized to 64x64 grayscale.
- Duplicates: 48,377 of the 54,049 images are unique by hash. 43 hashes carry two different letter labels (86 rows). The index excludes 172 rows in total, and the files on disk are untouched.
- Splits are grouped by image hash, so an identical image can never sit in two splits. On `arasl_index_v3.csv`: fit 34,479 / val 8,539 / test 10,859, and no hash appears in more than one split.
- `arasl_index_v2.csv` is the earlier split, kept here for provenance. It was built without the grouping condition: 286 hashes span splits over 4,633 rows, 1,023 of its 10,853 test images share a hash with a fit image, and 756 val rows share a hash with the full fit split. Anything measured on v2 is inflated, which is why the v3 numbers above replace them.

The `md5` column is the MD5 of the preprocessed 64x64 uint8 array, not of the JPEG bytes, so two rows sharing a hash really are the same model input. Grouping by that column groups identical model inputs.

## What is in this repo

| Path | What it is |
|---|---|
| `arasl_index_v3.csv` | The final index and split: one row per image with class, hash, split and relative path. This is the file the code loads. |
| `arasl_index_v2.csv` | The earlier split, kept so the older runs can be reproduced and labelled. |
| `app.py` | Streamlit dashboard, seven tabs (predict, dataset explorer, comparison, clustering, confusion matrices, video of letters, word suggestions). |
| `app_arabic.py` | The same dashboard with Arabic labels, submitted alongside the English one. |
| `arasl_core.py` | Shared module: config constants, index loading and validation, preprocessing, HOG, feature cache, grouped sampling, pickle-free artifact loader. The notebook and the app both import it, so training and serving cannot drift. |
| `arasl_theme.py` | The one palette. The Streamlit theme, the page CSS, every figure and the confusion-matrix colormap read from it. |
| `arasl_words.py` | Frame-run merging, sequence parsing and the hand-written word lexicon. |
| `artifacts/` | The two served models as plain numpy arrays: `model_arrays.npz` (scaler mean and scale, PCA components and mean, SVC support vectors, dual coefficients, intercept, class list) and `knn_fit_arrays.npz` (the second model's 5,001 x 100 fit features and labels). Loaded with `allow_pickle=False`. No pickle or joblib file ships here. |
| `scripts/` | `build_artifact.py` rebuilds the SVM artifact from the index and the images, deterministically and offline. `build_knn_artifact.py` rebuilds the KNN artifact and refuses to write unless the SVM still scores 0.887718 and KNN k=5 still scores 0.723217 on val. `make_figures.py` regenerates the figures from `results/`. |
| `results/` | Every stored number from the Members 3-6 run: `PARITY_CHECK.md`, `RUN_MANIFEST.json`, `HEADLINE_TABLE.md`, `headline_table.csv`, `COMPARISON_SUMMARY.md`, `comparison_val.csv`, `svm_tuning.json`, `svm_tuning_best.json`, `diagnostics.json`, `feasibility.json`, `val_overlap.json`, `MODEL_SELECTOR.md`, and 11 confusion-matrix `.npy` files. |
| `figures/` | Figures F1 to F7 plus the full-fit comparison, each stamped with its run id, and `figures/tabs/` with dashboard captures. |
| `members/` | Member 1's K-Means results and notebook, Member 2's KNN tuning write-up (English and Arabic), notebooks and duplicate check. `members/README.md` says which run each number belongs to. |
| `report/` | `REPORT_SKELETON.md` and `MEMBER_RESULTS.md`, the structure and the Members 1-2 numbers that fed the written report. The report itself is submitted separately and is not in this repo. |
| `deliverables/colab_fullfit_rbf_cell.py` | A standalone cell for running the rbf SVM at full fit on Colab. Untested: syntax-checked only, never executed, because full fit does not fit in our compute budget. Its first Colab run is its first test. |
| `ArASL_Members3_6.py`, `ArASL_Members3_6.ipynb` | The Members 3-6 notebook, as `# %%` cells and as a real `.ipynb`. |
| `Video_testing/` | Clips used while building the video tab, including a team sentence. No accuracy is measured from them. |
| Development leftovers | `patch_arasl_app.py`, `fix_video_tab.py`, `arasl_video_crop_patch.py`, `app.py.bak` and `__pycache__/` are kept for history and are not part of the pipeline. `app.py.bak` is an identical copy of `app.py`. |
| Not shipped | The dataset images. The dashboard reads your own unzipped copy. The runners behind the recorded numbers (tuning grid, comparison, full-fit table, manifest, diagnostics, feasibility) stay in the working project; everything they produced is under `results/`. |

## Method

Fixed pipeline, identical for training and for the dashboard:

1. Preprocess: PIL grayscale, resize to 64x64, uint8.
2. Features: HOG with 9 orientations, 8x8 pixel cells, 2x2 blocks, L2-Hys normalization, 1,764 dimensions. Raw pixels (4,096 dimensions) are used as a baseline feature space.
3. Standardize, then optionally PCA to 100 or 300 components. Scalers and PCA are fitted on the fit split only, inside each cross-validation fold.
4. Models: KNN, SVM (rbf and a linear SGD-hinge model), K-Means with k = 32.
5. Evaluation: accuracy, macro-F1, confusion matrices, and cross-validation with `StratifiedGroupKFold(5)` grouped by image hash so a hash never spans folds. The test split is scored once, after the configuration was fixed.

## Run the dashboard

```bash
python3 -m pip install numpy pandas scikit-learn scikit-image pillow matplotlib streamlit opencv-python-headless
python3 scripts/build_artifact.py      # writes artifacts/model_arrays.npz, no pickle
python3 scripts/build_knn_artifact.py  # writes artifacts/knn_fit_arrays.npz, the second model
streamlit run app.py                   # from the extracted archive root
```

The recorded numbers come from Python 3.10.12, scikit-learn 1.7.2, numpy 2.2.6, scikit-image 0.25.2.

Then paste the path of your image folder into **Image root** in the sidebar: the folder that holds the 32 class folders. The sidebar checks it against the index and reports how many class folders and sampled rows it found. `ARASL_DATA_ROOT` in the environment is used as the default when set.

Without an image root the dashboard still works: the index, the tables, the served models, the clustering tab and the word suggestions all run, and the explorer says what to set. Nothing is copied and no image is bundled.

The model is never trained on a page load. The app reads the two `.npz` files with `allow_pickle=False`, rebuilds both estimators once, and caches them for the life of the process. To train on every fit row instead of the reduced default, set `TRAIN_ROWS = None` and `TUNE_ROWS = None` in `arasl_core.py`.

## The tabs

| Tab | Shows |
|---|---|
| Predict a letter | Model selector (rbf SVM at val 0.8877, or KNN k=1 at val 0.8618) and the top three classes, or the three nearest letters, for one uploaded image, next to the 64x64 grayscale the model sees |
| Dataset explorer | Rows per letter and split from the index, plus real images for the letter and split you pick, read from your image root |
| Comparison | Full-fit table, compute-budget table, and Member 2's KNN tuning |
| Clustering (K-Means) | Purity, ARI, NMI, silhouette and inertia per feature space, the cluster-to-letter table, and the bundle's K-Means baseline for contrast |
| Confusion matrices | Row-normalised matrices stored by the bundle run |
| Video of letters | Frame extraction, hand crop, per-frame prediction, run merging |
| Word suggestions | Ranking the 47-word lexicon against a letter sequence |

![Predict tab](figures/tabs/tab1_Predict_a_letter.png)

![Dataset explorer](figures/tabs/tab2_Dataset_explorer.png)

## Where every number comes from

- The `results/` folder is one run: id `ARASL-M3-6-R1-20261210T2134`, manifest in `results/RUN_MANIFEST.json`. Every figure and table there comes from it, on the v2 index.
- `results/PARITY_CHECK.md` shows the pickle-free artifact reproducing the original pickled pipeline on all 8,541 val rows: 0 label mismatches, maximum `predict_proba` difference 0.0, same val accuracy 0.887718.
- The two served models are compute-budget models fitted on a grouped 5,001-row sample of the fit split (seed 42, no repeated hash), not on all fit rows. Their numbers (0.8877 for the SVM, 0.8618 for KNN k=1) are not full-fit numbers and not test numbers, and the app says so on the tab.
- Members 1 and 2 ran their own work on an earlier snapshot of the split (fit 34,543 / val 8,552 against v2's 34,483 / 8,541), so their figures are labelled with their own run and never merged into a bundle table. Details in `members/README.md`.

## Known limits

- The split is per image, not per signer or capture session. No hash appears in two splits in v3, but near-duplicate images from the same session remain, and we did not measure their effect.
- The served SVM was fitted on 5,001 rows, not on all fit rows, and the shipped artifact and everything under `results/` predate the rebuild. Both are labelled as v2 wherever they appear.
- The video tab is a demonstration. No clip with known letters was available, so no video accuracy is measured anywhere.
- The word lexicon is a 47-word demonstration list, not a language model.
- K-Means on raw pixels at full fit is excluded: Lloyd on 4,096 dimensions needs a float64 working copy over the memory limit of the machine that ran the bundle.
- The linear SVM row is an SGD hinge model at 30 epochs with a convergence warning, not `LinearSVC`.
- The parity thresholds inside `scripts/build_knn_artifact.py` are pinned to the v2 numbers (SVM 0.887718, KNN k=5 0.723217). `INDEX_CSV` now points at v3, so that check is expected to fail until it is re-pinned to a v3 run.

## Team and course

Course: Pattern Recognition, Fall 2026. Doctor: Dr. Mina Younan. Teaching assistant: Eng. Marko Adwar.

Team Silent Letters: Taha Mohamed Taha Mazher (team leader; preprocessing, the leak-free split, the index and the first baselines), Taha Abdelsamie Taha, Omar Abdelnasser Ali, Abdullah Mohamed Omar, Abdelhamid Atef Abdelhamid, Asem Omar Mohamed.

## Data credit

The ArASL database is third-party and is not redistributed here: <https://data.mendeley.com/datasets/y7pckrw6z2/1>. Cite the dataset authors if you reuse anything in this repo.
