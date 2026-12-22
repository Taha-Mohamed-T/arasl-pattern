# ArASL Pattern Recognition - all six members in one package

Working project for the Arabic Sign Language (ArASL) letter-recognition task. Classical ML only:
scikit-learn, OpenCV, scikit-image HOG, Streamlit. No deep learning, no pretrained models, no
external data beyond the permitted dataset copy.

## Status of the Colab cell

`deliverables/colab_fullfit_rbf_cell.py` is untested code. It is syntax-checked only and has never
been executed; full fit does not fit in our compute budget, so its first Colab run is its first test.

## What is here

| Path | What it is |
|---|---|
| `app.py` | Streamlit dashboard, seven tabs: predict, dataset explorer, comparison, clustering (K-Means), confusion matrices, video of letters, word suggestions. |
| `arasl_theme.py` | The one palette. Streamlit theme, page CSS, every figure and the confusion-matrix colormap read from it. |
| `arasl_core.py` | Shared module: config constants, index loading and validation, preprocessing, HOG, feature cache, grouped sampling, pickle-free artifact loader. The notebook and the app import it. |
| `arasl_words.py` | Frame-run merging, sequence parsing and the hand-written word lexicon. |
| `arasl_index_v2.csv` | The team's authoritative index and split file. |
| `artifacts/` | `model_arrays.npz`, the deployment model as plain numpy arrays (scaler mean and scale, PCA components and mean, SVC support vectors, dual coefficients, intercept, class list), plus `meta.json`. `knn_fit_arrays.npz` holds the second model's 5,001 x 100 fit features and labels, the k value and its val accuracy, also plain arrays. Both are loaded with `allow_pickle=False`. No pickle or joblib file ships in this archive. |
| `members/` | Member 1's K-Means results and notebook, Member 2's KNN tuning summary, write-ups (English and Arabic), notebook and duplicate check. See `members/README.md` for which run each number belongs to. |
| `results/` | Every stored number from the bundle run: `PARITY_CHECK.md`, `RUN_MANIFEST.json`, `HEADLINE_TABLE.md`, `headline_table.csv`, `COMPARISON_SUMMARY.md`, `comparison_val.csv`, `svm_tuning.json`, `svm_tuning_best.json`, `diagnostics.json`, `feasibility.json`, `val_overlap.json`, `MODEL_SELECTOR.md` (the two served models, their parity checks and the cost of the second one), and 11 confusion-matrix `.npy` files. |
| `figures/` | Figures F1-F7 and the full-fit comparison, each stamped with the run id, plus `figures/tabs/` with the earlier dashboard captures. |
| `report/` | `REPORT_SKELETON.md` (structure for review) and `MEMBER_RESULTS.md` (Members 1 and 2 numbers, ready for the report, each labelled with its run). |
| `scripts/` | `build_artifact.py` rebuilds the `.npz` from the index and the images, deterministically, with no network. `build_knn_artifact.py` rebuilds `artifacts/knn_fit_arrays.npz` the same way (KNN k=1, the team's tuned setting) and stops unless the SVM still scores 0.887718 and KNN k=5 still scores 0.723217 on the val split. `make_figures.py` regenerates the figures from `results/`. |
| `ArASL_Members3_6.py`, `ArASL_Members3_6.ipynb` | The members 3-6 notebook, as `# %%` cells and as a real `.ipynb`. |
| not shipped | The runners behind the recorded numbers (tuning grid, comparison, full-fit table, manifest, diagnostics, feasibility, summaries) stay in the working project. Everything they produced is under `results/`. |
| not shipped | The dataset images. The dashboard ships without them on purpose: it reads your own unzipped copy, set in the sidebar. |

## Data and index

- Images: the permitted Mendeley copy of the ArASL database
  (https://data.mendeley.com/datasets/y7pckrw6z2/1), unzipped so that the 32 class folders sit
  inside one folder, for example `ArASL_Database_54K_Final`. 54,049 images.
- Index: `arasl_index_v2.csv`, the team's authoritative split file. 54,049 rows, 32 classes,
  splits fit 34,483 / val 8,541 / test 10,853 / excluded 172.
- The index `md5` column is the MD5 of the preprocessed 64x64 uint8 array, not of the JPEG bytes.
  Verified against every fit and val image: 43,024 of 43,024 match. This is why grouping by `md5`
  groups identical model inputs.

## Running it

```bash
python3 -m pip install numpy pandas scikit-learn scikit-image pillow matplotlib streamlit opencv-python-headless
python3 scripts/build_artifact.py        # writes artifacts/model_arrays.npz, no pickle
python3 scripts/build_knn_artifact.py    # writes artifacts/knn_fit_arrays.npz, the second model
streamlit run app.py                     # dashboard, from the extracted archive root
```

Then paste the path of your image folder into **Image root** in the sidebar: the folder that
contains the 32 class folders. The sidebar checks it against the index and says how many class
folders and sampled rows it found. `ARASL_DATA_ROOT` in the environment is used as the default
when it is set.

Without an image root the dashboard still works: the index, the tables, the model, the clustering
tab and the word suggestions all run, and the explorer says what to set. Nothing is copied and no
image is bundled.

The notebook runs top to bottom from the extracted archive root, with `arasl_core.py` beside it.

The model is never trained on a page load. The app reads `artifacts/model_arrays.npz` and
`artifacts/knn_fit_arrays.npz` with `allow_pickle=False`, rebuilds both estimators once, and caches
them for the life of the process; interacting with the page does not refit anything. Regenerating
the artifacts locally with the two build scripts is the preferred route. To train on every fit row
instead of the reduced default, set `TRAIN_ROWS = None` and `TUNE_ROWS = None` in `arasl_core.py`.
See `results/MODEL_SELECTOR.md` for what the two models share, how each number was checked against
the stored tables, and what the second model costs.

## The tabs, and which run each one shows

| Tab | Shows | Run |
|---|---|---|
| Predict a letter | Model selector (rbf SVM at val 0.8877, or KNN k=1 at val 0.8618) and the top three classes or nearest letters for one uploaded image, with the 64x64 grayscale the model sees | Deployment artifact; KNN k=1 measured for that artifact, see `results/MODEL_SELECTOR.md` |
| Dataset explorer | Rows per letter and split from the index, plus real images for the letter and split you pick, read from your image root | `arasl_index_v2.csv` |
| Comparison | Full-fit table, compute-budget table, and Member 2's KNN tuning | Bundle run `ARASL-M3-6-R1-20261210T2134`; Member 2's own run |
| Clustering (K-Means) | Purity, ARI, NMI, silhouette and inertia per feature space, the cluster-to-letter table, and the bundle's KMeans baseline for contrast | Member 1's run; bundle run |
| Confusion matrices | Row-normalised matrices stored by the bundle run | Bundle run |
| Video of letters | Frame extraction, hand crop, per-frame prediction, run merging | Deployment artifact |
| Word suggestions | Ranking the 47-word lexicon against a letter sequence | Hand-written lexicon |

## Recorded run

Run id **ARASL-M3-6-R1-20261210T2134**, manifest in `results/RUN_MANIFEST.json`. Every figure and
table in `results/` comes from it. The test split was never opened: the embargo runs to 15 Dec 2026,
and the one notebook cell that would read it is switched off. The explorer lists the test split's
count from the index and does not browse its images.

## Known limits, stated in the report as well

- Comparison models were fitted on a grouped subset of fit (5,001 rows) except where a row says
  "full". The rbf SVM at full fit cannot run on one core inside a compute slice; the Colab cell
  exists for that.
- The v2 split has a known md5 overlap: 286 hashes span splits over 4,633 rows, and 756 val rows
  share a hash with the full fit split. Rows are not deleted and the split is not rebuilt.
- KMeans on raw pixels at full fit is excluded for memory, and the SGD hinge linear model is
  reported as observed at 30 epochs with a convergence warning.
- The word lexicon is a 47-word demonstration list, not a language model.
- Member 1's and Member 2's runs read an earlier snapshot of the index (fit 34,543 / val 8,552
  against the shipped 34,483 / 8,541), so their figures are labelled with their own run and never
  merged into a bundle table. Details in `members/README.md`.
- No video accuracy is measured anywhere: no clip with known letters was available.
