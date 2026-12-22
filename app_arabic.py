"""

Run from the extracted archive root:
    streamlit run app.py

Expected next to this file:
    arasl_index_v2.csv                  the team's authoritative index and split file
    artifacts/model_arrays.npz          scaler + PCA + SVC as plain arrays, no pickle
    artifacts/knn_fit_arrays.npz        KNN fit features + labels as plain arrays, no pickle
    artifacts/meta.json
    results/                            comparison tables and confusion matrices
    members/                            Member 1 and Member 2 results, cited as their own runs
    <image root>/<class>/<image>        the unzipped ArASL copy, set in the sidebar

Nothing is trained on page load: the models, the index and the stored tables are loaded once
and reused. Two models are served, both scored on the same 8,541 val rows: the shipped rbf SVM
and KNN k=1 on the same HOG + PCA(100) space. The Predict tab chooses between them. Preprocessing is the same function the notebook trains with. The test split is
never read here: the explorer lists its count and does not browse it, and no figure or table
in this app comes from it.
"""

import json
import os
import tempfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import arasl_core as C
import arasl_theme as T
from arasl_words import describe_limits, merge_frame_predictions, parse_sequence, suggest_words

# --- Arabic display labels (self-contained, nothing else to install) ---------
ARABIC_LABEL = {
    "ain": "ع", "al": "ا", "aleff": "أ", "bb": "ب", "dal": "د", "dha": "ض",
    "dhad": "ظ", "fa": "ف", "gaaf": "ق", "ghain": "غ", "ha": "ه", "haa": "ح",
    "jeem": "ج", "kaaf": "ك", "khaa": "خ", "la": "لا", "laam": "ل", "meem": "م",
    "nun": "ن", "ra": "ر", "saad": "ص", "seen": "س", "sheen": "ش", "ta": "ط",
    "taa": "ت", "thaa": "ث", "thal": "ذ", "toot": "ة", "waw": "و", "ya": "ي",
    "yaa": "ى", "zay": "ز",
}

def ar(name):
    """Latin class name -> Arabic letter for display."""
    return ARABIC_LABEL.get(str(name).lower(), name)

_LATIN_PAIRS = sorted(((v, k) for k, v in ARABIC_LABEL.items()), key=lambda t: -len(t[0]))

def to_latin(text):
    """Arabic letters typed into the word tab -> the Latin class names it expects."""
    if not text:
        return text
    out = str(text)
    for ara, lat in _LATIN_PAIRS:
        out = out.replace(ara, " " + lat + " ")
    return out
# -----------------------------------------------------------------------------

ARTIFACT = os.path.join("artifacts", "model_arrays.npz")
KNN_ARRAYS = os.path.join("artifacts", "knn_fit_arrays.npz")
META = os.path.join("artifacts", "meta.json")
RES = "results"
MEMBERS = "members"
RUN_ID = "ARASL-M3-6-R1-20261210T2134"

T.setup_matplotlib()

st.set_page_config(page_title="ArASL letters", layout="wide")
T.inject_css()


# --------------------------------------------------------------- loading
@st.cache_resource(show_spinner=False)
def load_models():
    # Plain arrays from .npz files with allow_pickle=False, rebuilt into estimators by
    # restoring fitted attributes or by fit() on stored features. No pickle or joblib is
    # read anywhere in this app.
    svm, run_id = C.load_model_from_arrays(ARTIFACT)
    meta = json.load(open(META))
    meta["run_id"] = meta.get("run_id", run_id)
    models = {
        "svm": {
            "label": "HOG + PCA(100) + rbf SVM",
            "estimator": svm,
            "accuracy": float(meta["val_accuracy"]),
            "train_rows": int(meta["train_rows"]),
            "run_id": meta["run_id"],
            "heading": "Top three predictions",
            "fmt": lambda v: f"{v*100:.1f}%",
            "score_axis": "probability",
            "score_note": "Probability from the SVM's fitted calibration on the 5,001-row fit "
                          "sample. It is a model score, not a guarantee: a high value on one image "
                          "is not a measure of accuracy on new images from a different camera or "
                          "signer.",
        }
    }
    if os.path.exists(KNN_ARRAYS):
        # KNN fit features are plain arrays (5,001 x 100 float32) plus labels. The scaler and
        # PCA come from the shipped artifact, so both models read exactly the same 100-d space.
        from sklearn.neighbors import KNeighborsClassifier

        z = np.load(KNN_ARRAYS, allow_pickle=False)
        k = int(z["knn_k"][0])
        Xf, yf = z["fit_features"], z["fit_labels"]
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean", algorithm="brute")
        knn.fit(Xf, yf)
        scaler, pca = svm.named_steps["scale"], svm.named_steps["pca"]
        acc = float(z["val_accuracy"][0])

        def knn_predict(gray64, knn=knn, k=k, yf=yf, scaler=scaler, pca=pca):
            """HOG -> the artifact's scaler + PCA -> nearest stored vectors.

            At k=1 the answer is the label of the single closest stored feature vector, so the
            returned numbers are distances (lower is closer), not probabilities. For k>1 the
            numbers are the neighbours' vote shares.
            """
            feats = C.hog_features(gray64).reshape(1, -1)
            Xq = pca.transform(scaler.transform(feats))
            if k == 1:
                dist, idx = knn.kneighbors(Xq, n_neighbors=min(200, len(yf)))
                out, seen = [], set()
                for d, i in zip(dist[0], idx[0]):
                    lab = str(yf[i])
                    if lab in seen:
                        continue
                    seen.add(lab)
                    out.append((lab, float(d)))
                    if len(out) == 3:
                        break
                return out
            proba = knn.predict_proba(Xq)[0]
            order = np.argsort(proba)[::-1]
            return [(str(knn.classes_[i]), float(proba[i])) for i in order if proba[i] > 0][:3]

        if k == 1:
            knn_extra = dict(
                heading="Three nearest stored letters (one per letter)",
                fmt=lambda v: f"distance {v:.2f}",
                score_axis="distance in the 100-d space (lower = closer)",
                score_note=(
                    f"KNN k=1 predicts the letter of the single closest stored feature vector. "
                    f"The bars are distances in the 100-d space, not probabilities: there is no "
                    f"second opinion and no calibrated confidence, so how close the runner-up "
                    f"letter is, is the only warning this chart can give. k=1 is the setting the "
                    f"team's tuning search picked (Member 2); the comparison table's KNN row for "
                    f"this feature space is k=5 at 0.7232, a different k, so the two numbers "
                    f"describe different models rather than contradicting each other. The val "
                    f"accuracy above ({acc:.4f}) was measured for this artifact on the same "
                    f"5,001 fit rows and 8,541 val rows. The model keeps all "
                    f"{int(len(yf)):,} feature vectors and compares every image with all of "
                    f"them, about 1.4 ms per image here against 0.9 ms for the SVM."))
        else:
            knn_extra = dict(
                heading="Top three predictions",
                fmt=lambda v: f"{v*100:.1f}%",
                score_axis=f"share of the {k} nearest neighbours",
                score_note=(f"KNN's score is the share of its {k} nearest neighbours that carry "
                            f"each label - a vote share, not a calibrated probability. Measured "
                            f"for this artifact on the 5,001 fit rows and 8,541 val rows."))
        models["knn"] = {
            "label": f"KNN (k={k}) on HOG + PCA(100)",
            "estimator": knn,
            "predict": knn_predict,
            "accuracy": acc,
            "train_rows": int(Xf.shape[0]),
            "run_id": meta["run_id"],
            "accuracy_note": "measured for this artifact on the 5,001-row fit sample",
            **knn_extra,
        }
    return models, meta


@st.cache_data(show_spinner=False)
def load_index():
    return C.load_index(check_paths=False)


@st.cache_data(show_spinner=False)
def load_tables():
    out = {}
    for name in ("comparison_val", "headline_table"):
        path = os.path.join(RES, f"{name}.csv")
        if os.path.exists(path):
            out[name] = pd.read_csv(path)
    return out


@st.cache_data(show_spinner=False)
def member_csv(name):
    path = os.path.join(MEMBERS, name)
    return pd.read_csv(path) if os.path.exists(path) else None


@st.cache_data(show_spinner=False)
def member_json(name):
    path = os.path.join(MEMBERS, name)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


@st.cache_data(show_spinner=False)
def probe_root(root):
    """Check a user-supplied image root against the index, without walking 54k files."""
    if not root:
        return {"state": "empty", "root": root}
    if not os.path.isdir(root):
        return {"state": "missing", "root": root}
    idx = load_index()
    classes = sorted(idx["class"].unique())
    present = [c for c in classes if os.path.isdir(os.path.join(root, c))]
    sample = idx.sample(min(150, len(idx)), random_state=0)
    found = sum(os.path.exists(os.path.join(root, *str(r).split("/"))) for r in sample["rel_path"])
    return {
        "state": "ok" if len(present) == len(classes) and found == len(sample) else "partial",
        "root": root,
        "classes_found": len(present),
        "classes_expected": len(classes),
        "sampled": int(len(sample)),
        "found": int(found),
    }


def row_path(root, rel_path):
    return os.path.join(root, *str(rel_path).split("/"))


def predict_top3(model, meta, gray64):
    """Same preprocessing as training: 64x64 uint8 grayscale -> HOG -> scaler/PCA -> model.

    Used by the video tab, which always runs the shipped SVM. Classes with a score of exactly
    zero are dropped, so a neighbour model with fewer than three distinct voters would show only
    the labels that actually received a vote.
    """
    feats = C.hog_features(gray64).reshape(1, -1)
    proba = model.predict_proba(feats)[0]
    classes = np.array(meta["classes"])
    order = np.argsort(proba)[::-1]
    top = [(classes[i], float(proba[i])) for i in order if proba[i] > 0][:3]
    if not top:
        top = [(classes[order[0]], float(proba[order[0]]))]
    return top


def predict_with(model_entry, meta, gray64):
    """One image through the selected model. The model decides what the numbers mean."""
    if "predict" in model_entry:
        return model_entry["predict"](gray64)
    return predict_top3(model_entry["estimator"], meta, gray64)


def to_gray64(pil_image):
    return np.asarray(pil_image.convert("L").resize(C.IMG_SIZE), dtype=np.uint8)


# --------------------------------------------------------------- sidebar
idx_all = load_index()
with st.sidebar:
    st.markdown("### Image root")
    st.caption("The dashboard ships without images. Point it at your unzipped ArASL copy: "
               "the folder that holds the 32 class folders (for example "
               "`ArASL_Database_54K_Final`).")
    default_root = os.environ.get("ARASL_DATA_ROOT", "") or (C.DATA_ROOT if os.path.isdir(C.DATA_ROOT) else "")
    image_root = st.text_input("Path to the image folder", value=default_root,
                               placeholder="D:\\...\\ArASL_Database_54K_Final",
                               help="Every image is read from <root>/<class>/<file> as listed in "
                                    "arasl_index_v2.csv. Nothing is copied or bundled.")
    root_state = probe_root(image_root.strip())
    if root_state["state"] == "ok":
        st.success(f"Root OK: {root_state['classes_found']} of {root_state['classes_expected']} class "
                   f"folders, all {root_state['sampled']} sampled index rows found.")
    elif root_state["state"] == "partial":
        st.warning(f"Partly matching: {root_state['classes_found']} of "
                   f"{root_state['classes_expected']} class folders, {root_state['found']} of "
                   f"{root_state['sampled']} sampled rows found. Check that the path points at the "
                   "folder containing the class folders.")
    elif root_state["state"] == "missing":
        st.error("That path does not exist. Paste the folder that contains the class folders.")
    else:
        st.info("Not set yet. The index, the tables and the model work without images; only the "
                "explorer needs them.")

    with st.expander("Runs behind the numbers"):
        st.markdown(
            f"- **Bundle run** `{RUN_ID}`: v2 index (fit 34,483 / val 8,541), comparison models on "
            "5,001 fit rows, headline rows at full fit. Deployment artifact val accuracy 0.887718.\n"
            "- **Model selector (Predict tab)**: the shipped rbf SVM at val accuracy 0.887718, or "
            "KNN k=1 on the same HOG + PCA(100) space at val accuracy 0.861843, measured for that "
            "artifact on the same 5,001 fit rows and 8,541 val rows. k=1 is the setting Member 2's "
            "tuning search picked; the `comparison_val.csv` KNN row for this space is k=5 at "
            "0.723217, a different k.\n"
            "- **Member 1 K-Means**: their own run, k=32, n_init=10, full fit split of an earlier "
            "index snapshot (34,543 rows).\n"
            "- **Member 2 KNN tuning**: their own run on the same earlier snapshot "
            "(fit 34,543 / val 8,552), 5-fold grouped CV inside fit.\n"
            "- No test-split number appears anywhere in this app."
        )

st.title("ArASL - Arabic sign-language letters")
st.caption("Classical pipeline: HOG features, PCA, SVM, K-Means. 32 static letter classes. "
           "Every number on these tabs comes from a stored run and is labelled with it.")

if not os.path.exists(ARTIFACT):
    st.error("Model artifact missing. Run `python3 scripts/build_artifact.py` to write "
             "artifacts/model_arrays.npz (plain arrays, no pickle), then reload this page.")
    st.stop()

models, meta = load_models()
model = models["svm"]["estimator"]      # the video tab always runs the shipped artifact
tabs = st.tabs(["Predict a letter", "Dataset explorer", "Comparison", "Clustering (K-Means)",
                "Confusion matrices", "Video of letters", "Word suggestions"])

# ---------------------------------------------------------------- 1. predict
with tabs[0]:
    st.subheader("Single image")
    keys = list(models)
    choice = st.radio(
        "Model", keys, horizontal=True,
        format_func=lambda k: f"{models[k]['label']} - val accuracy {models[k]['accuracy']:.4f}",
        help="Both models read the same 64x64 grayscale image through the same HOG features and "
             "the same scaler and PCA. The SVM is the shipped artifact; the KNN compares the "
             "image with stored feature vectors instead of using a decision boundary.")
    sel = models[choice]
    st.caption(f"Selected: **{sel['label']}** | trained on {sel['train_rows']:,} fit rows | "
               f"val accuracy {sel['accuracy']:.4f} on the 8,541 val rows"
               f"{(' (' + sel['accuracy_note'] + ')') if sel.get('accuracy_note') else ''} | "
               f"run `{sel['run_id']}`")
    up = st.file_uploader("Upload a sign image", type=["png", "jpg", "jpeg", "bmp"])
    if up:
        img = Image.open(up)
        gray = to_gray64(img)
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(gray, caption="what the model sees (64x64 grayscale)", width=200)
        with col2:
            top3 = predict_with(sel, meta, gray)
            st.write(f"**{sel['heading']} - {sel['label']}**")
            for cls, val in top3:
                st.write(f"- {ar(cls)}  `{cls}` - {sel['fmt'](val)}")
            fig, ax = plt.subplots(figsize=(4.4, 1.9))
            ax.barh([c for c, _ in top3][::-1], [v for _, v in top3][::-1],
                    color=list(T.SERIES[:len(top3)])[::-1], height=0.6)
            if choice == "svm":
                ax.set_xlim(0, 1)
            ax.set_xlabel(sel["score_axis"])
            ax.grid(axis="y", visible=False)
            st.pyplot(fig)
            st.caption(sel["score_note"])
            st.caption(f"Predicted by **{sel['label']}** (val accuracy {sel['accuracy']:.4f}"
                       f"{', ' + sel['accuracy_note'] if sel.get('accuracy_note') else ''}). "
                       "Switching the selector re-runs the prediction, the bars and every "
                       "number above with the other model; nothing is cached across models.")

# ------------------------------------------------------- 2. dataset explorer
with tabs[1]:
    st.subheader("Browse the index")
    counts = idx_all["split"].value_counts()
    m = st.columns(4)
    for col, split in zip(m, ["fit", "val", "test", "excluded"]):
        col.metric(split, f"{int(counts.get(split, 0)):,}")
    st.caption(f"Counts read from `arasl_index_v2.csv` at run time: {len(idx_all):,} rows, "
               f"{idx_all['class'].nunique()} classes. The test split is shown as a count only and "
               "is not browsable here; it stays closed until the 15 Dec 2026 embargo lifts.")

    if root_state["state"] != "ok":
        st.warning("Set the image root in the sidebar to see the letters. The index and its counts "
                   "work without it, but there are no images to show until the path points at your "
                   "unzipped ArASL folder.")
        per_class = pd.crosstab(idx_all["class"], idx_all["split"])
        st.write("**Rows per letter and split (from the index)**")
        st.dataframe(per_class, width="stretch", height=300)
    else:
        root = root_state["root"]
        fit_classes = sorted(idx_all.loc[idx_all["split"] == "fit", "class"].unique())
        browsable = [s for s in ["fit", "val", "excluded"] if s in set(idx_all["split"])]
        c1, c2, c3 = st.columns([1.2, 1, 1])
        cls = c1.selectbox("Letter (class label)", fit_classes)
        split = c2.selectbox("Split", browsable, index=0)
        order = c3.selectbox("Order", ["First rows", "Random sample"])
        part = idx_all[(idx_all["class"] == cls) & (idx_all["split"] == split)].reset_index(drop=True)
        if part.empty:
            st.info(f"No {split} rows for `{cls}` in the index.")
        else:
            per_class = pd.crosstab(idx_all["class"], idx_all["split"]).loc[cls]
            st.write(f"**{cls}** - {len(part):,} images in `{split}`")
            st.caption("  |  ".join(f"{s}: {int(per_class.get(s, 0)):,}" for s in
                                    ["fit", "val", "test", "excluded"]) + "  (from the index)")
            n = st.slider("Images to show", 1, 24, 8)
            take = min(n, len(part))
            rows = part.head(take) if order == "First rows" else part.sample(take, random_state=0)
            cols = st.columns(4)
            for i, (_, r) in enumerate(rows.iterrows()):
                path = row_path(root, r["rel_path"])
                with cols[i % 4]:
                    if os.path.exists(path):
                        st.image(Image.open(path), caption=r["file_name"], width=150)
                    else:
                        st.caption(f"{r['file_name']} - file not found")
            st.caption(f"Showing {take} of {len(part):,} index rows for `{cls}` / `{split}`, read from "
                       "the image root set in the sidebar. The index is the same file the notebook "
                       "trains from; nothing here is hardcoded.")

# --------------------------------------------------------------- 3. compare
with tabs[2]:
    st.subheader("Model comparison (val split)")
    tables = load_tables()
    if "headline_table" in tables:
        st.write("**Full-fit run** (34,483 fit rows where the box allows it)")
        hl = tables["headline_table"]
        cols = [c for c in ["model_label", "feature_set", "train_rows", "accuracy_all_val",
                            "macro_f1_all_val", "accuracy_clean_rows", "fit_seconds"] if c in hl.columns]
        st.dataframe(hl[cols], width="stretch")
        st.caption("Rows marked as budget runs are not full-fit numbers. "
                   f"Run `{RUN_ID}`, v2 index, scored on the 8,541 val rows. Test split never used.")
    if "comparison_val" in tables:
        st.write("**Compute-budget run** (5,001 fit rows, one like-for-like comparison)")
        st.dataframe(tables["comparison_val"][["model_label", "feature_set", "train_rows",
                                              "accuracy", "macro_f1", "fit_seconds"]],
                     width="stretch")

    knn = member_json("member2_knn_tuning_summary.json")
    st.divider()
    st.subheader("KNN tuning (Member 2)")
    if knn is None:
        st.info("Member 2's tuning summary is missing from `members/`.")
    else:
        st.write(f"Member 2 tuned k, distance and vote weighting with 5-fold StratifiedGroupKFold "
                 f"inside `fit` ({knn['grid']['settings']} settings, k up to "
                 f"{knn['grid']['k_max']}). Their run read an earlier index snapshot "
                 f"(fit {knn['index_snapshot']['fit']:,} / val {knn['index_snapshot']['val']:,} rows) "
                 f"than the shipped v2 index (34,483 / 8,541), so these are their numbers, not a "
                 f"recomputation of the tables above.")
        t = pd.DataFrame(knn["cv_and_val"])
        st.dataframe(t, width="stretch", hide_index=True)
        st.caption("CV accuracy is the mean of 5 grouped folds on fit; val is the single check after "
                   "the choice was made. With k=1 there is one voter, so `uniform` and `distance` "
                   "weighting give identical predictions. Val sits about 6 points above CV: byte-identical "
                   "copies in fit do not explain it (94.79% without them), and the likeliest reason, "
                   "unverified, is that the val model trains on all of fit while each CV fold sees 25% "
                   "less.")

        c1, c2 = st.columns(2)
        with c1:
            st.write("**Best CV result per distance**")
            st.dataframe(pd.DataFrame(knn["distance"]), width="stretch", hide_index=True)
            st.caption("The distance matters much less than k: the four best results are within 0.6 "
                       "points of each other.")
        with c2:
            st.write("**How many PCA components KNN needs** (k=1)")
            st.dataframe(pd.DataFrame(knn["pca_dims"]), width="stretch", hide_index=True)
            st.caption("Differences are about the size of fold-to-fold variation, so 50 components "
                       "would be enough for KNN. The team setting of 300 was kept.")
        st.write("**Most frequent val confusions**")
        st.dataframe(pd.DataFrame(knn["top_confusions"]), width="stretch", hide_index=True)
        st.caption(f"{knn['overlap_note']} Their duplicate check hashed the JPEG files, while the v2 "
                   "index hashes the preprocessed 64x64 array, so their overlap counts are not the "
                   "same quantity as the 474 / 756 rows quoted in the tables above. The split is per "
                   "image, not per signer, so accuracy on a new person is likely to be lower. The "
                   "full-fit KNN k=1 rows in the table above are the bundle's own run on the v2 index "
                   "and must not be merged with these.")

# ------------------------------------------------------------ 4. clustering
with tabs[3]:
    st.subheader("K-Means clustering (Member 1)")
    km = member_csv("member1_kmeans_config_comparison.csv")
    ct = member_csv("member1_kmeans_cluster_table.csv")
    if km is None:
        st.info("Member 1's K-Means results are missing from `members/`.")
    else:
        st.write("K-Means with k=32 (one cluster per letter), n_init=10, random_state=0, fitted on "
                 "the fit rows their notebook prints, 34,483, which is the shipped v2 count. "
                 "Purity, ARI and NMI compare the clusters with the true letters; silhouette "
                 "describes cluster geometry only.")
        show = km.copy()
        show.columns = ["Feature space", "Purity", "ARI", "NMI", "Silhouette", "Inertia", "Seconds"]
        st.dataframe(show, width="stretch", hide_index=True)
        st.caption("Member 1's own run. The metric table above comes from their notebook's 34,483-row "
                   "execution, the shipped v2 fit split. The cluster-detail table below comes from a "
                   "different execution of the same notebook on the earlier snapshot: its 32 cluster "
                   "sizes sum to 34,543. Their own two files therefore disagree by 60 rows, and the "
                   "two tables are never presented as one run. Sources: "
                   "`members/member1_kmeans_config_comparison.csv` and "
                   "`members/member1_kmeans_cluster_table.csv`.")

        metrics = ["Purity", "ARI", "NMI"]
        x = np.arange(len(show))
        width = 0.26
        fig, ax = plt.subplots(figsize=(8.6, 3.9))
        for i, (mcol, colour) in enumerate(zip(metrics, T.SERIES[:3])):
            bars = ax.bar(x + (i - 1) * width, show[mcol], width, label=mcol.upper(), color=colour)
            ax.bar_label(bars, fmt="%.3f", fontsize=7.5, padding=2, color=T.PALETTE["muted"])
        ax.set_xticks(x, show["Feature space"])
        ax.set_ylabel("score")
        ax.set_ylim(0, float(show[metrics].max().max()) * 1.25)
        ax.axhline(1 / 32, ls="--", lw=1, color=T.PALETTE["neutral"], label="chance (1/32)")
        ax.set_title("K-Means (k=32): purity, ARI and NMI per feature space")
        ax.legend(ncol=4, loc="upper left")
        ax.grid(axis="x", visible=False)
        st.pyplot(fig)
        st.caption("Clusters agree with the letters far above chance but far below the supervised "
                   "models: unsupervised grouping puts several letters in one cluster, which is what "
                   "the cluster table below shows.")

        fig2, ax2 = plt.subplots(figsize=(6.8, 2.9))
        bars = ax2.bar(show["Feature space"], show["Silhouette"], width=0.5,
                       color=T.PALETTE["primary_soft"])
        ax2.bar_label(bars, fmt="%.4f", fontsize=8.5, padding=3, color=T.PALETTE["muted"])
        ax2.set_ylabel("silhouette")
        ax2.set_ylim(0, float(show["Silhouette"].max()) * 1.35)
        ax2.set_title("Silhouette by feature space (higher is not better here)")
        ax2.grid(axis="x", visible=False)
        st.pyplot(fig2)
        st.caption("Silhouette rewards compact, well-separated clusters, not agreement with the "
                   "letters: raw pixels score highest while clustering the letters worst. Inertia is "
                   "a sum of squared distances, so it scales with the feature space and cannot be "
                   "compared between pixels, HOG and the PCA spaces.")

        if ct is not None:
            st.write("**What each cluster captured** (best configuration, hog_pca300)")
            cshow = ct.sort_values("purity", ascending=False).reset_index(drop=True)
            cshow.columns = ["Cluster", "Images", "Dominant letter", "Count", "Purity",
                             "Second letter", "Second count"]
            st.dataframe(cshow, width="stretch", height=780, hide_index=True)
            st.caption("Read a cluster row as: this cluster is mostly one letter, with a second letter "
                       "taking most of the rest. Purity here is the dominant letter's share of the "
                       "cluster, not a validation score, and it is not comparable with the purity "
                       "column in the table above, which is the size-weighted average over all 32 "
                       "clusters. Cluster ids are arbitrary: cluster 31 is not letter 31.")

        if "comparison_val" in tables:
            kbase = tables["comparison_val"]
            kbase = kbase[kbase["model"] == "kmeans"]
            if not kbase.empty:
                st.write("**Same idea, a different run**: the bundle's K-Means baseline")
                st.dataframe(
                    kbase[["feature_set", "train_rows", "accuracy", "silhouette_on_fit_sample",
                           "inertia", "n_clusters"]].rename(columns={
                        "feature_set": "Feature space", "train_rows": "Fit rows",
                        "accuracy": "Val accuracy (clusters mapped to letters)",
                        "silhouette_on_fit_sample": "Silhouette (2,000-row sample)",
                        "inertia": "Inertia", "n_clusters": "Clusters"}),
                    width="stretch", hide_index=True)
                st.caption("These are not Member 1's numbers and must not be merged with them: this "
                           "run fitted on 5,001 fit rows with n_init=1 and scores clusters on val "
                           "after mapping each cluster to the letter it holds most often on fit "
                           "rows. Member 1 used all fit rows, n_init=10, and reports purity, ARI and "
                           "NMI on the fit rows themselves. Same algorithm, different question.")

# ------------------------------------------------------- 5. confusion matrix
with tabs[4]:
    st.subheader("Confusion matrices (val)")
    files = sorted(f for f in os.listdir(RES) if f.startswith("cm_") and f.endswith(".npy"))
    if not files:
        st.info("No stored matrices in results/.")
    else:
        default_matrix = "cm_svm_rbf_hog_pca100_val.npy"   # chosen model first
        default_i = files.index(default_matrix) if default_matrix in files else 0
        pick = st.selectbox("Matrix", files, index=default_i)
        cm = np.load(os.path.join(RES, pick)).astype(float)
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm, cmap=T.CMAP, vmin=0, vmax=1)
        ax.set_xticks(range(len(meta["classes"])), meta["classes"], rotation=90, fontsize=6)
        ax.set_yticks(range(len(meta["classes"])), meta["classes"], fontsize=6)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.8)
        st.pyplot(fig)
        st.caption(f"Row-normalised, from run `{RUN_ID}` on the 8,541 val rows. Read from the stored "
                   "matrix; nothing is recomputed here.")

# ---------------------------------------------------------- 6. video letters
with tabs[5]:
    st.subheader("Video of letters")
    st.write("Frames are extracted with OpenCV, the hand region is cropped, every frame is "
             "classified, and runs of the same letter are merged into a sequence.")
    st.caption("This tab always runs the shipped artifact (HOG + PCA(100) + rbf SVM, val accuracy "
               "0.8877); the model selector on the Predict tab does not apply here.")
    vid = st.file_uploader("Upload a short clip of a hand signing letters", type=["mp4", "mov", "avi"])
    c1, c2, c3 = st.columns(3)
    stride = c1.slider("Frame stride", 1, 15, 5)
    min_run = c2.slider("Minimum frames per letter", 1, 12, 3)
    conf_floor = c3.slider("Confidence floor", 0.0, 0.9, 0.2, 0.05)
    # the model was trained on full 64x64 frames, so cropping is off by default
    hand_crop = st.checkbox(
        "Crop the hand region (use for camera clips; leave off for dataset frames)",
        value=False,
    )
    if vid:
        suffix = os.path.splitext(getattr(vid, "name", "") or "clip.mp4")[1] or ".mp4"
        fd, tmp = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, "wb") as fh:
            fh.write(vid.read())
        cap = cv2.VideoCapture(tmp)
        frames, i = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                frames.append(frame)
            i += 1
        cap.release()
        os.unlink(tmp)
        st.write(f"read {i} frames, sampled {len(frames)}")
        results, preview = [], []
        for frame in frames[:200]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if hand_crop:
                mask = (gray < 100)
                frac = float(mask.mean())
                # only crop when the dark region is a plausible hand, not the background
                if 0.02 < frac < 0.85:
                    ys, xs = np.where(mask)
                    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
                    pad = 10
                    crop = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
                    if crop.size == 0:
                        crop = gray
                else:
                    crop = gray
            else:
                crop = gray
            small = np.asarray(Image.fromarray(crop).resize(C.IMG_SIZE), dtype=np.uint8)
            letter, p = predict_top3(model, meta, small)[0]
            results.append({"letter": letter, "confidence": p})
            if len(preview) < 8:
                preview.append((small, letter, p))
        if preview:
            cols = st.columns(4)
            for j, (small, letter, p) in enumerate(preview):
                cols[j % 4].image(small, caption=f"{ar(letter)} {p*100:.0f}%", width=100)
        seq = merge_frame_predictions(results, min_run=min_run, confidence=conf_floor)
        st.write("**Estimated letter sequence**")
        st.code(" ".join(ar(x) for x in seq) if seq else "(nothing above the confidence floor)")
        st.caption("The still-image validation score does not establish video accuracy. A video "
                   "frame is not a dataset image: motion blur, crop errors and the merging rule all "
                   "change the result, and video accuracy is expected to be lower. No video score is "
                   "reported because no clip with known letters was available to measure one.")

# ------------------------------------------------------------- 7. word hints
with tabs[6]:
    st.subheader("Word suggestions from the letter sequence")
    default = "seen laam al meem"
    text = st.text_input("Letter sequence (class labels, separated by spaces or commas)", default)
    letters, unknown = parse_sequence(to_latin(text))
    if unknown:
        st.warning("Ignored " + str(len(unknown)) + " token(s) that are not one of the 32 class "
                   "labels: " + ", ".join(f"`{u}`" for u in unknown[:8]))
    if letters:
        st.write("**Your sequence:** " + " ".join(f"`{l}`" for l in letters))
        words = suggest_words(letters, max_results=5, include_below=True)
        if words and words[0]["below_threshold"]:
            st.info("No lexicon entry is close enough to count as a match. The nearest words are "
                    "listed below, below the match threshold, so the ranking is visible instead of "
                    "an empty result.")
        rows = pd.DataFrame([{
            "Word": w["word"],
            "Letters": w["letters"],
            "Score": w["score"],
            "Letters in place": f"{w['letters_in_place']}/{max(w['length'], len(letters))}",
            "Exact": "yes" if w["exact"] else "",
            "Above threshold": "no" if w["below_threshold"] else "yes",
        } for w in words])
        st.dataframe(rows, width="stretch", hide_index=True)
        top = words[0]
        marks = "".join("^" if m else "~" for m in top["marks"])
        st.code("\n".join([
            "your sequence : " + " ".join(letters),
            f"{top['word']:<14}: " + top["letters"],
            "match         : " + marks + f"   ({top['letters_in_place']} of "
            f"{max(top['length'], len(letters))} letters in the same place)",
        ]), language=None)
        st.caption("`^` means the letter is in the same position in both strings, `~` means it is "
                   "not. The score combines prefix agreement, overall letter similarity and length; "
                   "it is a similarity between two letter strings, not a probability that the word "
                   "is right.")
    lim = describe_limits()
    st.caption(f"Lexicon: {lim['lexicon_size']} hand-written words over {lim['letters']} letters, "
               f"{lim['distinct_sequences']} distinct letter sequences after removing repeats. "
               f"{lim['note']}. A word outside this list cannot be suggested, and a wrong letter in "
               "the sequence will usually outvote a short word.")
