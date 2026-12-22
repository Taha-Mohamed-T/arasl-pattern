"""Build every figure that comes from the stored results (no retraining).

Figures are written to figures/ at 160 dpi and each one names the split it came from.
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import arasl_core as C

FIG = C.FIGURE_DIR
os.makedirs(FIG, exist_ok=True)
RES = "results"
plt.rcParams.update({"figure.dpi": 160, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.axisbelow": True})
MAN = json.load(open(f"{RES}/RUN_MANIFEST.json"))
OV = json.load(open(f"{RES}/val_overlap.json"))
RUN_ID = MAN["run_id"]
O = OV["comparison_train_rows"]
RUN = (f"{RUN_ID} | fit {O['train_rows_used']:,} grouped rows -> val {O['val_rows_total']:,} rows | "
       f"val rows sharing an md5 with those training rows: "
       f"{O['val_rows_sharing_md5_with_train_rows']:,} ({O['val_fraction_sharing_md5']*100:.2f}%)")
CAVEAT = ("Grouped CV keeps one md5 inside a fold; it does not make val independent of the training rows. "
          "Test split embargoed, never opened.")


def save(fig, name, caveat=True, run_label=None):
    """Save with the run id stamped on the figure so every number stays traceable."""
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.text(0.01, -0.02, run_label or RUN, fontsize=6.5, color="#555555", ha="left", va="top")
    if caveat:
        fig.text(0.01, -0.055, CAVEAT, fontsize=6.5, color="#555555", ha="left", va="top")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path, flush=True)


# F2 - cumulative explained variance of HOG features (fit only)
pv = json.load(open(f"{RES}/pca_variance.json"))
cum = np.array(pv["cumulative_variance"])
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(np.arange(1, len(cum) + 1), cum, lw=1.8, color="#1f4e79")
for p, n in pv["components_for"].items():
    inside = n <= len(cum)
    k = min(n, len(cum))
    y = cum[k - 1]
    ax.axvline(k, ls="--", lw=0.9, color="#b03a2e")
    label = f"{int(float(p)*100)}% at {n}" if inside else f"{int(float(p)*100)}%: needs >{len(cum)}"
    ax.annotate(label, xy=(k, y), xytext=(k + 12, y - 0.09), fontsize=8, color="#b03a2e",
                arrowprops=dict(arrowstyle="-", color="#b03a2e", lw=0.8))
for n, label in ((100, "PCA(100)"), (300, "PCA(300)")):
    ax.plot([n], [cum[n - 1]], "o", color="#1e8449", ms=5)
    ax.annotate(f"{label}: {cum[n-1]*100:.1f}%", xy=(n, cum[n - 1]), xytext=(n + 18, cum[n - 1] + 0.05),
                fontsize=8, color="#1e8449")
ax.set_xlabel("number of principal components")
ax.set_ylabel("cumulative explained variance")
ax.set_title("HOG feature variance captured by PCA (fitted on the fit split only)")
ax.set_ylim(0, 1.02)
save(fig, "F2_pca_cumulative_variance.png")

# F3 - tuning heat maps: C against gamma, per feature set
tun = json.load(open(f"{RES}/svm_tuning.json"))["results"]
fss = ["hog", "hog_pca100", "hog_pca300"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
for ax, fs in zip(axes, fss):
    rows = [r for r in tun if r["feature_set"] == fs]
    lin = [r for r in rows if r["kernel"] == "linear"]
    rbf = [r for r in rows if r["kernel"] == "rbf"]
    gammas = ["scale", 0.001]
    Cs = [1, 10, 100]
    M = np.full((len(gammas), len(Cs)), np.nan)
    for r in rbf:
        M[gammas.index(r["gamma"]), Cs.index(r["C"])] = r["mean_cv_accuracy"]
    im = ax.imshow(M, cmap="viridis", vmin=0.66, vmax=0.80, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i,j]:.3f}", ha="center", va="center",
                        color="white", fontsize=8)
    ax.set_xticks(range(len(Cs)), [f"C={c}" for c in Cs])
    ax.set_yticks(range(len(gammas)), [f"gamma={g}" for g in gammas])
    best_lin = max(r["mean_cv_accuracy"] for r in lin)
    ax.set_title(f"{fs}\nrbf CV accuracy (linear best {best_lin:.3f})", fontsize=9)
    ax.grid(False)
fig.suptitle("SVM tuning grid, grouped 5-fold CV inside fit (3,000 rows, md5 groups)\n"
             "cell value = mean CV accuracy (higher is better); linear kernel best shown per panel",
             fontsize=9)
fig.savefig(os.path.join(FIG, "F3_svm_tuning_heatmap.png"), bbox_inches="tight")
plt.close(fig)
print("wrote", os.path.join(FIG, "F3_svm_tuning_heatmap.png"), flush=True)

# F4 - comparison bars
rows = json.load(open(f"{RES}/comparison_val.json"))
df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("per_class", "classes", "cluster_label_map")} for r in rows])
fso = ["pixels", "hog", "hog_pca100", "hog_pca300"]
models = ["svm_rbf", "knn", "kmeans"]
labels = {"svm_rbf": "SVM (rbf, tuned)", "knn": "KNN (baseline, k=5)",
          "kmeans": "KMeans (baseline, 32 clusters)"}
fig, ax = plt.subplots(figsize=(7.5, 3.6))
w = 0.26
for i, m in enumerate(models):
    vals, xs = [], []
    for j, fs in enumerate(fso):
        sub = df[(df.model == m) & (df.feature_set == fs)]
        if len(sub):
            vals.append(sub.iloc[0]["accuracy"]); xs.append(j + (i - 1) * w)
    bars = ax.bar(xs, vals, width=w, label=labels[m])
    ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
ax.set_xticks(range(len(fso)), fso)
ax.set_ylabel("val accuracy")
ax.set_ylim(0, 1.0)
ax.set_title("SVM (tuned) against KNN and KMeans baselines across feature spaces, val split")
ax.legend(ncol=3, fontsize=8)
save(fig, "F4_model_comparison_accuracy.png")

# F5 - per-class precision and recall for the chosen model
best = max(rows, key=lambda r: r["accuracy"])
pc = best["per_class"]
classes = sorted(pc, key=lambda c: pc[c]["recall"])
prec = [pc[c]["precision"] for c in classes]
rec = [pc[c]["recall"] for c in classes]
fig, ax = plt.subplots(figsize=(9, 3.4))
x = np.arange(len(classes))
ax.bar(x - 0.2, prec, width=0.4, label="precision")
ax.bar(x + 0.2, rec, width=0.4, label="recall")
ax.set_xticks(x, classes, rotation=90, fontsize=7)
ax.set_ylim(0.4, 1.02)
ax.set_ylabel("score")
ax.set_title(f"Per-class precision and recall, {best['model']} on {best['feature_set']}, val split")
ax.legend(fontsize=8)
save(fig, "F5_per_class_precision_recall.png")

# F6 - normalised confusion matrix, chosen model
cm = np.load(f"{RES}/cm_{best['model']}_{best['feature_set']}_val.npy")
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(7.6, 6.6))
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(best["classes"])), best["classes"], rotation=90, fontsize=6)
ax.set_yticks(range(len(best["classes"])), best["classes"], fontsize=6)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
ax.set_title(f"Confusion matrix (row-normalised), {best['model']} on {best['feature_set']}, val split")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.8, label="fraction of true class")
save(fig, "F6_confusion_chosen_model_val.png")

# F7 - small multiples of the SVM rbf matrices
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
for ax, fs in zip(axes, ["hog", "hog_pca100", "hog_pca300"]):
    m = np.load(f"{RES}/cm_svm_rbf_{fs}_val.npy").astype(float)
    m = m / m.sum(axis=1, keepdims=True)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    acc = df[(df.model == "svm_rbf") & (df.feature_set == fs)].iloc[0]["accuracy"]
    ax.set_title(f"{fs} (val acc {acc:.3f})", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
fig.suptitle("SVM (rbf) confusion matrices by feature space, val split", y=1.02)
save(fig, "F7_confusion_svm_feature_spaces.png")

# F1 - one sample image per class, from the fit split
idx = C.load_index()
samples = []
for cls in sorted(idx["class"].unique()):
    row = idx[(idx["class"] == cls) & (idx["split"] == "fit")].iloc[0]
    samples.append((cls, C.load_gray(row["path"])))
fig, axes = plt.subplots(4, 8, figsize=(11, 6))
for ax, (cls, img) in zip(axes.ravel(), samples):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(cls, fontsize=8)
    ax.axis("off")
fig.suptitle("One preprocessed 64x64 sample per class (grayscale, as fed to the models)")
save(fig, "F1_class_samples.png")
print("all figures written", flush=True)

# F4b - full-fit headline comparison, with the compute-budget rbf row marked
hl = pd.read_csv(f"{RES}/headline_table.csv")
lab = {"knn1": "KNN (k=1, tuned)", "kmeans": "KMeans (baseline)", "svm_linear": "SVM (linear, SGD hinge)",
       "svm_rbf": "SVM (rbf, tuned)"}
fso = ["pixels", "hog", "hog_pca100", "hog_pca300"]
models = ["knn1", "svm_linear", "svm_rbf", "kmeans"]
fig, ax = plt.subplots(figsize=(8.4, 3.8))
w = 0.2
for i, m in enumerate(models):
    xs, vals, alphas = [], [], []
    for j, fs in enumerate(fso):
        sub = hl[(hl.model == m) & (hl.feature_set == fs)]
        if len(sub):
            r = sub.iloc[0]
            xs.append(j + (i - 1.5) * w)
            vals.append(r["accuracy_all_val"])
            alphas.append(1.0 if r["train_mode"] == "full" else 0.45)
    if xs:
        bars = ax.bar(xs, vals, width=w, label=lab[m])
        for b, a in zip(bars, alphas):
            b.set_alpha(a)
        ax.bar_label(bars, fmt="%.3f", fontsize=6, padding=1, rotation=90)
ax.set_xticks(range(len(fso)), fso)
ax.set_ylabel("val accuracy")
ax.set_ylim(0, 1.22)
ax.set_title("Full-fit comparison on the same val split (faded bar = compute-budget run, not full fit)")
ax.legend(ncol=4, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.02))
ax.text(0.0, -0.16, "Full-fit rows: 34,483 fit rows. Faded: rbf SVM at 8,000 rows. "
        "KMeans on raw pixels excluded (memory). SGD hinge linear reported at 30 epochs, not converged.",
        fontsize=6, color="#555555", transform=ax.transAxes)
FULL_LABEL = (f"{RUN_ID} | full-fit rows trained on all {int(hl[hl.train_mode=='full'].train_rows.max()):,} "
              f"fit rows -> val 8,541 rows | 756 val rows share an md5 with the full fit split")
save(fig, "F4b_headline_fullfit_comparison.png", caveat=False, run_label=FULL_LABEL)
