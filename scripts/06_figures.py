# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Make every results graph in results/figures/ from the CSV/JSON outputs of scripts 01-05."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdn_ml.common import CATEGORY_LABELS, FIGURES, RESULTS, load_clean

FIGURES.mkdir(parents=True, exist_ok=True)
ACCENT, GRAY, DARK, LIGHT = "#1F5FAD", "#9AA4AF", "#1E2530", "#D9DEE4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6B7480", "axes.titleweight": "bold", "axes.titlesize": 13, "figure.dpi": 150})
C = RESULTS / "classification"; CL = RESULTS / "clustering"; R = RESULTS / "retrieval"


def save(fig, name, source="Source: Research Discovery Network database (117,784 papers), analysis by the author."):
    fig.text(0.01, 0.005, source, fontsize=8, color="#6B7480")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIGURES / name, bbox_inches="tight"); plt.close(fig); print("saved", name)


df = load_clean()

# 1. EDA: papers by year and source -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4))
yr = df.groupby(["year", "source"]).size().unstack(fill_value=0).reindex(range(1991, 2027), fill_value=0)
ax.bar(yr.index, yr.get("arxiv", 0), color=ACCENT, label="arXiv")
ax.bar(yr.index, yr.get("openalex", 0), bottom=yr.get("arxiv", 0), color=GRAY, label="OpenAlex")
ax.set_title("Papers per year: an early backfill, a 10-year gap, and a 2026 import"); ax.set_ylabel("papers"); ax.legend(frameon=False)
ax.annotate("2016-2025: only %d papers" % int(yr.loc[2016:2025].values.sum()), xy=(2020, 300), xytext=(2016.5, 9000),
            arrowprops=dict(arrowstyle="->", color=DARK), fontsize=10)
save(fig, "eda_papers_per_year.png")

# 2. EDA: class balance (target) ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 7))
vc = df[df["source"] == "arxiv"]["primary_category"].value_counts()
colors = [ACCENT if v >= 300 else "#C44E52" for v in vc.values]
ax.barh([f"{c} {CATEGORY_LABELS.get(c, '')[:28]}" for c in vc.index][::-1], vc.values[::-1], color=colors[::-1])
ax.axvline(300, color=DARK, ls="--", lw=1); ax.text(330, 1, "300-paper cutoff", fontsize=9)
ax.set_title("Target imbalance: the largest category is %dx the smallest kept one" % (vc.iloc[0] // vc[vc >= 300].iloc[-1]))
ax.set_xlabel("arXiv papers with this primary category"); ax.tick_params(axis="y", labelsize=8)
save(fig, "eda_class_balance.png")

# 3. EDA: abstract length and number of categories ---------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(df["abstract_words"].clip(upper=450), bins=45, color=ACCENT)
axes[0].axvline(df["abstract_words"].median(), color=DARK, ls="--"); axes[0].set_title("Abstract length (words)")
axes[0].text(df["abstract_words"].median() + 8, axes[0].get_ylim()[1] * 0.85, f"median {int(df['abstract_words'].median())}")
nc = df[df["source"] == "arxiv"]["n_categories"].clip(upper=5).value_counts().sort_index()
axes[1].bar([str(i) if i < 5 else "5+" for i in nc.index], nc.values / nc.sum() * 100, color=[GRAY] + [ACCENT] * (len(nc) - 1))
axes[1].set_title("Categories listed per arXiv paper"); axes[1].set_ylabel("% of papers")
for i, v in enumerate(nc.values / nc.sum() * 100):
    axes[1].text(i, v + 1, f"{v:.0f}%", ha="center")
save(fig, "eda_text_and_labels.png")

# 4. Model comparison on held-out test ----------------------------------------------------------
t = pd.read_csv(C / "test_metrics.csv").sort_values("macro_f1")
fig, ax = plt.subplots(figsize=(10, 4.2))
y = np.arange(len(t)); h = 0.26
for k, (col, lab, colr) in enumerate([("accuracy", "accuracy", GRAY), ("macro_f1", "macro-F1", ACCENT), ("top3_accuracy", "top-3 accuracy", "#7FA7D6")]):
    ax.barh(y + (k - 1) * h, t[col], h, color=colr, label=lab)
    for yi, v in zip(y, t[col]):
        ax.text(v + 0.005, yi + (k - 1) * h, f"{v:.2f}", va="center", fontsize=8)
ax.set_yticks(y); ax.set_yticklabels(t["model"]); ax.set_xlim(0, 1.05); ax.legend(frameon=False, loc="lower right")
ax.set_title("Held-out test (15%): every text model is far above the baseline")
save(fig, "model_comparison_test.png")

# 5. Hyper-parameter experiments (validation) ---------------------------------------------------
e = pd.read_csv(C / "tuning_experiments.csv")
e = e[e["model"] != "Majority baseline"]
fig, ax = plt.subplots(figsize=(10, 4))
short_m = {"TF-IDF + Complement NB": "CNB", "TF-IDF + Linear SVM": "SVM", "TF-IDF + Logistic Regression": "LR"}
def _p(p):
    return str(p).replace("(", "").replace(")", "").replace("'", "").replace(", None", "").replace(", ", " ")
labels = [f"{short_m.get(m, m)}\n{_p(p)}" for m, p in zip(e["model"], e["param"])]
x = np.arange(len(e))
ax.bar(x - 0.2, e["train_macro_f1"], 0.4, color=GRAY, label="train macro-F1")
ax.bar(x + 0.2, e["val_macro_f1"], 0.4, color=ACCENT, label="validation macro-F1")
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1.05); ax.legend(frameon=False)
ax.set_title("Parameter experiments (validation set): the train-validation gap shows overfitting\nCNB = Complement NB (alpha), SVM = linear SVM (C), LR = logistic regression (C, class weight)", fontsize=11)
save(fig, "tuning_train_vs_validation.png")

# 6. Learning curve ------------------------------------------------------------------------------
lc = pd.read_csv(C / "learning_curve.csv")
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(lc["train_size"], lc["train_macro_f1"], "o-", color=GRAY, label="training")
ax.plot(lc["train_size"], lc["val_macro_f1"], "o-", color=ACCENT, label="validation")
for xv, yv in zip(lc["train_size"], lc["val_macro_f1"]):
    ax.text(xv, yv - 0.05, f"{yv:.2f}", ha="center", fontsize=9, color=ACCENT)
ax.set_xscale("log"); ax.set_xlabel("training papers (log scale)"); ax.set_ylabel("macro-F1"); ax.set_ylim(0, 1.05)
ax.set_title("Learning curve: more data still helps, but the gap stays large"); ax.legend(frameon=False)
save(fig, "learning_curve.png")

# 7. Per-class F1 ------------------------------------------------------------------------------
pc = pd.read_csv(C / "per_class_tfidf.csv", index_col=0)
pc = pc[pc.index.str.startswith("cs.")].sort_values("f1-score")
fig, ax = plt.subplots(figsize=(10, 8))
cols = [("#C44E52" if v < 0.4 else ACCENT if v >= 0.7 else GRAY) for v in pc["f1-score"]]
ax.barh([f"{c} {CATEGORY_LABELS.get(c, '')[:26]}  (n={int(s)})" for c, s in zip(pc.index, pc["support"])], pc["f1-score"], color=cols)
ax.axvline(0.7, color=DARK, ls=":", lw=1)
ax.set_xlabel("F1 on held-out test"); ax.set_xlim(0, 1); ax.tick_params(axis="y", labelsize=8)
ax.set_title("Where the model does well and poorly (TF-IDF + logistic regression)")
save(fig, "per_class_f1.png")

# 8. Confusion matrix (row-normalised, top 15 classes) ----------------------------------------
cm = pd.read_csv(C / "confusion_tfidf.csv", index_col=0)
top = cm.sum(1).sort_values(ascending=False).index[:15]
sub = cm.loc[top, top]; norm = sub.div(cm.loc[top].sum(1), axis=0)
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(top))); ax.set_xticklabels(top, rotation=60, ha="right"); ax.set_yticks(range(len(top))); ax.set_yticklabels(top)
for i in range(len(top)):
    for j in range(len(top)):
        v = norm.values[i, j]
        if v >= 0.04:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.5 else DARK)
ax.set_xlabel("predicted"); ax.set_ylabel("true primary category")
ax.set_title("Confusion matrix (15 largest categories, row share)"); fig.colorbar(im, ax=ax, shrink=0.7)
save(fig, "confusion_matrix.png")

# 9. Strict vs any-listed accuracy (multi-label effect) + temporal shift --------------------------
s = json.load(open(C / "summary.json")); tm = pd.read_csv(C / "temporal_shift.csv")
best = t.sort_values("macro_f1").iloc[-1]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
vals = [best["accuracy"], best["top3_accuracy"], best["any_listed_category_accuracy"]]
axes[0].bar(["exact primary", "true label in top 3", "prediction is one of\nthe paper's categories"], vals, color=[GRAY, ACCENT, ACCENT])
for i, v in enumerate(vals):
    axes[0].text(i, v + 0.01, f"{v:.0%}", ha="center")
axes[0].set_ylim(0, 1.05); axes[0].set_title(f"How 'correct' is defined matters\n({best['model']})", fontsize=11)
same, shf = tm.iloc[0], tm.iloc[1]
vals2 = [same["accuracy"], shf["accuracy"], same["macro_f1"], shf["macro_f1"]]
axes[1].bar(["accuracy\nsame era", "accuracy\n2026", "macro-F1\nsame era", "macro-F1\n2026"], vals2,
            color=[ACCENT, "#C44E52", ACCENT, "#C44E52"])
for i, v in enumerate(vals2):
    axes[1].text(i, v + 0.01, f"{v:.2f}", ha="center")
axes[1].set_ylim(0, 1.05); axes[1].set_title("Trained on 1991-2015 papers: tested on held-out\n1991-2015 papers (same era) vs 2026 papers", fontsize=11)
save(fig, "multilabel_and_temporal.png")

# 10. OpenAlex out-of-domain check --------------------------------------------------------------
oa = pd.read_csv(C / "openalex_predictions.csv.gz")
ct = pd.crosstab(oa["rule_label"], oa["model_label"])
toprule = oa["rule_label"].value_counts().index[:8]
agree = [(oa[oa.rule_label == r].model_label == r).mean() for r in toprule]
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(toprule, agree, color=ACCENT)
for i, (r, v) in enumerate(zip(toprule, agree)):
    ax.text(i, v + 0.01, f"{v:.0%}\nn={int((oa.rule_label == r).sum())}", ha="center", fontsize=8)
ax.set_ylim(0, 1.1); ax.set_ylabel("model agrees with OpenAlex rule label")
ax.set_title(f"OpenAlex papers (labels mapped by rule): overall agreement {s['openalex_check']['agreement_with_rule_mapped_label']:.0%}")
save(fig, "openalex_agreement.png")

# 11. Clustering: the site's own groups vs random ------------------------------------------------
if (CL / "site_groups_eval.csv").exists():
    sg = pd.read_csv(CL / "site_groups_eval.csv").sort_values("loo_nearest_centroid_accuracy")
    fig, ax = plt.subplots(figsize=(10, 7))
    yy = np.arange(len(sg))
    ax.barh(yy, sg["loo_nearest_centroid_accuracy"], color=ACCENT, label="site's subtopic recovered from text")
    ax.scatter(sg["chance_accuracy"], yy, color="#C44E52", zorder=3, label="chance (1/k)", s=14)
    ax.set_yticks(yy); ax.set_yticklabels(sg["category"], fontsize=8); ax.set_xlim(0, 1); ax.legend(frameon=False, loc="lower right")
    ax.set_title("The site's subtopics are recoverable from their words far above chance")
    ax.set_xlabel("leave-one-out nearest-centroid accuracy on the 8 example papers per subtopic")
    save(fig, "site_subtopics_vs_chance.png")
    ks = pd.read_csv(CL / "k_scan.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cat, g in ks.groupby("category"):
        axes[0].plot(g["k"], g["silhouette"], "-", color=LIGHT, lw=1)
        axes[1].plot(g["k"], g["nmi_secondary"], "-", color=LIGHT, lw=1)
    m = ks.groupby("k")[["silhouette", "nmi_secondary"]].mean()
    axes[0].plot(m.index, m["silhouette"], "o-", color=ACCENT, lw=2.5, label="mean of categories")
    axes[1].plot(m.index, m["nmi_secondary"], "o-", color=ACCENT, lw=2.5)
    for a in axes:
        a.axvspan(2, 10, color=ACCENT, alpha=0.06); a.set_xlabel("number of subtopics k")
    axes[0].set_title("Separation (cosine silhouette)"); axes[1].set_title("Agreement with authors' secondary categories (NMI)")
    axes[0].legend(frameon=False); axes[0].text(2.2, axes[0].get_ylim()[1] * 0.95, "site's k range", color=ACCENT, fontsize=9)
    save(fig, "clustering_k_scan.png")

# 12. Retrieval ---------------------------------------------------------------------------------
if (R / "retrieval_metrics.csv").exists():
    rm = pd.read_csv(R / "retrieval_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, (q, g) in zip(axes, rm.groupby("query", sort=False)):
        x = np.arange(len(g))
        a.bar(x - 0.2, g["recall@1"], 0.4, color=GRAY, label="Recall@1")
        a.bar(x + 0.2, g["recall@8"], 0.4, color=ACCENT, label="Recall@8 (what the LLM sees)")
        for xi, v in zip(x, g["recall@8"]):
            a.text(xi + 0.2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
        a.set_xticks(x); a.set_xticklabels([m.split(" (")[0].replace("Two-stage: ", "2-stage\n") for m in g["method"]], fontsize=8)
        a.set_title(f"Query = {q}"); a.set_ylim(0, 1.1)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8); axes[0].set_ylim(0, 1.25); axes[1].set_ylim(0, 1.25)
    save(fig, "retrieval_recall.png")

# 14. Course algorithms (KNN, tree, forest, MLP) next to the main models + MLP loss curve -----------
if (C / "test_metrics_course_models.csv").exists():
    allm = pd.concat([pd.read_csv(C / "test_metrics.csv"), pd.read_csv(C / "test_metrics_course_models.csv")], ignore_index=True)
    allm = allm.sort_values("macro_f1")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
    yy = np.arange(len(allm)); a = axes[0]
    a.barh(yy + 0.2, allm["accuracy"], 0.4, color=GRAY, label="accuracy")
    a.barh(yy - 0.2, allm["macro_f1"], 0.4, color=ACCENT, label="macro-F1")
    for yi, v in zip(yy, allm["macro_f1"]):
        a.text(v + 0.01, yi - 0.2, f"{v:.2f}", va="center", fontsize=8)
    a.set_yticks(yy); a.set_yticklabels([m.replace("TF-IDF + ", "") for m in allm["model"]], fontsize=9); a.set_xlim(0, 1)
    a.legend(frameon=False, loc="lower right"); a.set_title("Test scores: main models and course algorithms", fontsize=11)
    cv = json.load(open(C / "mlp_loss_curves.json")); b = axes[1]; b2 = b.twinx()
    for (k, v), ls in zip(cv.items(), ["-", "--"]):
        lab = json.loads(k)
        b.plot(range(1, len(v["loss"]) + 1), v["loss"], ls, color=DARK, label=f"training loss, {lab['hidden']} units")
        b2.plot(range(1, len(v["val_score"]) + 1), v["val_score"], ls, color=ACCENT, label=f"validation accuracy, {lab['hidden']} units")
    b.set_xlabel("epoch"); b.set_ylabel("training loss"); b2.set_ylabel("validation accuracy", color=ACCENT)
    h1, l1 = b.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels(); b.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    b.set_title("MLP loss curve: training loss keeps falling while\nvalidation accuracy peaks by epoch 4–7 (overfitting)", fontsize=11)
    save(fig, "course_models.png")
