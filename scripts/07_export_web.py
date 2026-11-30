# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Export data and a compact in-browser classifier for the sister website (site/).

The saved model (200k features) is too big for a web page, so this trains a compact twin with the
same recipe (TF-IDF 1-2 grams + balanced logistic regression, C=16) limited to 20,000 features,
reports its test score next to the full model's, and writes:
  site/data/model.json     vocabulary, idf, int8-quantised weights, intercepts, stop words
  site/data/story.json     every number and table the story charts need
  site/data/sample.json    1,200 test papers with true/predicted category (the hero dots)
  site/data/subtopics.json snapshot of the live site's subtopics (fallback when the API is blocked)
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdn_ml.common import CATEGORY_LABELS, RESULTS, ROOT, load_clean
from rdn_ml.models import metrics

SITE = ROOT / "site" / "data"; SITE.mkdir(parents=True, exist_ok=True)
C = RESULTS / "classification"; CL = RESULTS / "clustering"; R = RESULTS / "retrieval"
df = load_clean()
sp = np.load(C / "split_indices.npz"); idx_fit = np.concatenate([sp["train"], sp["val"]]); idx_test = sp["test"]
y, cats = df["primary_category"].values, df["categories"].values

# ---- compact model ------------------------------------------------------------------------
vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_df=0.5, max_features=20000, sublinear_tf=True, dtype=np.float32)
Xf = vec.fit_transform(df.loc[idx_fit, "text"]); Xt = vec.transform(df.loc[idx_test, "text"])
clf = LogisticRegression(C=16.0, class_weight="balanced", max_iter=300).fit(Xf, y[idx_fit])
m_small, _ = metrics(y[idx_test], clf.predict_proba(Xt), clf.classes_, cats[idx_test])
W = clf.coef_.astype(np.float32)                          # (classes, features)
scale = np.abs(W).max(axis=1, keepdims=True) / 127.0
Q = np.round(W / scale).astype(np.int8)
# check quantisation cost
P_q = (Xt @ (Q * scale).T) + clf.intercept_
acc_q = float(np.mean(clf.classes_[P_q.argmax(1)] == y[idx_test]))
vocab = vec.get_feature_names_out().tolist()
model = {"classes": clf.classes_.tolist(), "labels": {c: CATEGORY_LABELS[c] for c in clf.classes_},
         "vocab": vocab, "idf": np.round(vec.idf_, 4).tolist(), "scale": np.round(scale.ravel(), 7).tolist(),
         "intercept": np.round(clf.intercept_, 5).tolist(),
         "weights_b64": base64.b64encode(Q.T.copy().tobytes()).decode(),   # feature-major: features x classes
         "stop_words": sorted(ENGLISH_STOP_WORDS), "test_metrics": m_small, "quantised_accuracy": round(acc_q, 4)}
(SITE / "model.json").write_text(json.dumps(model, separators=(",", ":")))
print("compact model", m_small, "int8 accuracy", acc_q, flush=True)

# parity fixture for the JS tokenizer test
fx = df.loc[idx_test[:200]]
pf = clf.predict_proba(vec.transform(fx["text"]))
(ROOT / "site" / "parity.json").write_text(json.dumps([{"text": t, "pred": clf.classes_[p.argmax()], "p": float(p.max())} for t, p in zip(fx["text"], pf)]))

# ---- hero sample --------------------------------------------------------------------------
fp = pd.read_csv(C / "final_test_predictions.csv.gz", dtype={"arxiv_id": str})
samp = fp.sample(1200, random_state=7).merge(df[["arxiv_id", "title", "year", "categories"]], on="arxiv_id")
samp["listed"] = [int(p in str(c).split()) for p, c in zip(samp["pred"], samp["categories"])]
samp["title"] = samp["title"].str.slice(0, 110)
(SITE / "sample.json").write_text(json.dumps(samp[["arxiv_id", "title", "year", "true", "pred", "confidence", "listed"]].to_dict("records"), separators=(",", ":")))

# ---- story numbers ------------------------------------------------------------------------
s = json.loads((C / "summary.json").read_text()); q = json.loads((RESULTS / "data_quality.json").read_text())
arx = df[df["source"] == "arxiv"]
yr = df.groupby(["year", "source"]).size().unstack(fill_value=0)
pc = pd.read_csv(C / "per_class_tfidf.csv", index_col=0); pc = pc[pc.index.str.startswith("cs.")]
cm = pd.read_csv(C / "confusion_tfidf.csv", index_col=0)
pairs = cm.stack().reset_index(); pairs.columns = ["true", "pred", "n"]
pairs = pairs[pairs["true"] != pairs["pred"]].sort_values("n", ascending=False).head(10)   # off-diagonal only
oa = pd.read_csv(C / "openalex_predictions.csv.gz", dtype={"arxiv_id": str})
oa_top = oa["rule_label"].value_counts().index[:8]
tt = pd.read_csv(C / "test_metrics.csv"); base = tt[tt.model.str.contains("baseline", case=False)].iloc[0]
lc = pd.read_csv(C / "learning_curve.csv"); tm = pd.read_csv(C / "temporal_shift.csv")
hi = fp["confidence"] >= 0.6
story = {
    "baseline": {"accuracy": float(base["accuracy"]), "macro_f1": float(base["macro_f1"])},
    "calib": {"acc_hi": float((fp.true == fp.pred)[hi].mean()), "cov_hi": float(hi.mean()), "acc_lo": float((fp.true == fp.pred)[~hi].mean())},
    "lc": {"first": float(lc.val_macro_f1.iloc[0]), "last": float(lc.val_macro_f1.iloc[-1])},
    "temporal_named": {"same": tm.iloc[0].to_dict(), "shift": tm.iloc[1].to_dict()},
    "quality": q, "final": {**s["final_model"], "n_test": int(len(idx_test))}, "temporal": s["temporal"], "openalex": {**s["openalex_check"], "n": s["openalex_check"]["papers"], "agreement": s["openalex_check"]["agreement_with_rule_mapped_label"]},
    "compact": {"test_metrics": m_small, "features": len(vocab)},
    "years": [{"year": int(i), "arxiv": int(r.get("arxiv", 0)), "openalex": int(r.get("openalex", 0))} for i, r in yr.iterrows()],
    "classes": [{"code": c, "name": CATEGORY_LABELS[c], "n": int(n)} for c, n in arx["primary_category"].value_counts().items()],
    "multi_category_share": float((arx["n_categories"] >= 2).mean()),
    "test": pd.read_csv(C / "test_metrics.csv").to_dict("records"),
    "course_test": pd.read_csv(C / "test_metrics_course_models.csv").to_dict("records"),
    "course_summary": json.load(open(C / "course_models_summary.json")),
    "tuning": pd.read_csv(C / "tuning_experiments.csv").fillna("").to_dict("records"),
    "learning_curve": pd.read_csv(C / "learning_curve.csv").to_dict("records"),
    "temporal_table": pd.read_csv(C / "temporal_shift.csv").to_dict("records"),
    "per_class": [{"code": c, "name": CATEGORY_LABELS[c], "f1": round(float(r["f1-score"]), 4), "precision": round(float(r["precision"]), 4),
                   "recall": round(float(r["recall"]), 4), "n": int(r["support"])} for c, r in pc.iterrows()],
    "confusions": pairs.to_dict("records"),
    "openalex_by_rule": [{"code": r, "n": int((oa.rule_label == r).sum()), "agree": float((oa[oa.rule_label == r].model_label == r).mean())} for r in oa_top],
    "cluster_summary": json.loads((CL / "summary.json").read_text()),
    "site_groups": pd.read_csv(CL / "site_groups_eval.csv").to_dict("records"),
    "k_scan": pd.read_csv(CL / "k_scan.csv").groupby("k")[["silhouette", "nmi_secondary"]].mean().round(4).reset_index().to_dict("records"),
    "retrieval": pd.read_csv(R / "retrieval_metrics.csv").to_dict("records"),
}
(SITE / "story.json").write_text(json.dumps(story, separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o)).replace("NaN", "null"))

# ---- demo examples: the first test paper in a few categories (not cherry-picked for correctness)
ex = []
for c in ["cs.RO", "cs.CR", "cs.CL", "cs.SE"]:
    r = df.loc[idx_test][df.loc[idx_test, "primary_category"] == c].iloc[0]
    ex.append({"label": CATEGORY_LABELS[c], "code": c, "title": r["title"], "text": r["text"][:1500]})
(SITE / "examples.json").write_text(json.dumps(ex))

# ---- subtopic snapshot (no abstracts, 3 example titles each) ------------------------------
live = json.loads((CL / "live_site_subtopics.json").read_text())
snap = {c: {"total": v.get("total_papers"), "source": v.get("source"),
            "clusters": [{"label": k["label"], "terms": k["terms"][:6], "size": k["size"],
                          "examples": [{"id": p["arxiv_id"], "title": p["title"], "url": p.get("url")} for p in k.get("papers", [])[:3]]}
                         for k in v.get("clusters", [])]} for c, v in live.items() if "clusters" in v}
(SITE / "subtopics.json").write_text(json.dumps(snap, separators=(",", ":")))
for f in SITE.iterdir():
    print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")
