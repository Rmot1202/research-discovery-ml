# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Final model study for the category classifier (run after scripts/03_classify.py).

Uses the winning setting from validation (TF-IDF + logistic regression, C=16, class_weight="balanced"):
  1. learning curve: train vs validation macro-F1 as training data grows (over/underfitting)
  2. temporal shift: train on 1991-2015 arXiv papers, test on 2026 arXiv papers
  3. final model: refit on train+validation, score on the untouched test split, save to models/
  4. out-of-domain check: compare predictions on OpenAlex works with their rule-mapped labels
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdn_ml.common import MODELS, RANDOM_STATE, RESULTS, load_clean
from rdn_ml.models import metrics, tfidf

OUT = RESULTS / "classification"
C_BEST, WEIGHT = 16.0, "balanced"
log = json.loads((OUT / "tuning_summary.json").read_text()) if (OUT / "tuning_summary.json").exists() else {}
df = load_clean()
sp = np.load(OUT / "split_indices.npz"); idx_train, idx_val, idx_test = sp["train"], sp["val"], sp["test"]
y, cats = df["primary_category"].values, df["categories"].values
classes = np.array(sorted(set(y[idx_train])))
arx = df.loc[np.concatenate([idx_train, idx_val, idx_test])]
log.update({"classes_kept": len(classes), "papers_used": int(len(arx)),
            "split": {"train": len(idx_train), "validation": len(idx_val), "test": len(idx_test)}})


def model():
    return LogisticRegression(C=C_BEST, class_weight=WEIGHT, max_iter=300)


# 1. learning curve -------------------------------------------------------------------------
vec = tfidf().fit(df.loc[idx_train, "text"])
Xtr, Xva = vec.transform(df.loc[idx_train, "text"]), vec.transform(df.loc[idx_val, "text"])
rng = np.random.default_rng(RANDOM_STATE); order = rng.permutation(len(idx_train))
lc = []
for frac in [0.03, 0.1, 0.3, 1.0]:
    take = order[: int(len(order) * frac)]
    clf = model().fit(Xtr[take], y[idx_train][take])
    tr_eval = take[:20000]
    lc.append({"train_size": len(take),
               "train_macro_f1": f1_score(y[idx_train][tr_eval], clf.predict(Xtr[tr_eval]), average="macro"),
               "val_macro_f1": f1_score(y[idx_val], clf.predict(Xva), average="macro"),
               "val_accuracy": accuracy_score(y[idx_val], clf.predict(Xva))})
    print(lc[-1], flush=True)
pd.DataFrame(lc).to_csv(OUT / "learning_curve.csv", index=False)

# 2. temporal shift -------------------------------------------------------------------------
old = arx.index[arx["year"] <= 2015].values; new = arx.index[arx["year"] >= 2026].values
v2 = tfidf().fit(df.loc[old, "text"])
clf = model().fit(v2.transform(df.loc[old, "text"]), y[old])
keep = np.isin(y[new], clf.classes_)
m_shift, _ = metrics(y[new][keep], clf.predict_proba(v2.transform(df.loc[new[keep], "text"])), clf.classes_, cats[new][keep])
# same-era reference: hold out 20% of the old papers
cut = rng.permutation(len(old)); o_tr, o_te = old[cut[: int(0.8 * len(old))]], old[cut[int(0.8 * len(old)):]]
v3 = tfidf().fit(df.loc[o_tr, "text"]); c3 = model().fit(v3.transform(df.loc[o_tr, "text"]), y[o_tr])
k3 = np.isin(y[o_te], c3.classes_)
m_same, _ = metrics(y[o_te][k3], c3.predict_proba(v3.transform(df.loc[o_te[k3], "text"])), c3.classes_, cats[o_te][k3])
pd.DataFrame([{"setting": "train 1991-2015 -> test 1991-2015 (held out)", **m_same},
              {"setting": "train 1991-2015 -> test 2026", **m_shift}]).to_csv(OUT / "temporal_shift.csv", index=False)
log["temporal"] = {"train_1991_2015": int(len(old)), "test_2026": int(keep.sum()), "same_era": m_same, "shifted": m_shift,
                   "class_share_1991_2015": pd.Series(y[old]).value_counts(normalize=True).round(4).head(8).to_dict(),
                   "class_share_2026": pd.Series(y[new]).value_counts(normalize=True).round(4).head(8).to_dict()}
print(log["temporal"], flush=True)

# 3. final model ----------------------------------------------------------------------------
idx_fit = np.concatenate([idx_train, idx_val])
final = Pipeline([("tfidf", tfidf()), ("clf", model())]).fit(df.loc[idx_fit, "text"], y[idx_fit])
m_final, pred = metrics(y[idx_test], final.predict_proba(df.loc[idx_test, "text"]), final.classes_, cats[idx_test])
log["final_model"] = {"name": "TF-IDF (1-2 grams, 200k features) + logistic regression", "C": C_BEST, "class_weight": WEIGHT,
                      "trained_on": int(len(idx_fit)), "test_metrics": m_final}
joblib.dump(final, MODELS / "category_classifier.joblib", compress=3)
pd.DataFrame({"arxiv_id": df.loc[idx_test, "arxiv_id"].values, "true": y[idx_test], "pred": pred,
              "confidence": final.predict_proba(df.loc[idx_test, "text"]).max(1).round(4)}).to_csv(OUT / "final_test_predictions.csv.gz", index=False)
print(log["final_model"], flush=True)

# 4. OpenAlex out-of-domain check -----------------------------------------------------------
oa = df[(df["source"] == "openalex") & df["primary_category"].isin(final.classes_)]
p = final.predict(oa["text"])
log["openalex_check"] = {"papers": int(len(oa)), "agreement_with_rule_mapped_label": round(float(np.mean(p == oa["primary_category"].values)), 4),
                         "rule_label_share": oa["primary_category"].value_counts(normalize=True).round(4).head(8).to_dict(),
                         "predicted_share": pd.Series(p).value_counts(normalize=True).round(4).head(8).to_dict()}
pd.DataFrame({"arxiv_id": oa["arxiv_id"], "openalex_topic": oa["openalex_topic"], "rule_label": oa["primary_category"],
              "model_label": p}).to_csv(OUT / "openalex_predictions.csv.gz", index=False)
(OUT / "summary.json").write_text(json.dumps(log, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else str(o)))
print(json.dumps(log["openalex_check"], indent=2))
