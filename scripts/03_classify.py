# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Supervised task: predict a paper's arXiv primary category from its title + abstract.

Trains a majority baseline and TF-IDF models (Complement NB, linear SVM, logistic regression),
tunes them on a validation split and evaluates the selected settings on a held-out test split.
scripts/03b_final_model.py then studies over/underfitting, distribution shift and saves the model. All outputs go to results/ and models/.

Usage: python scripts/03_classify.py          (TF-IDF models; this is what produced results/)
       python scripts/03_classify.py --emb    (optional: adds embedding models if you export stored vectors)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdn_ml.common import CATEGORY_LABELS, DATA, MODELS, RANDOM_STATE, RESULTS, load_clean
from rdn_ml.models import metrics, scores_of, tfidf

parser = argparse.ArgumentParser()
parser.add_argument("--emb", action="store_true", help="also train on stored bge-small embeddings (data/embeddings_bge_small.npy)")
parser.add_argument("--min-count", type=int, default=300)
args = parser.parse_args()
OUT = RESULTS / "classification"; OUT.mkdir(parents=True, exist_ok=True); MODELS.mkdir(exist_ok=True)
log = {}


# ----------------------------------------------------------------------------- data
df = load_clean()
emb = None if not args.emb else np.load(DATA / "embeddings_bge_small.npy").astype(np.float32)
arx = df[df["source"] == "arxiv"]
counts = arx["primary_category"].value_counts()
keep = counts[counts >= args.min_count].index
log["classes_kept"] = int(len(keep)); log["classes_dropped"] = counts[counts < args.min_count].to_dict()
arx = arx[arx["primary_category"].isin(keep)]
log["papers_used"] = int(len(arx))
idx_train, idx_temp = train_test_split(arx.index.values, test_size=0.30, stratify=arx["primary_category"], random_state=RANDOM_STATE)
idx_val, idx_test = train_test_split(idx_temp, test_size=0.50, stratify=arx.loc[idx_temp, "primary_category"], random_state=RANDOM_STATE)
log["split"] = {"train": len(idx_train), "validation": len(idx_val), "test": len(idx_test)}
np.savez(OUT / "split_indices.npz", train=idx_train, val=idx_val, test=idx_test)
y = df["primary_category"].values
cats = df["categories"].values
classes = np.array(sorted(keep))

vec = tfidf().fit(df.loc[idx_train, "text"])
Xtr, Xva, Xte = (vec.transform(df.loc[i, "text"]) for i in (idx_train, idx_val, idx_test))
log["tfidf_vocabulary"] = len(vec.vocabulary_)
print("tf-idf", Xtr.shape, flush=True)

# ----------------------------------------------------------------------------- tuning on validation
experiments = []


def run(name, make, params, Xa, Xb, feature):
    best = None
    for p in params:
        t = time.time(); clf = make(p).fit(Xa, y[idx_train])
        assert list(clf.classes_) == list(classes)
        m_val, _ = metrics(y[idx_val], scores_of(clf, Xb), classes)
        m_tr, _ = metrics(y[idx_train][:20000], scores_of(clf, Xa[:20000]), classes)
        row = {"model": name, "features": feature, "param": str(p), "fit_seconds": round(time.time() - t, 1),
               "train_accuracy": m_tr["accuracy"], "train_macro_f1": m_tr["macro_f1"],
               "val_accuracy": m_val["accuracy"], "val_macro_f1": m_val["macro_f1"], "val_top3": m_val["top3_accuracy"]}
        experiments.append(row); print(row, flush=True)
        if best is None or row["val_macro_f1"] > best[0]["val_macro_f1"]:
            best = (row, clf)
    return best


best = {}
best["Majority baseline"] = run("Majority baseline", lambda p: DummyClassifier(strategy="most_frequent"), [None], Xtr, Xva, "none")
best["TF-IDF + Complement NB"] = run("TF-IDF + Complement NB", lambda a: ComplementNB(alpha=a), [0.1, 0.3, 1.0], Xtr, Xva, "tf-idf")
best["TF-IDF + Linear SVM"] = run("TF-IDF + Linear SVM", lambda c: LinearSVC(C=c), [0.1, 0.3, 1.0], Xtr, Xva, "tf-idf")
best["TF-IDF + Logistic Regression"] = run(
    "TF-IDF + Logistic Regression", lambda p: LogisticRegression(C=p[0], class_weight=p[1], max_iter=300),
    [(4.0, None), (16.0, None), (16.0, "balanced")], Xtr, Xva, "tf-idf")
if emb is not None:
    Etr, Eva, Ete = emb[idx_train], emb[idx_val], emb[idx_test]
    best["bge-small embeddings + Logistic Regression"] = run(
        "bge-small embeddings + Logistic Regression", lambda p: LogisticRegression(C=p[0], class_weight=p[1], max_iter=1000),
        [(1.0, None), (10.0, None), (50.0, None), (10.0, "balanced")], Etr, Eva, "embeddings (384-d)")

# Ensemble: weighted average of the two logistic-regression probability outputs (weight tuned on validation).
if emb is not None:
    lr_t = best["TF-IDF + Logistic Regression"][1]; lr_e = best["bge-small embeddings + Logistic Regression"][1]
    Pt_va, Pe_va = lr_t.predict_proba(Xva), lr_e.predict_proba(Eva)
    ens = []
    for w in [0.3, 0.5, 0.7]:
        m, _ = metrics(y[idx_val], w * Pt_va + (1 - w) * Pe_va, classes)
        ens.append((m["macro_f1"], w)); experiments.append({"model": "Ensemble (TF-IDF LR + embedding LR)", "features": "both", "param": f"w_tfidf={w}",
                                                             "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"], "val_top3": m["top3_accuracy"]})
    w_best = max(ens)[1]; log["ensemble_weight_tfidf"] = w_best
pd.DataFrame(experiments).to_csv(OUT / "tuning_experiments.csv", index=False)

# ----------------------------------------------------------------------------- held-out test
test_rows, test_scores = [], {}
for name, (row, clf) in best.items():
    Xt = Ete if "embeddings" in name else Xte
    test_scores[name] = scores_of(clf, Xt)
if emb is not None:
    test_scores["Ensemble (TF-IDF LR + embedding LR)"] = (
        w_best * test_scores["TF-IDF + Logistic Regression"] + (1 - w_best) * test_scores["bge-small embeddings + Logistic Regression"])
for name, s in test_scores.items():
    m, pred = metrics(y[idx_test], s, classes, cats[idx_test])
    chosen = best[name][0]["param"] if name in best else f"w_tfidf={w_best}"
    test_rows.append({"model": name, "selected_setting": chosen, **m})
test_table = pd.DataFrame(test_rows).sort_values("macro_f1", ascending=False)
test_table.to_csv(OUT / "test_metrics.csv", index=False); print(test_table.to_string(), flush=True)

# Per-class report and confusion matrix for the best two
for name in [n for n in test_table["model"] if n != "Majority baseline"][:2] + ["TF-IDF + Logistic Regression"]:
    pred = classes[test_scores[name].argmax(1)]
    rep = classification_report(y[idx_test], pred, labels=classes, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.to_csv(OUT / f"per_class_{name.split(' ')[0].lower().replace('-', '')}.csv")
    cm = confusion_matrix(y[idx_test], pred, labels=classes)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(OUT / f"confusion_{name.split(' ')[0].lower().replace('-', '')}.csv")
np.save(OUT / "test_pred_best.npy", classes[test_scores[test_table.iloc[0]["model"]].argmax(1)])

(OUT / "tuning_summary.json").write_text(json.dumps(log, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else str(o)))
print("Next: python scripts/03b_final_model.py (learning curve, temporal shift, final model, OpenAlex check)")
