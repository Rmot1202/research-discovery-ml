# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Model helpers shared by the training scripts and the notebook."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score


def tfidf():
    return TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, max_df=0.5,
                           max_features=200_000, sublinear_tf=True, dtype=np.float32)


def scores_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    return clf.decision_function(X)


def metrics(y_true, scores, classes, cats=None):
    pred = classes[scores.argmax(1)]
    top3 = np.argsort(-scores, axis=1)[:, :3]
    cls_index = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_index[c] for c in y_true])
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "macro_f1": f1_score(y_true, pred, average="macro"),
        "weighted_f1": f1_score(y_true, pred, average="weighted"),
        "top3_accuracy": float(np.mean([y in row for y, row in zip(y_idx, top3)])),
    }
    if cats is not None:  # prediction is one of the paper's (cross-listed) categories
        out["any_listed_category_accuracy"] = float(np.mean([p in c for p, c in zip(pred, cats)]))
    return {k: round(float(v), 4) for k, v in out.items()}, pred
