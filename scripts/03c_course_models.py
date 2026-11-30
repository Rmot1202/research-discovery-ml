"""Extra comparison models that match the CSCI 602 syllabus (run after scripts/03_classify.py).

Week 5 K-nearest neighbours, week 6 decision tree and random forest, week 9 a small neural network (MLP).
Same split and TF-IDF features as the main models. Trees and the MLP cannot use 200,000 sparse columns
efficiently, so they get a 256-dimension truncated SVD of the TF-IDF matrix (latent semantic analysis),
fitted on the training split only. Settings are chosen on validation; the best of each family is scored on test.

AI-use note: drafted with an AI assistant (Perplexity Computer) at the author's request; settings and
interpretation reviewed and run by the author.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdn_ml.common import RANDOM_STATE, RESULTS, load_clean
from rdn_ml.models import metrics, tfidf

OUT = RESULTS / "classification"
df = load_clean()
sp = np.load(OUT / "split_indices.npz"); tr, va, te = sp["train"], sp["val"], sp["test"]
y, cats = df["primary_category"].values, df["categories"].values

t0 = time.time()
vec = tfidf().fit(df.loc[tr, "text"])
Xtr, Xva, Xte = (vec.transform(df.loc[i, "text"]) for i in (tr, va, te))
svd = TruncatedSVD(256, random_state=RANDOM_STATE).fit(Xtr)
sc = StandardScaler().fit(svd.transform(Xtr))
Ztr, Zva, Zte = (sc.transform(svd.transform(X)).astype(np.float32) for X in (Xtr, Xva, Xte))
print(f"features ready in {time.time() - t0:.0f}s; SVD keeps {svd.explained_variance_ratio_.sum():.1%} of TF-IDF variance", flush=True)

grid = {
    "KNN (cosine, TF-IDF)": [({"n_neighbors": k}, lambda k=k: KNeighborsClassifier(n_neighbors=k, metric="cosine", algorithm="brute", weights="distance", n_jobs=-1), "tfidf") for k in (5, 15, 35)],
    "Decision tree (SVD-256)": [({"max_depth": d}, lambda d=d: DecisionTreeClassifier(max_depth=d, min_samples_leaf=5, class_weight="balanced", random_state=RANDOM_STATE), "svd") for d in (15, 30)],
    "Random forest (SVD-256)": [({"n_estimators": 100, "min_samples_leaf": l}, lambda l=l: RandomForestClassifier(n_estimators=100, min_samples_leaf=l, max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE), "svd") for l in (1, 3)],
    "Neural network MLP (SVD-256)": [({"hidden": h, "alpha": a}, lambda h=h, a=a: MLPClassifier(hidden_layer_sizes=(h,), alpha=a, early_stopping=True, max_iter=60, random_state=RANDOM_STATE), "svd") for h, a in ((256, 1e-4), (512, 1e-3))],
}
feats = {"tfidf": (Xtr, Xva, Xte), "svd": (Ztr, Zva, Zte)}
rows, tests, curves = [], [], {}
for fam, opts in grid.items():
    best = None
    for params, make, f in opts:
        A, B, _ = feats[f]; t = time.time(); m = make().fit(A, y[tr]); fit_s = time.time() - t
        sub = np.random.default_rng(0).choice(len(tr), 8000, replace=False)   # training score on a sample (KNN would trivially be 1.0)
        mtr, _ = metrics(y[tr][sub], m.predict_proba(A[sub]), m.classes_)
        mva, _ = metrics(y[va], m.predict_proba(B), m.classes_, cats[va])
        rows.append({"model": fam, "param": json.dumps(params), "fit_seconds": round(fit_s, 1), "train_accuracy": mtr["accuracy"], "train_macro_f1": mtr["macro_f1"],
                     "val_accuracy": mva["accuracy"], "val_macro_f1": mva["macro_f1"], "val_top3": mva["top3_accuracy"]})
        print(rows[-1], flush=True)
        if best is None or mva["macro_f1"] > best[0]:
            best = (mva["macro_f1"], params, m, f)
        if fam.startswith("Neural"):
            curves[json.dumps(params)] = {"loss": [round(float(v), 4) for v in m.loss_curve_], "val_score": [round(float(v), 4) for v in m.validation_scores_]}
    _, params, m, f = best
    mte, _ = metrics(y[te], m.predict_proba(feats[f][2]), m.classes_, cats[te])
    tests.append({"model": fam, "selected_setting": json.dumps(params), **mte}); print("TEST", tests[-1], flush=True)

pd.DataFrame(rows).to_csv(OUT / "tuning_experiments_course_models.csv", index=False)
pd.DataFrame(tests).to_csv(OUT / "test_metrics_course_models.csv", index=False)
(OUT / "mlp_loss_curves.json").write_text(json.dumps(curves))
(OUT / "course_models_summary.json").write_text(json.dumps({"svd_components": 256, "svd_explained_variance": round(float(svd.explained_variance_ratio_.sum()), 4), "test": tests}, indent=2))
print("done in", round(time.time() - t0), "s")
