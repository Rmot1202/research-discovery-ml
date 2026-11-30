# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""OPTIONAL - run on your own machine against the RDN Postgres database (nothing is re-embedded).

Reads the bge-small vectors the site already stored in `paper_embeddings` (base64 float16,
see backend/analysis_pipeline.py::encode_vector) and the stored `paper_subtopics` groups, then
reports for every category:
  * cosine silhouette of the site's real K-Means groups in the site's real embedding space
  * NMI between the groups and the authors' secondary cross-list categories (vs. random groups)
  * held-out accuracy / macro-F1 of logistic regression on the stored embeddings (category task)

Usage:
    pip install psycopg2-binary
    export DATABASE_URL=postgresql://user:password@localhost:5432/rdn
    python scripts/local_postgres_embeddings.py
Writes results/local_embeddings/*.csv
"""
import base64
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "local_embeddings"; OUT.mkdir(parents=True, exist_ok=True)
conn = psycopg2.connect(os.environ["DATABASE_URL"])
q = """
SELECT p.arxiv_id, p.primary_category, p.categories, p.source, e.vector, s.cluster_id
FROM papers p
JOIN paper_embeddings e ON e.arxiv_id = p.arxiv_id
LEFT JOIN paper_subtopics s ON s.arxiv_id = p.arxiv_id
"""
df = pd.read_sql(q, conn)
print(f"{len(df):,} embedded papers")
X = np.vstack([np.frombuffer(base64.b64decode(v), dtype=np.float16) for v in df["vector"]]).astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12


def cats(value):
    if isinstance(value, list):
        return value
    try:
        return json.loads(value)
    except Exception:
        return []


rng = np.random.default_rng(42)
rows = []
for cat, g in df[df["cluster_id"].notna()].groupby("primary_category"):
    if g["cluster_id"].nunique() < 2 or len(g) < 50:
        continue
    idx = g.index.values; lab = g["cluster_id"].astype(int).values
    s = rng.choice(len(idx), size=min(3000, len(idx)), replace=False)
    sec = np.array([next((c for c in cats(v) if c != cat), None) for v in g["categories"]], dtype=object)
    has = np.array([x is not None for x in sec])
    rows.append({"category": cat, "papers": len(idx), "k": int(g["cluster_id"].nunique()),
                 "silhouette_site_groups": silhouette_score(X[idx][s], lab[s], metric="cosine"),
                 "nmi_secondary": normalized_mutual_info_score(sec[has], lab[has]) if has.sum() > 20 else np.nan,
                 "nmi_secondary_random": normalized_mutual_info_score(sec[has], rng.permutation(lab)[has]) if has.sum() > 20 else np.nan})
pd.DataFrame(rows).to_csv(OUT / "site_groups_in_embedding_space.csv", index=False)
print(pd.DataFrame(rows).describe().round(3))

arx = df[df["source"] == "arxiv"]
keep = arx["primary_category"].value_counts()
arx = arx[arx["primary_category"].isin(keep[keep >= 300].index)]
tr, te = train_test_split(arx.index.values, test_size=0.15, stratify=arx["primary_category"], random_state=42)
clf = LogisticRegression(C=10, max_iter=1000).fit(X[tr], df.loc[tr, "primary_category"])
pred = clf.predict(X[te])
res = {"accuracy": accuracy_score(df.loc[te, "primary_category"], pred), "macro_f1": f1_score(df.loc[te, "primary_category"], pred, average="macro")}
pd.DataFrame([res]).to_csv(OUT / "embedding_classifier.csv", index=False)
print(res)
