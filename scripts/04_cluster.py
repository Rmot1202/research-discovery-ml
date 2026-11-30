# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Unsupervised task: evaluate the RDN subtopic grouping (K-Means + class-based TF-IDF labels).

The live site groups each arXiv category with K-Means on L2-normalised bge-small embeddings,
k = clamp(round(sqrt(n / 30)), 2, 10), MiniBatchKMeans above 5,000 papers, random_state 42.
Re-embedding was ruled out for this project, so this script:

A. Evaluates the site's *actual* groups using the 8 example papers the public API returns for
   each of its subtopics (results/clustering/live_site_subtopics.json, 2,024 papers):
   - leave-one-out nearest-centroid accuracy on TF-IDF text vectors (do groups make sense from words?)
   - cosine silhouette of those groups in TF-IDF space, vs. random groups of the same sizes.
B. Re-runs the site's exact algorithm (same k rule, same K-Means settings, same c-TF-IDF labeller)
   on TF-IDF + SVD(100) vectors as a stand-in representation, to study:
   - the choice of k (silhouette and agreement with secondary arXiv categories across k)
   - seed stability (adjusted Rand index across random seeds)
   - external validity: NMI between groups and authors' secondary cross-list categories vs. random.
C. Measures how similar the reproduced groups are to the site's groups on the 2,024 example papers.

To run part B on the site's own stored embeddings instead, see scripts/local_postgres_embeddings.py.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdn_ml.common import ACADEMIC_STOP_WORDS, RESULTS, load_clean, normalize_title

OUT = RESULTS / "clustering"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)


def site_k(n):
    return 1 if n < 12 else int(min(10, max(2, round(math.sqrt(n / 30)))))


def kmeans(X, k, seed=42):
    model = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=2048) if len(X) > 5000 \
        else KMeans(n_clusters=k, random_state=seed, n_init=4)
    return model.fit_predict(X)


def normalize(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def ctfidf_terms(docs, labels, k, top=6):
    """Same class-based TF-IDF labeller as backend/analysis_pipeline.py::label_clusters."""
    joined = [" ".join(docs[i] for i in np.flatnonzero(labels == c)) for c in range(k)]
    vec = CountVectorizer(stop_words=sorted(ENGLISH_STOP_WORDS | ACADEMIC_STOP_WORDS), ngram_range=(1, 2),
                          max_features=40000, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b")
    counts = vec.fit_transform(joined).toarray().astype(np.float32)
    terms = vec.get_feature_names_out()
    tf = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    idf = np.log1p((counts.sum() / k) / np.maximum(counts.sum(0), 1))
    out = []
    for c in range(k):
        chosen = []
        for j in np.argsort(-(tf[c] * idf)):
            t = str(terms[j])
            if any(t in e.split() or e in t.split() for e in chosen):
                continue
            chosen.append(t)
            if len(chosen) == top:
                break
        out.append(chosen)
    return out


def secondary(cats, primary):
    rest = [c for c in cats if c != primary and c.startswith("cs.")]
    return rest[0] if rest else None


df = load_clean()
live = json.load(open(OUT / "live_site_subtopics.json"))
id_to_row = {a: i for i, a in enumerate(df["arxiv_id"])}
title_to_row = {t: i for i, t in enumerate(df["title"].map(normalize_title))}

# ------------------------------------------------------------------ A. the site's actual groups
rows_a, ex_rows = [], []
for cat, info in live.items():
    clusters = info.get("clusters", [])
    if len(clusters) < 2:
        continue
    members, labs = [], []
    for c_i, cl in enumerate(clusters):
        for p in cl.get("papers", []):
            r = id_to_row.get(p["arxiv_id"], title_to_row.get(normalize_title(p.get("title", ""))))
            if r is not None:
                members.append(r); labs.append(c_i)
                ex_rows.append({"category": cat, "site_cluster": cl["id"], "site_label": cl["label"], "row": r})
    labs = np.array(labs)
    if len(members) < 12:
        continue
    tfv = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1)
    X = normalize(tfv.fit_transform(df.loc[members, "text"]).toarray())
    # leave-one-out nearest centroid
    correct = 0
    for i in range(len(members)):
        mask = np.ones(len(members), bool); mask[i] = False
        cents = np.vstack([X[mask & (labs == c)].mean(0) for c in range(len(clusters))])
        correct += int(np.argmax(cents @ X[i]) == labs[i])
    rand_sil = np.mean([silhouette_score(X, rng.permutation(labs), metric="cosine") for _ in range(20)])
    rows_a.append({"category": cat, "site_subtopics": len(clusters), "example_papers": len(members),
                   "loo_nearest_centroid_accuracy": round(correct / len(members), 4), "chance_accuracy": round(1 / len(clusters), 4),
                   "silhouette_site_groups_tfidf": round(float(silhouette_score(X, labs, metric="cosine")), 4),
                   "silhouette_random_groups_tfidf": round(float(rand_sil), 4)})
site_eval = pd.DataFrame(rows_a); site_eval.to_csv(OUT / "site_groups_eval.csv", index=False)
examples = pd.DataFrame(ex_rows)
print(site_eval.describe().round(3).to_string(), flush=True)

# ------------------------------------------------------------------ B + C. reproduce the algorithm on TF-IDF + SVD
summary, k_scan, labels_rows = [], [], []
for cat, n in df["primary_category"].value_counts().items():
    if n < 12:
        continue
    idx = df.index[df["primary_category"] == cat].values
    k = site_k(n)
    tfv = TfidfVectorizer(stop_words="english", min_df=3, max_df=0.5, sublinear_tf=True, max_features=50000)
    T = tfv.fit_transform(df.loc[idx, "text"])
    Z = normalize(TruncatedSVD(min(100, T.shape[1] - 1), random_state=42).fit_transform(T))
    lab = kmeans(Z, k)
    sample = rng.choice(len(idx), size=min(3000, len(idx)), replace=False)
    sec = np.array([secondary(c, cat) for c in df.loc[idx, "categories"]], dtype=object)
    has = np.array([s is not None for s in sec])
    row = {"category": cat, "papers": int(n), "site_k": k,
           "silhouette": round(float(silhouette_score(Z[sample], lab[sample], metric="cosine")), 4),
           "papers_with_secondary_category": int(has.sum()),
           "largest_group_share": round(float(np.bincount(lab).max() / len(lab)), 4)}
    if has.sum() >= 50:
        rand = rng.integers(0, k, size=len(idx))
        row.update({"nmi_secondary": round(normalized_mutual_info_score(sec[has], lab[has]), 4),
                    "nmi_secondary_random": round(normalized_mutual_info_score(sec[has], rand[has]), 4)})
    row["seed_stability_ari"] = round(float(np.mean([adjusted_rand_score(lab, kmeans(Z, k, s)) for s in (1, 2, 3)])), 4)
    # C. agreement with the site's groups on its example papers
    ex = examples[examples["category"] == cat]
    pos = {r: i for i, r in enumerate(idx)}
    ex = ex[ex["row"].isin(pos)]
    if len(ex) >= 12:
        row["ari_vs_site_examples"] = round(adjusted_rand_score(ex["site_cluster"], lab[[pos[r] for r in ex["row"]]]), 4)
    docs = [f"{t} {t} {a[:700]}" for t, a in zip(df.loc[idx, "title"], df.loc[idx, "abstract"])]
    for c, terms in enumerate(ctfidf_terms(docs, lab, k)):
        labels_rows.append({"category": cat, "cluster": c, "size": int((lab == c).sum()),
                            "label": " · ".join(t[:1].upper() + t[1:] for t in terms[:3]), "terms": ", ".join(terms)})
    if n >= 2500:
        for kk in [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]:
            lk = kmeans(Z, kk)
            k_scan.append({"category": cat, "k": kk, "site_k": k,
                           "silhouette": round(float(silhouette_score(Z[sample], lk[sample], metric="cosine")), 4),
                           "nmi_secondary": round(normalized_mutual_info_score(sec[has], lk[has]), 4)})
    summary.append(row); print(row, flush=True)

s = pd.DataFrame(summary); s.to_csv(OUT / "reproduction_summary.csv", index=False)
pd.DataFrame(k_scan).to_csv(OUT / "k_scan.csv", index=False)
pd.DataFrame(labels_rows).to_csv(OUT / "reproduced_subtopic_labels.csv", index=False)
agg = {
    "A_site_groups": {"categories": int(len(site_eval)), "example_papers": int(site_eval["example_papers"].sum()),
                      "mean_loo_accuracy": float(site_eval["loo_nearest_centroid_accuracy"].mean()),
                      "mean_chance_accuracy": float(site_eval["chance_accuracy"].mean()),
                      "mean_silhouette_site": float(site_eval["silhouette_site_groups_tfidf"].mean()),
                      "mean_silhouette_random": float(site_eval["silhouette_random_groups_tfidf"].mean())},
    "B_reproduction_tfidf_svd": {"categories": int(len(s)), "subtopics": int(s["site_k"].sum()),
                                 "median_silhouette": float(s["silhouette"].median()),
                                 "mean_nmi_secondary": float(s["nmi_secondary"].mean()),
                                 "mean_nmi_secondary_random": float(s["nmi_secondary_random"].mean()),
                                 "mean_seed_stability_ari": float(s["seed_stability_ari"].mean())},
    "C_mean_ari_vs_site_examples": float(s["ari_vs_site_examples"].mean()),
}
(OUT / "summary.json").write_text(json.dumps(agg, indent=2)); print(json.dumps(agg, indent=2))
