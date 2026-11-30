# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Retrieval task behind the RDN "Ask the papers" chat (retrieval-augmented generation).

The site's chat (backend/paper_chat.py) extracts keywords from the question, pulls the top 40
full-text matches from Postgres, optionally re-ranks them with embeddings, and gives the top 8
papers to the language model. The quality of the answer is capped by this retrieval step.

Experiment: a known-item search. For 2,000 random papers, the *title* is the query and the
paper's *abstract* (title removed) must be found among a 20,000-abstract corpus.
Compares keyword methods: Boolean any-word match ranked by matched-term count (roughly the
SQL LIKE fallback), TF-IDF cosine, and BM25 (close to Postgres full-text ranking).
Metrics: Recall@1/8/40 (8 = what the LLM sees, 40 = the re-ranking pool) and MRR.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdn_ml.common import RESULTS, load_clean

OUT = RESULTS / "retrieval"; OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
df = load_clean()
corpus_idx = np.sort(rng.choice(len(df), size=20000, replace=False))
query_pos = rng.choice(len(corpus_idx), size=2000, replace=False)
abstracts = df.loc[corpus_idx, "abstract"].str[:1800].tolist()
titles = df.loc[corpus_idx[query_pos], "title"].tolist()
tok = lambda s: [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in ENGLISH_STOP_WORDS and len(w) > 2]
# Two query styles: the full title, and a short 3-keyword query (closer to a typed chat question,
# where the site's extract_keywords() keeps only content words).
qrng = np.random.default_rng(7)
short = [" ".join(qrng.permutation(tok(t))[:3]) if tok(t) else t for t in titles]


def evaluate(score_fn, name):
    ranks = []
    for q, target in zip(queries, query_pos):
        s = score_fn(q)
        # 1-based expected rank of the right abstract; ties are split evenly (no credit for lucky ties)
        ranks.append(int((s > s[target]).sum()) + 1 + (int((s == s[target]).sum()) - 1) / 2)
    r = np.array(ranks)
    return {"method": name, "recall@1": round(float((r < 1.5).mean()), 4), "recall@8": round(float((r <= 8).mean()), 4),
            "recall@40": round(float((r <= 40).mean()), 4), "mrr": round(float((1 / r).mean()), 4), "median_rank": float(np.median(r))}, r


rows = []
for qname, queries in [("full title", titles), ("3 title keywords", short)]:
  rows_q = []
  # 1. Boolean keyword overlap: number of distinct query words found in the abstract
  cv = CountVectorizer(tokenizer=tok, lowercase=False, binary=True, token_pattern=None)
  B = cv.fit_transform(abstracts)
  row, _ = evaluate(lambda q: np.asarray(B @ cv.transform([q]).T.toarray()).ravel(), "Keyword overlap (LIKE-style)"); row["query"] = qname; rows.append(row); print(row, flush=True)
  # 2. TF-IDF cosine
  tv = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2), min_df=2)
  T = tv.fit_transform(abstracts)
  row, _ = evaluate(lambda q: (T @ tv.transform([q]).T).toarray().ravel(), "TF-IDF cosine (1-2 grams)"); row["query"] = qname; rows.append(row); print(row, flush=True)
  # 3. BM25
  bm = BM25Okapi([tok(a) for a in abstracts])
  row, r_q = evaluate(lambda q: bm.get_scores(tok(q)), "BM25 (k1=1.5, b=0.75)"); row["query"] = qname; rows.append(row); print(row, flush=True)
  if qname == "full title":
      r_bm, q_full = r_q, queries
  # 4. Site-shaped two-stage search: top 40 lexical candidates, then score = 0.5 * lexical / max lexical
  #    + 0.5 * vector similarity (paper_chat.py). The site uses bge embeddings for the second stage;
  #    TF-IDF cosine stands in here because re-embedding was out of scope.
  def hybrid(q):
      s = bm.get_scores(tok(q)); top = np.argsort(-s)[:40]
      lex = s[top] / (s[top].max() or 1.0)
      sem = (T[top] @ tv.transform([q]).T).toarray().ravel()
      out = np.full(len(s), -1.0); out[top] = 0.5 * lex + 0.5 * sem
      return out
  row, _ = evaluate(hybrid, "Two-stage: BM25 top-40, 0.5 lexical + 0.5 vector"); row["query"] = qname; rows.append(row); print(row, flush=True)

res = pd.DataFrame(rows); res.to_csv(OUT / "retrieval_metrics.csv", index=False)
qlen = np.array([len(tok(q)) for q in q_full])
by_len = pd.DataFrame({"query_terms": np.clip(qlen, 1, 12), "found_in_top8": r_bm <= 8}).groupby("query_terms")["found_in_top8"].agg(["mean", "size"]).reset_index()
by_len.to_csv(OUT / "bm25_recall_by_query_length.csv", index=False)
(OUT / "summary.json").write_text(json.dumps({"corpus": 20000, "queries": 2000, "results": rows}, indent=2))
print(res.to_string())
