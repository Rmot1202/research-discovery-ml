# How the Research Discovery Network uses machine learning

This document explains, component by component, every machine-learning or data-science step that runs inside the
[Research Discovery Network](https://research-discovery-network.onrender.com/) (RDN). It is based on the site's source code
([github.com/Rmot1202/research-discovery-network](https://github.com/Rmot1202/research-discovery-network)). File paths below refer to that repository.

The site is a pipeline: **collect → clean → represent → organize → score → retrieve → generate**. Each step is listed with what it
does, the algorithm, its settings, where it lives, and what this project measured about it.

| # | Component | ML type | Algorithm | File | Evaluated here |
|---|---|---|---|---|---|
| 1 | Paper import and labels | data pipeline | arXiv API + OpenAlex API; OpenAlex subfields mapped to arXiv codes by rule | `backend/arxiv_import.py`, `backend/openalex_import.py` | data quality, out-of-domain check |
| 2 | Text representation | representation learning (pre-trained) | `BAAI/bge-small-en-v1.5` sentence embeddings (384-d) via fastembed, hashing fallback | `backend/analysis_pipeline.py` | TF-IDF stand-in, plus a local script for the stored vectors |
| 3 | Category placement | supervised classification | author labels from arXiv; **this project trains a classifier for it** | new: `scripts/03_classify.py` | yes, full study |
| 4 | Subtopics | unsupervised clustering | K-Means / MiniBatchKMeans, k = clamp(round(√(n/30)), 2, 10) | `backend/analysis_pipeline.py` | yes |
| 5 | Subtopic names | keyword extraction | class-based TF-IDF (c-TF-IDF), 1–2 grams, academic stop words | `backend/analysis_pipeline.py::label_clusters` | reproduced |
| 6 | Discovery Score | statistical scoring | log-normalised rarity of topic (40%), institution (30%), country (30%) | `backend/discovery_score.py` | documented |
| 7 | Research-gap scores | statistical scoring | scarcity, momentum, synthesis, isolation, concentration; Shannon entropy | `backend/research_gaps.py` | documented |
| 8 | "Ask the papers" chat | retrieval-augmented generation (RAG) | full-text top-40 → 0.5 lexical + 0.5 embedding re-rank → top 8 → LLM | `backend/paper_chat.py` | retrieval step evaluated |
| 9 | Summaries and affiliation extraction | LLM generation (zero-shot) | Qwen2.5 via Ollama or any OpenAI-compatible API, JSON output, temperature 0–0.2 | `backend/ai_service.py` | documented (0 summaries generated on the live site) |
| 10 | Assistant fine-tune kit | LoRA fine-tuning | Unsloth, Qwen2.5-1.5B-Instruct, rank 16, 2 epochs, lr 2e-4 | `training/` | documented (needs a GPU, no results claimed) |
| 11 | Earlier prototype | transfer learning | frozen BERT CLS vectors + logistic regression | `notebooks/arxiv_frozen_bert.ipynb` | baseline for comparison |

---

## 1. Data collection and labels

- **arXiv.** Papers come from the arXiv API with the author-chosen `primary_category` (for example `cs.CL`) and every
  cross-listed category. These labels are the ground truth for the supervised task.
- **OpenAlex.** In 2026 the site added 19,631 OpenAlex works. OpenAlex has no arXiv labels, so `SUBFIELD_TO_ARXIV` in
  `openalex_import.py` maps OpenAlex subfield IDs to arXiv codes by rule (for example 1702 "Artificial Intelligence" → `cs.AI`,
  1711 "Signal Processing" → `cs.IT`). These are **rule-made labels, not author labels**, so this project never trains on them.
  It uses them only as an out-of-domain check.
- **Daily update.** A GitHub Action (`update-papers.yml`) imported new papers into Neon PostgreSQL. It has been failing on database-quota
  errors since 12 Nov 2026, which explains why the collection stops where it does.

## 2. Text representation (embeddings)

`paper_text(title, abstract)` = `"{title}. {abstract[:1800]}"`. That text is embedded with **BAAI/bge-small-en-v1.5**, a
33-million-parameter BERT-style encoder trained contrastively for semantic search. It outputs 384-dimensional vectors.
Vectors are L2-normalised and stored as base64 float16 in `paper_embeddings`. If fastembed is not installed, a
512-dimensional feature-hashing embedder is used instead, so the pipeline never fails. At the time of writing, the live site had embedded
77,328 of 117,786 papers (65.7%).

Why embeddings: two papers about "neural machine translation" and "sequence-to-sequence translation models" share few
words but sit close together in embedding space. This is what makes the subtopics and the chat re-ranking semantic rather than literal.

## 3. Category placement (the supervised task this project adds)

On the site, a paper's place on the topic map is its arXiv primary category. That label is missing for anything that
does not come from arXiv, such as OpenAlex works, user-submitted ideas, or new sources. This project trains and evaluates a model that predicts
the category from text alone. See the [project report](Project_Report.md) and `scripts/03_classify.py`.

## 4. Subtopics (unsupervised clustering)

For each category, `regroup_category()` loads every embedded paper's vector and runs **K-Means** with:

- k = 1 if n < 12; otherwise k = min(10, max(2, round(√(n / 30))))
  (for example, 5,770 cs.CL papers give √192 ≈ 13.9, capped at 10; the live site shows 9 groups because fewer cs.CL papers were embedded when it last ran);
- `MiniBatchKMeans(n_init=3, batch_size=2048)` above 5,000 papers, otherwise `KMeans(n_init=4)`; `random_state=42`;
- each paper's distance to its centroid is stored (`paper_subtopics.distance`) so the most typical papers can be shown first.
  Papers imported later are assigned to the nearest existing centroid (`assign_new_papers`) without re-clustering.

The live site shows 253 subtopics across 40 categories. One category, cs.SY, falls back to keyword grouping.

## 5. Subtopic names (c-TF-IDF)

All documents in a group are concatenated, with the title counted twice plus the first 700 characters of the abstract. Words and word pairs are counted, and
each term is scored as term frequency in the group × log(1 + average words per group / term frequency across all groups).
That score favours terms common in one group and rare elsewhere. English and academic stop words ("propose", "results",
"framework", and others) are removed, a term is skipped if it is contained in a term already chosen, and the top 3 terms make the label
(for example "Language · Parsing · Word").

## 6. Discovery Score

For each paper, within its field, the score asks how rare its subtopic, institution and country are in this collection:
`factor = 100 × (ln max − ln count) / (ln max − ln min)`, combined as 40% topic, 30% institution and 30% geography. Missing factors are
dropped and the remaining weights rescaled. The log scale stops one dominant group from flattening everyone else. This
measures **representation in the collection, not quality or attention**. Only 32.1% of papers have a documented affiliation, so the
institution and geography factors are often missing.

## 7. Research-gap scores

For a topic or a free-text idea: scarcity, momentum gap (24-month growth), synthesis gap (surveys versus the expected survey rate), isolation
(share not cross-listed) and author concentration. They are weighted 30/20/20/15/15. A separate underrepresentation index uses
1 − normalised Shannon entropy of documented countries and institutions. Names are never used to guess affiliation.

## 8. "Ask the papers" (retrieval-augmented generation)

1. `extract_keywords()` removes stop words from the question and keeps up to 12 content words.
2. Postgres full-text search (FTS5 on SQLite) returns the top 40 candidates.
3. If embeddings are configured, each candidate's score becomes 0.5 × (lexical score / best lexical score) + 0.5 × cosine(question, paper).
4. The top 8 papers are put into the prompt as JSON, and the model must cite `[arXiv:ID]`.

The answer can only be as good as step 2. A paper missed there can never be cited. That is why this project measures
Recall@8 and Recall@40 (`scripts/05_retrieval.py`).

## 9. LLM summaries and affiliation extraction

`generate_research_analysis()` asks the LLM for a JSON object (summary, key contribution, application, relevance, topics,
methods, context) using only the title and abstract, with the instruction "Do not infer author identity, demographics, affiliation".
Affiliation extraction reads the first two PDF pages and must return an **exact verbatim evidence quote**, or nothing.
This is a guard against hallucinated institutions. The live site currently has 0 generated summaries, because the LLM host is not running.

## 10. LoRA fine-tune kit

`training/build_dataset.py` builds chat examples from the database with the app's exact prompt. The mix is summary 28%, search 27%,
compare 12%, authors 10%, refuse-to-infer-affiliation 8%, and paper-not-in-context 15%. `train_lora.py` fine-tunes
Qwen2.5-1.5B-Instruct in 4-bit with LoRA (rank 16, 2 epochs, lr 2e-4) on a free Colab T4. `eval.py` reports grounded rate, refusal
rate and invented-citation rate. The model learns **how to answer from retrieved papers**, not the papers themselves. This kit has
not been run for this project, and no results are claimed.

## 11. Earlier prototype: frozen BERT

`notebooks/arxiv_frozen_bert.ipynb` used frozen `bert-base` CLS vectors plus logistic regression on 217 recent papers from 3
categories (cs.CL, cs.CV, cs.CR). Test accuracy was 68.2% and macro-F1 0.686, against a 36.4% majority baseline. This project scales
that idea to 38 categories and about 97,000 papers.
