# Teaching a Machine to File Research: the ML Behind the Research Discovery Network

**CSCI 602 Advanced Artificial Intelligence · Final Project · Raven Mott · Fall 2026**

This project looks at the machine learning inside the [Research Discovery Network](https://research-discovery-network.onrender.com/) (RDN), a site I built that collects more than 117,000 computer science papers. It adds one new model and evaluates the parts the site already had.

- **New model:** a classifier that predicts a paper's arXiv field (38 classes) from its title and abstract. The site needs it for papers that arrive without a field, such as the 19,625 OpenAlex works.
- **Existing parts evaluated:** the site's k-means subtopics and the retrieval step behind its chat assistant.

| Deliverable | Where |
|---|---|
| Interactive story site, with speaker notes and a live demo | `site/`, published with GitHub Pages: https://rmot1202.github.io/research-discovery-ml/ |
| Notebook, Parts 1–5 | `notebooks/RDN_ML_Final_Project.ipynb` |
| Report | `docs/Project_Report.docx` (source `docs/Project_Report.md`) |
| Slides | `docs/RDN_ML_Slides.pptx` |
| Streamlit demo (extra credit) | https://research-discovery-ml.streamlit.app/ (source `streamlit_app.py`) |
| Trained model | `models/category_classifier.joblib` (scikit-learn Pipeline, raw text in) |
| How the site uses ML | `docs/HOW_THE_SITE_USES_ML.md` |
| AI use statement | `AI_USE_STATEMENT.md` |

## Problem

New computer science papers arrive faster than anyone can sort them. On arXiv the author picks a primary category. Other sources, such as OpenAlex journal records and user-typed research ideas, come with no arXiv category. The site currently assigns those papers with hand-written keyword rules.

- **Goal:** predict the primary category from the title and abstract.
- **Who benefits:** students and early-career researchers who browse the site to find a research area, and me as the site's maintainer.
- **Predicted outcome:** one of 38 arXiv CS categories, plus a probability for each, so the site can show the top 3 and flag low-confidence papers for review.

## Results

All models use the same stratified 70 / 15 / 15 split of 96,910 arXiv papers. Settings were chosen on validation, and test was scored once.

| Model (features) | Test accuracy | Test macro-F1 | Top-3 accuracy |
|---|---|---|---|
| Majority baseline | 0.111 | 0.005 | 0.223 |
| Decision tree (SVD-256) | 0.378 | 0.289 | 0.577 |
| Random forest, 100 trees (SVD-256) | 0.617 | 0.491 | 0.847 |
| Complement Naive Bayes (TF-IDF) | 0.675 | 0.530 | 0.895 |
| MLP neural network, 512 hidden units (SVD-256) | 0.662 | 0.563 | 0.888 |
| KNN, k = 15, cosine (TF-IDF) | 0.666 | 0.569 | 0.876 |
| Linear SVM, C = 1 (TF-IDF) | 0.698 | 0.604 | 0.900 |
| **Logistic regression, C = 16, balanced (TF-IDF)** | **0.700** | **0.628** | **0.918** |
| Final saved model (same settings, retrained on train + validation) | 0.702 | 0.632 | 0.919 |

Other findings:

- **Cross-listed labels.** The model's single guess is one of the author's listed categories 79% of the time.
- **Overfitting.** Training macro-F1 stays near 1.0 as the training set grows, while validation rises from 0.36 to 0.62. More data still helps.
- **Drift over time.** A model trained on 1991–2015 papers scores macro-F1 0.64 on held-out papers from those years, but 0.45 on 2026 papers.
- **OpenAlex.** The model agrees with the site's keyword rules on 39% of the 19,625 OpenAlex papers. Neither is ground truth.
- **Site subtopics.** From text alone, a paper's subtopic can be recovered 84% of the time, against 21% chance. This is leave-one-out nearest-centroid on the site's 8 example papers per subtopic, so it is optimistic.
- **Chat retrieval.** With a full title as the query, BM25 and the site's two-stage method find the paper in the top 8 about 95% of the time. With 3 keywords, that drops to about 71%.
- **Browser demo.** The site uses a compact 20,000-feature twin of the model: test accuracy 0.679, macro-F1 0.610. It matches scikit-learn's top prediction on 199 of 200 test papers.

Graphs are in `results/figures/`. Every number above comes from `results/` files written by the scripts.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data

The dataset is the RDN's own database, read through its public API. No other dataset is used, and no embeddings are recomputed. The raw data is not committed (56 MB). To download it:

```bash
python fetch_data.py          # all papers with abstracts -> data/rdn_papers.jsonl.gz (about 118k records)
```

Each record has an ID, title, abstract, publication date, primary category, all listed categories, source (arxiv or openalex), and affiliation fields when known.

## Run order

```bash
python scripts/01_prepare.py        # clean, deduplicate, data-quality report
python scripts/03_classify.py       # split, baselines, NB / SVM / logistic regression tuning, test metrics
python scripts/03b_final_model.py   # learning curve, temporal shift, final model -> models/, OpenAlex check
python scripts/03c_course_models.py # KNN, decision tree, random forest, MLP (syllabus weeks 5, 6, 9)
python scripts/04_cluster.py        # evaluate the site's subtopics; reproduce k-means; k scan
python scripts/05_retrieval.py      # known-item retrieval test for the chat's search step
python scripts/06_figures.py        # all graphs -> results/figures/
python scripts/07_export_web.py     # data + compact browser model for site/
node site/parity_test.js            # browser model vs scikit-learn
```

The notebook reads the saved results, so it opens quickly. To rebuild it, run `python notebooks/build_notebook.py`, then `jupyter nbconvert --execute --to notebook --inplace notebooks/RDN_ML_Final_Project.ipynb`.

The optional script `scripts/local_postgres_embeddings.py` runs the same classifier comparison on the site's **stored** bge embeddings. It needs `DATABASE_URL` pointing to your own copy of the RDN Postgres database. It is not part of the reported results.

## Streamlit app

Live: https://research-discovery-ml.streamlit.app/

To run it locally:

```bash
streamlit run streamlit_app.py
```

Paste a title and abstract, or upload a CSV with `title` and `abstract` columns. The app shows the top 5 fields with probabilities, the words that drove the prediction, and related papers from the live site.

## Interactive story site

To view it locally, run `python -m http.server -d site 8000` and open http://localhost:8000. Use the arrow keys to move slide by slide and press **N** for speaker notes.

The "Try it" section runs the model in the browser. It also calls the live RDN API for subtopics, related papers and the research-gap score. If the API blocks the request or is asleep, the section falls back to a saved snapshot.

For live calls from GitHub Pages to work, the RDN service on Render needs this environment variable:

```
CORS_ORIGINS=https://rmot1202.github.io
```

## Responsible AI

- **Label noise:** the label is one category chosen by the author.
- **Collection bias:** the training data is English arXiv papers only, and its time coverage depends on when papers were imported.
- **Small fields:** these score lower, even with balanced class weights.
- **Drift:** topics change over time, so the model needs retraining.
- **Privacy:** the model does not use author names or affiliations.

The report covers each point.

## AI use

The code, notebook, site, report and slides were drafted with Perplexity Computer, an AI agent, at my direction. Every file carries a header comment saying so. See `AI_USE_STATEMENT.md`.
