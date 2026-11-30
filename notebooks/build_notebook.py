# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Builds notebooks/RDN_ML_Final_Project.ipynb (run, then execute with nbconvert)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Solving a Real-World Problem with Machine Learning
## Organizing computer-science research automatically: the ML behind the Research Discovery Network

**Raven Mott, Advanced AI final project**

This notebook documents and evaluates the machine learning inside the
[Research Discovery Network](https://research-discovery-network.onrender.com/) (RDN), a website I built that organizes
about 117,000 computer-science papers into topics, subtopics and "under-researched" signals, and answers questions about them.

The full write-up is in `docs/Project_Report.docx`. A component-by-component explanation of every ML step in the site is in
`docs/HOW_THE_SITE_USES_ML.md`. The heavy steps run as scripts (`scripts/01`–`06`). This notebook loads their saved outputs,
so it runs in seconds.

| Part | What is shown here |
|---|---|
| 1 Problem | what is predicted, for whom, why ML |
| 2 Data | source, features and target, missing values, duplicates, EDA |
| 3 Models | split, baseline, 3 algorithms, parameter experiments, saved model |
| 4 Evaluation | metrics, comparison, over/underfitting, where it fails, shift, bias |
| 5 Demo | predictions on new text (and the Streamlit app) |
| + | evaluation of the site's unsupervised subtopics and of its chat retrieval |
""")

md("""
## Part 1: Problem definition

**Problem.** Students and new researchers cannot read 100,000+ papers to find out what a field contains, how it splits into
subtopics, or where little work exists. The RDN organizes papers on a map by arXiv category, then by subtopic. A paper's
category is only known when an author files it on arXiv. Papers from other sources (19,625 OpenAlex works here),
user-submitted research ideas, or future sources have **no author label**. Today the site maps OpenAlex papers with a
hand-written rule table, which is a guess.

**Who benefits.** Students choosing a research topic, advisors, librarians, and the site itself (placing every new paper automatically).

**How ML helps.** The words of a title and abstract carry strong signals of the field, for example *"ciphertext"* for cs.CR or *"parsing"* for cs.CL.
A supervised text classifier learns those signals from about 97,000 author-labelled arXiv papers and applies them to unlabelled text.

**What is predicted.** *Given a paper's title and abstract, predict its arXiv primary category (38 classes) and give the 3
most likely categories with probabilities.* Two more ML parts of the site are evaluated as supporting studies:
the **unsupervised subtopic clustering** and the **retrieval step of the RAG chat**.
""")

code("""
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
from rdn_ml.common import CATEGORY_LABELS, load_clean
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
pd.set_option("display.max_colwidth", 80)
show = lambda name, w=900: display(Image(filename=str(FIG / name), width=w))
""")

md("""
## Part 2: Data understanding and preparation

**Source.** The RDN production database (Neon PostgreSQL), read through the site's public API
(`https://research-discovery-network.onrender.com/api/papers`) with `fetch_data.py`. Nothing was re-embedded and no outside
dataset was added. Papers originally come from the **arXiv API** (author-chosen categories) and the **OpenAlex API**.

**Features.** `title` and `abstract` (text), combined exactly the way the site embeds them: `title + ". " + abstract[:1800]`.
**Target.** `primary_category` (arXiv code such as `cs.LG`). The other columns (date, source, cross-listed categories,
institution, country) are used for analysis and bias checks, not as model inputs.
""")

code("""
quality = json.loads((RES / "data_quality.json").read_text())
pd.Series(quality, name="value").to_frame()
""")

md("""
**Cleaning steps** (`rdn_ml/common.py::clean`):
1. Text placeholders such as `"None"` become real missing values. No title, date or category was missing, but **institution and country are missing for about 70% of papers**.
2. **Duplicates:** no repeated IDs, but **530 papers appear twice** (once from arXiv, once from OpenAlex). The arXiv copy is kept because its label is author-chosen.
3. **467 records with abstracts under 20 words** are removed, since there is not enough text to classify.
4. For the classifier: **arXiv papers only** (true labels) and categories with **at least 300 papers** (38 of 40). cs.OS (196) and cs.GL (56) are too rare to learn and to test fairly.
5. Text is turned into features **inside the training split only** (TF-IDF is fitted on training papers), so no information from the test papers leaks into training.
""")

code("""
df = load_clean()
arx = df[df.source == "arxiv"]
print(f"clean papers: {len(df):,}   arXiv: {len(arx):,}   OpenAlex: {(df.source=='openalex').sum():,}")
missing = df[["title","abstract","published_at","primary_category","institution","country","openalex_topic"]].isna().mean().mul(100).round(1)
display(missing.rename("% missing").to_frame())
display(df["abstract_words"].describe().round(1).to_frame("abstract words"))
display(arx["primary_category"].value_counts().describe().round(0).to_frame("papers per category"))
print(f"arXiv papers listed in 2+ categories: {(arx.n_categories >= 2).mean():.1%}")
""")

md("### Exploratory analysis")
code('show("eda_papers_per_year.png")')
md("""
**Why the data looks like this.** The archive is not a steady stream. There was a backfill of the oldest arXiv CS papers (1991 to mid-2015,
peaking in 2014), almost nothing from 2016 to 2025, then a large 2026 import from arXiv and OpenAlex. A model trained on a random
split mostly learns 1990s–2014 vocabulary, so I test separately whether it still works on 2026 papers (Part 4).
""")
code('show("eda_class_balance.png", 850)')
md("""
**Class imbalance.** Information Theory (cs.IT), AI and ML dominate, while some categories have only a few hundred papers. A majority-class guess
would be right only about 11% of the time, but accuracy alone would hide failure on small classes. That is why **macro-F1**
(every category counts equally) is the main metric, and why I test `class_weight="balanced"`.
""")
code('show("eda_text_and_labels.png")')
md("""
Abstracts are long enough for a bag-of-words model (median about 150 words). **Most arXiv papers are listed in more than one
category.** The "true" label is the author's *primary* choice among several valid ones, so some errors are not really
errors. I therefore also report top-3 accuracy and "prediction is one of the paper's listed categories".
""")

md("""
## Part 3: Model development

**Split.** arXiv papers in the 38 kept categories, **stratified 70 / 15 / 15** into train / validation / test (random_state 42).
Settings are chosen on **validation**, and the **test** split is used once at the end.

**Features.** TF-IDF on single words and word pairs, English stop words removed, `min_df=3`, `max_df=0.5`, sublinear TF, top 200,000 terms.

| Model | Why this algorithm |
|---|---|
| Majority-class baseline | the score to beat; shows what imbalance alone gives |
| Complement Naive Bayes | the classic fast text baseline, designed for imbalanced classes |
| Linear SVM | strong on high-dimensional sparse text, a margin-based classifier |
| Multinomial logistic regression | similar accuracy plus **calibrated probabilities** (needed for top-3 and confidence) and readable per-word weights (needed to explain predictions) |

(The site's own embedding model was not re-run, by design. `scripts/local_postgres_embeddings.py` runs the same
comparison on the vectors already stored in the site's database.)
""")
code("""
exp = pd.read_csv(RES / "classification" / "tuning_experiments.csv")
exp[["model","param","fit_seconds","train_macro_f1","val_accuracy","val_macro_f1","val_top3"]]
""")
code('show("tuning_train_vs_validation.png")')
md("""
**Parameter experiments.**
- Naive Bayes is best with light smoothing (alpha 0.1).
- For the SVM and logistic regression, weaker regularisation (larger C) pushes training F1 to about 1.0 while validation F1 barely
  moves. This is the signature of **overfitting a 200,000-feature vocabulary**.
- **Balanced class weights** gave the best validation macro-F1 (0.623) without losing accuracy, because they make the model pay
  attention to small categories.
- **Selected: logistic regression, C=16, class_weight="balanced".**
- The final model is refit on train + validation and saved as `models/category_classifier.joblib`, a scikit-learn Pipeline that
  takes raw text.
""")

md("""
### Course algorithms: KNN, decision tree, random forest, neural network

To cover the classifiers from the CSCI 602 syllabus (weeks 5, 6 and 9), `scripts/03c_course_models.py` trains them on the **same split**:
- **K-nearest neighbours** (cosine distance, distance-weighted) on the TF-IDF vectors; k ∈ {5, 15, 35}.
- **Decision tree**, **random forest** and a one-hidden-layer **MLP neural network** on a 256-dimension truncated SVD of TF-IDF
  (latent semantic analysis), fitted on the training split only, because trees and the MLP handle 200,000 sparse columns poorly.

Each family is tuned on validation; the best setting is scored once on test.
""")
code("""
pd.read_csv(RES / "classification" / "tuning_experiments_course_models.csv")
""")
code("""
pd.read_csv(RES / "classification" / "test_metrics_course_models.csv")
""")
code('show("course_models.png")')
md("""
**Reading the course-model results.**
- None of the course algorithms beat logistic regression on macro-F1. For sparse text, a linear model over many word
  features is hard to beat.
- KNN only compares a paper with its neighbours, so it is sensitive to which classes dominate the neighbourhood.
- A single decision tree overfits and can only use a few hundred splits. The random forest averages many trees and does better.
- The MLP's loss curve (right panel) shows training loss still falling while validation accuracy peaks by epoch 4 to 7 and
  then declines: the network starts to overfit. Early stopping ends training 10 epochs after the peak and keeps the best
  weights, which is how a neural network is kept from overfitting.
""")

md("## Part 4: Evaluation and interpretation")
code("""
test = pd.read_csv(RES / "classification" / "test_metrics.csv")
test
""")
code('show("model_comparison_test.png")')
code("""
s = json.loads((RES / "classification" / "summary.json").read_text())
pd.Series(s["final_model"]["test_metrics"], name="final saved model on the test split").to_frame()
""")
md("""
**What the numbers mean.**
- The final model puts a paper in its exact author-chosen category about 70% of the time across 38 choices, against 11% for the baseline.
- The right category is in its **top 3 about 92% of the time**.
- About 79% of the time its single guess is one of the categories the author listed.
- For the site, top-3 suggestions with a confidence score are a good, usable answer. A single forced label is not.
""")
code('show("learning_curve.png", 750)')
md("""
**Overfitting or underfitting?**
- Training F1 stays near 1.0 at every data size, while validation F1 rises from about 0.36 to about 0.62. The model is **high-variance**: it
  memorises the training papers, so the gap is overfitting.
- Validation keeps climbing with more data. **More labelled papers (especially recent ones and rare categories) would help
  more than a more complex model.**
- It is not underfitting: it can separate the training data perfectly.
""")
code('show("per_class_f1.png", 850)')
code('show("confusion_matrix.png", 750)')
code("""
pc = pd.read_csv(RES / "classification" / "per_class_tfidf.csv", index_col=0)
pc = pc[pc.index.str.startswith("cs.")].sort_values("f1-score")
cm = pd.read_csv(RES / "classification" / "confusion_tfidf.csv", index_col=0)
pairs = cm.stack().reset_index()
pairs.columns = ["true", "predicted as", "test papers"]
pairs = pairs[pairs["true"] != pairs["predicted as"]].sort_values("test papers", ascending=False).head(8)  # off-diagonal = errors
display(pc.head(6)[["precision","recall","f1-score","support"]].round(2))
display(pc.tail(6)[["precision","recall","f1-score","support"]].round(2))
pairs
""")
md("""
**Where it does well and poorly.**
- Categories with a distinct vocabulary (Information Theory, Cryptography, Computer Vision, Robotics, Logic) score high.
- The weakest are **broad or overlapping fields**:
  - cs.AI versus cs.LG;
  - Discrete Mathematics versus Data Structures and Algorithms versus Computational Complexity;
  - "Other Computer Science";
  - Computers and Society.
- The most common confusions are between neighbouring fields that authors themselves cross-list, so many "mistakes" are
  defensible second labels.
""")
code('show("multilabel_and_temporal.png")')
code("""
pd.read_csv(RES / "classification" / "temporal_shift.csv")
""")
md("""
**Distribution shift.** Trained only on 1991–2015 papers, the model scores macro-F1 0.64 on held-out papers from those years but only 0.45 on 2026 papers (accuracy 0.71 → 0.57).
Information Theory was 15% of the old papers; Machine Learning is 21% of 2026.
Vocabulary and field sizes changed: large language models, diffusion models and agents barely exist in the old data, and cs.LG and cs.CV are far larger
in 2026. **High accuracy on a random split is not proof the model works on tomorrow's papers.** The deployed model should
be retrained as new papers are imported.
""")
code('show("openalex_agreement.png", 800)')
code("""
pd.Series(s["openalex_check"]["predicted_share"]).rename("model").to_frame().join(pd.Series(s["openalex_check"]["rule_label_share"]).rename("rule table"), how="outer").fillna(0).round(3)
""")
md("""
**Out-of-domain check (OpenAlex).** The rule table and the model agree on only 39% of the 19,625 OpenAlex papers. These labels are not ground truth:
the rule maps broad OpenAlex subfields (for example "Signal Processing" to cs.IT, "Information Systems" to cs.IR) and is often
too coarse. Disagreements are where a person should review the label. This is a concrete use of the model on the live site.

**Limitations, bias and responsible use.**
- *Label bias:* the target is one author-chosen category, though most papers fit several.
- *Collection bias:* the data is a backfill plus one recent year, not a sample of all research. English-only.
- *Representation:* institution and country are missing for about 70% of papers. The model does not use them, so it cannot discriminate
  by them, but the site's representation scores are only as good as that coverage.
- *Privacy:* the data is public paper metadata. The model uses no author names or personal data.
- *Use:* it is a sorting aid that suggests categories with confidence. Low-confidence cases should go to a person. It says nothing about paper quality.

**Improvements.**
1. Fine-tune or reuse the site's stored embeddings (`scripts/local_postgres_embeddings.py`).
2. Treat the task as multi-label.
3. Retrain on recent papers.
4. Calibrate a "send to review" confidence threshold.
""")

md("""
## Supporting study A: the site's unsupervised subtopics

The site splits each category into k = clamp(round(√(n/30)), 2, 10) subtopics with K-Means on its embeddings and names them with
class-based TF-IDF. The API exposes 8 example papers for each of the site's 253 subtopics (2,024 papers), which I used to evaluate the **real** groups.
I also re-ran the identical algorithm on TF-IDF + SVD vectors to study k and stability.
""")
code("""
cs = json.loads((RES / "clustering" / "summary.json").read_text()); cs
""")
code('show("site_subtopics_vs_chance.png", 850)')
code('show("clustering_k_scan.png")')
code("""
lab = pd.read_csv(RES / "clustering" / "reproduced_subtopic_labels.csv")
lab[lab.category == "cs.CL"][["cluster","size","label","terms"]]
""")
md("""
**Reading the clustering results.**
- The site's subtopics are **meaningful**: a paper's subtopic can be recovered from its words far above chance, and the groups
  line up with authors' secondary categories much better than random groups.
- Silhouette values are small, so research topics **overlap**. They are not clean islands.
- Different random seeds give noticeably different groupings (moderate ARI). Subtopic boundaries should be read as *one reasonable
  partition*, not fixed truth.
- Caveat: the 8 example papers are the ones closest to each centroid, so the recovery accuracy is optimistic.
""")

md("""
## Supporting study B: retrieval for the "Ask the papers" chat (RAG)

The chat's answer can only cite papers the search step finds. Known-item test: for 2,000 papers, use the title (or 3 keywords from it) as
the query and find that paper's abstract among 20,000.
""")
code("""
pd.read_csv(RES / "retrieval" / "retrieval_metrics.csv")
""")
code('show("retrieval_recall.png")')
md("""
**Reading the retrieval results.**
- With a full title, BM25 puts the right paper in the 8 papers the LLM sees about 95% of the time.
- With a short 3-keyword question, Recall@8 drops to about 71%, and simple keyword overlap is worse still.
- **Ranking matters (BM25 rather than plain LIKE matching), and short questions need query expansion or semantic search.** That is the
  job of the site's embedding re-ranking stage.
""")

md("## Part 5: Demo: predict a new paper")
code("""
import joblib
from rdn_ml.common import paper_text
model = joblib.load(ROOT / "models" / "category_classifier.joblib")
examples = {
    "Attention Is All You Need": "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality.",
    "Detecting phishing websites with URL features": "Phishing attacks steal credentials by imitating legitimate websites. We extract lexical and host-based features from URLs and train a classifier that flags malicious pages.",
    "Learning to grasp unknown objects from depth images": "A convolutional network predicts grasp quality from depth camera images and a motion planner executes the best grasp on a robotic arm.",
}
rows = []
for title, abstract in examples.items():
    p = model.predict_proba([paper_text(title, abstract)])[0]
    top = np.argsort(-p)[:3]
    rows.append({"title": title, **{f"#{i+1}": f"{model.classes_[j]} {CATEGORY_LABELS[model.classes_[j]]} ({p[j]:.0%})" for i, j in enumerate(top)}})
pd.DataFrame(rows)
""")
md("""
**Real-world use.**
- When a paper without an arXiv label enters the RDN (an OpenAlex work or a user's research idea), the model suggests its category and a
  confidence. High-confidence papers are placed on the map automatically. Low-confidence ones are queued for a person.
- The interactive version is the Streamlit app (`streamlit_app.py`). It takes typed text or a CSV upload, shows the top categories with
  probabilities, highlights the words that drove the prediction, and lists related papers from the live site.

### How this maps to the CSCI 602 syllabus
| Week | Topic | In this project |
|---|---|---|
| 1 | AI vs ML | keyword rules (rule-based) vs the learned classifier on OpenAlex papers |
| 2 | Data and the ML workflow | API download, cleaning, split, features, tune, test |
| 3–4 | Supervised learning, logistic regression | the selected model |
| 5 | KNN | KNN classifier; nearest-centroid subtopic test; nearest-paper search |
| 6 | Decision trees, random forests | course-model comparison |
| 7 | Evaluation metrics | accuracy, precision, recall, F1, confusion matrix, learning and loss curves, recall@k |
| 8 | Clustering | the site's k-means subtopics: silhouette, NMI, ARI, k scan |
| 9 | Neural networks | MLP with loss curve; frozen-BERT prototype documented in docs/ |
| 10 | NLP and embeddings | TF-IDF vs the site's bge-small sentence embeddings (vs per-word Word2Vec/GloVe) |
| 11 | Transformers and LLMs | bge (BERT-style encoder) vs the chat LLM (GPT-style decoder); RAG; LoRA kit |
| 12 | Ethics and fairness | imbalance, label noise, collection bias, drift, privacy |

### AI use statement
I used Perplexity Computer, an AI agent, to draft the analysis scripts, this notebook, the Streamlit app, the story website, the
report and the slides, at my direction. I built the Research Discovery Network itself, chose the problem, data, target and
constraints, and reviewed the results. Every script carries an AI-use header comment. All numbers come from code in this repository
run on the project data. Details: `AI_USE_STATEMENT.md`; the chat transcript is submitted separately.
""")

nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("RDN_ML_Final_Project.ipynb")
nbf.write(nb, out); print("wrote", out)
