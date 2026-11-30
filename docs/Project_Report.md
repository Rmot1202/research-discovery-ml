---
title: "Teaching a Machine to File Research: The Machine Learning Behind the Research Discovery Network"
subtitle: "CSCI 602 Advanced Artificial Intelligence · Final Project Report"
author: "Raven Mott"
date: "Fall 2026"
---

# Summary

The Research Discovery Network (RDN) is a website I built. It collects computer science papers and helps students explore research areas. It holds more than 117,000 papers.

In this project I trained a classifier that predicts a paper's arXiv field from its title and abstract. I also evaluated two parts the site already had: its subtopic clustering and the search step behind its chat assistant.

On 14,537 held-out test papers across 38 fields, the selected model scores:

- 0.702 accuracy, against 0.111 for a majority-class baseline
- 0.632 macro-F1
- 91.9% top-3 accuracy

The model is a TF-IDF representation with balanced logistic regression. It beat Complement Naive Bayes, a linear SVM, k-nearest neighbours, a decision tree, a random forest and a small neural network.

The model has two main weaknesses:

- It degrades on papers from a later period. Trained on 1991–2015 papers, its macro-F1 is 0.64 on held-out papers from those years but 0.45 on 2026 papers.
- It agrees with the site's keyword rules on only 39% of OpenAlex papers.

It is useful as a top-3 suggestion with a confidence score. It should not be used as an automatic single label.

Links:

- Code: <https://github.com/Rmot1202/research-discovery-ml>
- Interactive story site: <https://rmot1202.github.io/research-discovery-ml/>
- Live RDN: <https://research-discovery-network.onrender.com/>

# Part 1: Problem definition

**Problem.** On arXiv, authors choose a primary category for each paper, such as cs.LG (Machine Learning) or cs.RO (Robotics). The RDN uses these categories to organise everything: its topic map, subtopics, rarity scores and research-gap scores.

Papers from other sources have no arXiv category. These include the 19,625 OpenAlex journal and conference records in the RDN, and research ideas that users type in. Today the site assigns them with a hand-written rule table that maps OpenAlex subfields to arXiv categories.

**Who benefits.**

- Students and early-career researchers who use the site to choose a research area. Papers in the wrong field are invisible to them.
- The site's maintainer (me). Filing papers by hand does not scale.

**What is predicted.** The paper's primary arXiv category, one of 38 classes. The model also gives a probability for each class, so the site can show its top three guesses and flag uncertain papers for a person to check.

**Why this is a machine learning problem.** The same task is currently solved with hand-written rules: a rule-based AI system (syllabus week 1). A learned model can use the whole abstract rather than one subfield label, and it can be measured against authors' own labels.

# Part 2: Data understanding and preparation

## Source

The data is the RDN's own database, downloaded through the site's public API (`fetch_data.py`). That gave 117,784 records. No outside dataset was added, and no embeddings were recomputed.

The papers originally come from:

- the [arXiv API](https://info.arxiv.org/help/api/index.html), where authors choose the categories;
- [OpenAlex](https://openalex.org/), with categories assigned by the site's rule table.

## Features and target

| Role | Field | Notes |
|---|---|---|
| Feature | Title + abstract (text) | Title, then the first 1,800 characters of the abstract |
| Target | Primary arXiv category | 38 classes after filtering |
| Used for evaluation only | All listed categories | 58% of arXiv papers list two or more |
| Used for drift test only | Publication year | 1991–2026 |
| Not used | Authors, institutions, countries | Left out on purpose (privacy, and often missing) |

## Missing values and duplicates

| Check | Result |
|---|---|
| Missing title, abstract, date or category | 0 |
| Duplicate IDs | 0 |
| Duplicate titles (mostly the same paper from arXiv and OpenAlex) | 530 removed; the arXiv copy was kept |
| Abstracts under 20 words | 467 removed |
| Clean papers | 116,787 (97,162 arXiv, 19,625 OpenAlex) |
| Categories with fewer than 300 papers | 2 dropped (cs.OS, 196; cs.GL, 56) |
| Papers used for the classifier | 96,910 arXiv papers in 38 categories |

## Exploratory analysis

![Papers per year by source. Collection artifacts: a historical backfill, almost nothing from 2016 to 2025, then a 2026 import.](../results/figures/eda_papers_per_year.png)

The years are lumpy because of how the site collected papers, not because of research trends. There is a historical backfill peaking around 2014, very few papers from 2016 to 2025, and a large daily import in 2026. This matters later: a random split mixes eras, and a time-based test does not.

![Target imbalance. The largest category, Information Theory (10,745), is 33 times the smallest kept category.](../results/figures/eda_class_balance.png)

The target is highly imbalanced. The largest class (Information Theory) has 33 times as many papers as the smallest kept class (Mathematical Software, 323). That is why macro-F1, which weights every class equally, is the main metric. A model that always guessed the largest class would get 11% accuracy and a macro-F1 near zero.

![Abstract length and number of listed categories per paper.](../results/figures/eda_text_and_labels.png)

The median abstract is about 160 words. Most papers list more than one category, so the "primary" label is partly an author's judgment call. This label noise sets a ceiling on exact-match accuracy.

## Preprocessing

- **Text:** title + ". " + abstract (truncated to 1,800 characters).
- **TF-IDF features:**
  - single words and two-word phrases;
  - English stop words removed;
  - terms in fewer than 3 papers or in more than half of all papers dropped;
  - sublinear term frequency;
  - top 200,000 terms kept.
- **The vectoriser is fitted on the training split only.** This prevents information from the test set leaking into the features.
- **SVD features for trees and the MLP:** a 256-dimension truncated SVD of TF-IDF, which is latent semantic analysis. It is fitted on training only and keeps 9.5% of the variance. Trees and the MLP cannot use 200,000 sparse columns efficiently.

# Part 3: Model development

## Split

- Stratified 70 / 15 / 15 split into train (67,837), validation (14,536) and test (14,537), with random_state 42.
- Settings were chosen on validation only.
- Test was used once, at the end.
- The final model was then refit on train + validation and saved.

## Models and why

| Model | Syllabus week | Why I tried it |
|---|---|---|
| Majority-class baseline | 7 | The score to beat. Shows what imbalance alone gives. |
| Complement Naive Bayes | 4 | Classic fast text model, designed for imbalanced classes |
| Linear SVM | 3–4 | Strong standard for high-dimensional sparse text |
| Logistic regression (multinomial) | 4 | Similar accuracy, plus probabilities (needed for top-3 and confidence) and per-word weights (needed to explain predictions) |
| K-nearest neighbours (cosine, TF-IDF) | 5 | Instance-based. The same "nearest paper" idea the site's search uses. |
| Decision tree (SVD-256) | 6 | Readable rules, but likely to overfit |
| Random forest, 100 trees (SVD-256) | 6 | Averages many trees to reduce variance |
| MLP neural network, one hidden layer (SVD-256) | 9 | Non-linear model with a loss curve and early stopping |

## Parameter experiments (validation macro-F1)

![Training vs validation macro-F1 for each setting.](../results/figures/tuning_train_vs_validation.png)

| Model | Setting | Train macro-F1 | Validation macro-F1 |
|---|---|---|---|
| Complement NB | alpha 0.1 / 0.3 / 1.0 | 0.81 / 0.79 / 0.74 | 0.539 / 0.538 / 0.522 |
| Linear SVM | C 0.1 / 0.3 / 1.0 | 0.80 / 0.95 / 1.00 | 0.571 / 0.604 / 0.616 |
| Logistic regression | C 4 / C 16 | 0.96 / 1.00 | 0.599 / 0.611 |
| **Logistic regression** | **C 16, balanced class weights** | **0.99** | **0.623** |
| KNN | k 5 / 15 / 35 | 1.00 | 0.557 / 0.571 / 0.570 |
| Decision tree | max depth 15 / 30 | 0.51 / 0.66 | 0.293 / 0.278 |
| Random forest | min leaf 1 / 3 | 1.00 / 0.99 | 0.460 / 0.494 |
| MLP | 256 units, α 1e-4 / 512 units, α 1e-3 | 0.71 / 0.72 | 0.563 / 0.570 |

What the experiments show:

- **Regularisation.** Larger C means weaker regularisation. It pushes training F1 to about 1.0 while validation barely moves. This is overfitting a 200,000-feature vocabulary.
- **Class weights.** Balanced class weights gave the largest single gain, because they make the model pay attention to small fields.
- **Decision tree depth.** A deeper tree fits training better but validation worse.
- **Random forest leaf size.** A larger minimum leaf size helped the forest.

**Selected model:** logistic regression, C = 16, balanced class weights. It is saved as `models/category_classifier.joblib` (31 MB), a scikit-learn Pipeline that takes raw text.

# Part 4: Evaluation and interpretation

## Test results

![Test accuracy and macro-F1 for every model, and the MLP's loss curve.](../results/figures/course_models.png)

| Model | Accuracy | Macro-F1 | Weighted F1 | Top-3 | Any listed category |
|---|---|---|---|---|---|
| Majority baseline | 0.111 | 0.005 | 0.022 | 0.223 | 0.123 |
| Decision tree | 0.378 | 0.289 | 0.401 | 0.577 | 0.441 |
| Random forest | 0.617 | 0.491 | 0.606 | 0.847 | 0.710 |
| Complement NB | 0.675 | 0.530 | 0.656 | 0.895 | 0.765 |
| MLP | 0.662 | 0.563 | 0.659 | 0.888 | 0.753 |
| KNN | 0.666 | 0.569 | 0.657 | 0.876 | 0.754 |
| Linear SVM | 0.698 | 0.604 | 0.691 | 0.900 | 0.788 |
| Logistic regression (train split only) | 0.700 | 0.628 | 0.698 | 0.918 | 0.791 |
| **Final model (train + validation)** | **0.702** | **0.632** | **0.701** | **0.919** | **0.793** |

**Comparison.**

- **Linear models win.** They lead on every metric. For sparse text with many informative words, a linear model over all the words is hard to beat.
- **The SVM is a close second.** It nearly matches on accuracy, but has lower macro-F1 and gives no probabilities.
- **KNN and the MLP are close to each other** and are reasonable.
- **The single decision tree is weakest.** One tree can only split on a few hundred directions of a compressed representation.
- **The forest recovers much of the tree's loss** by averaging, but it still trails.

**What "correct" means.** The model picks the author's exact primary category 70% of the time. Its guess is one of the author's listed categories 79% of the time. The true category is in its top three 92% of the time.

**Confidence.** When the model is at least 60% confident (67% of test papers), it is right 82% of the time. Below that, it is right 47% of the time.

![How the definition of "correct" changes the score, and the temporal shift test.](../results/figures/multilabel_and_temporal.png)

## Overfitting or underfitting

![Learning curve: training and validation macro-F1 as the training set grows.](../results/figures/learning_curve.png)

- **Training macro-F1 stays near 1.0 at every size** (from 1.00 at 2,035 papers to 0.99 at 67,837).
- **Validation rises from 0.36 to 0.62.** The model has high variance: it memorises its training papers, and that gap is overfitting.
- **Validation is still climbing at full size.** More labelled papers would help more than a more complex model.
- **It is not underfitting.** It can separate the training data almost perfectly.

The MLP's loss curve tells a similar story. Training loss keeps falling, but validation accuracy peaks by epoch 4 to 7 and then declines. Early stopping ends training 10 epochs after the peak and keeps the weights from the best epoch.

## Where the model does well and poorly

![Test F1 per category.](../results/figures/per_class_f1.png)

![Confusion matrix for the 15 largest categories.](../results/figures/confusion_matrix.png)

- **Strong:** fields with their own vocabulary. Information Theory (F1 0.87), Robotics (0.85), Computer Vision (0.82), Social and Information Networks (0.79) and Digital Libraries (0.78) score highest.
- **Weak:** broad or overlapping fields.
  - "Other Computer Science" (0.39) and Computers and Society (0.51).
  - Small fields that share words with larger neighbours, such as Mathematical Software (F1 0.35), Performance (0.36), Multimedia (0.39) and Multiagent Systems (0.41).
- **Most common confusions:** AI → Machine Learning (143 test papers), Machine Learning → AI (104), AI ↔ Computation and Language (83 and 82), and Computer Vision → Machine Learning (70). Authors often cross-list exactly these pairs, so many errors are defensible second labels.

## Distribution shift

- **Test over time.** I trained on 67,798 papers from 1991–2015 and tested on 27,921 papers from 2026. Macro-F1 fell from 0.64 (held-out papers from the same years) to 0.45, and accuracy fell from 0.71 to 0.57.
- **Why.** The field mix changed. Information Theory was 15% of the old papers, while Machine Learning is 21% of 2026. New vocabulary, such as large language models, diffusion and agents, barely appears in the old data.
- **Takeaway.** A random split overstates how well the model will do on future papers, so the deployed model must be retrained as papers are imported.

## The real target: OpenAlex papers

![Agreement between the model and the site's keyword rules on OpenAlex papers.](../results/figures/openalex_agreement.png)

The model agrees with the rule table on only **39%** of the 19,625 OpenAlex papers. Among rule labels with at least 100 papers, agreement ranges from about 70% (Human-Computer Interaction, Sound) and 65% (Computer Vision) down to 4% (Data Structures and Algorithms).

Neither side is ground truth:

- The rules map broad OpenAlex subfields onto single arXiv categories.
- Journal abstracts differ in style from arXiv preprints.

So this is agreement, not accuracy. It shows the model is not ready to replace the rules without a person checking a sample.

## Evaluating the site's existing ML

**Subtopics (unsupervised, syllabus week 8).** For each category, the site runs k-means on its stored embeddings, with k = clamp(round(√(n/30)), 2, 10), and labels the groups with c-TF-IDF. I did not recompute embeddings. Instead, I took the 8 example papers the API exposes for each of the site's 253 subtopics.

![Site subtopics: leave-one-out accuracy vs chance, by category.](../results/figures/site_subtopics_vs_chance.png)

- **Recovery from text.** Using TF-IDF alone, a paper's subtopic can be recovered by leave-one-out nearest-centroid 84% of the time, against 20% chance. This is optimistic, because the examples are the papers closest to each centroid.
- **Re-running the recipe.** Re-running the site's recipe on TF-IDF + SVD gave:
  - median silhouette 0.067;
  - NMI with authors' secondary categories 0.215, against 0.061 for random groups;
  - seed-stability ARI 0.50.
- **Takeaway.** The groups reflect real differences in wording, but topics overlap and the exact boundaries depend on the random seed. They should be shown as a helpful map, not hard categories.

![Re-clustering with different k.](../results/figures/clustering_k_scan.png)

**Search behind the chat (retrieval-augmented generation, week 11).** The chat finds 40 candidate papers by keywords and re-ranks them half lexically and half by embedding similarity. It then gives the top 8 to a language model that must cite arXiv IDs.

I measured whether search finds a known paper. The test used 2,000 queries over 20,000 abstracts, with tied ranks split evenly.

![Recall@1 and recall@8 by method and query type.](../results/figures/retrieval_recall.png)

| Query | Keyword overlap | TF-IDF cosine | BM25 | Two-stage (site) |
|---|---|---|---|---|
| Full title, recall@8 | 0.881 | 0.924 | 0.950 | 0.953 |
| 3 keywords, recall@8 | 0.551 | 0.592 | 0.711 | 0.705 |

Short queries are the weak point, and that is where embedding search or query expansion would help most.

## Limitations, bias and responsible AI (syllabus week 12)

- **Label noise.** The target is one author's choice among several valid categories.
- **Collection bias.**
  - The training data is English arXiv preprints only.
  - Its time coverage reflects when I imported papers, not research activity.
  - Fields that publish mainly in journals are under-represented, and OpenAlex papers are a different population.
- **Fairness across fields.** Small fields have lower recall, even with balanced class weights. In a discovery tool, that can make niche research harder to find, and it compounds over time if the site's recommendations favour well-labelled fields.
- **Drift.** Performance drops on newer papers. A model trained once will slowly get worse.
- **Privacy.** The data is public paper metadata. Author names, institutions and countries are not model features. The browser demo runs locally. It only contacts the RDN API for the optional related-paper, subtopic and gap lookups.
- **Hand-built scores.** The site's Discovery Score and research-gap score are formulas I designed, not learned models. They have no ground truth to test against, so their weights are a design choice, not a result.

## Improvements

1. Retrain on a rolling window of recent papers, and monitor macro-F1 on each new month.
2. Use the site's stored bge embeddings as features. `scripts/local_postgres_embeddings.py` runs this against a local copy of the database.
3. Predict multiple labels, to match how authors actually cross-list.
4. Have a person label a sample of OpenAlex papers where the model and the rules disagree, to measure real accuracy on the target population.
5. Set a confidence threshold, below which a paper is shown with its top three fields or sent for review.

# Part 5: Demonstration

There are three ways to try the model:

- **Notebook (Part 5).** It loads `models/category_classifier.joblib` and predicts the top three fields for new titles and abstracts.
- **Streamlit app (`streamlit_app.py`).** You type a paper or upload a CSV. It shows the top five fields with probabilities, the words that drove the prediction, and related papers from the live RDN.
- **Story site, "Try it" section.** It runs a compact version of the model in the browser, with 20,000 features and int8 weights. That version scores 0.679 test accuracy and 0.610 macro-F1, and matches scikit-learn's top prediction on 199 of 200 test papers. The section then connects to the live RDN for the predicted field's subtopics, related papers and the site's research-gap score, and falls back to a saved snapshot if the live site cannot be reached.

# How the project maps to the syllabus

| Week | Topic | In this project |
|---|---|---|
| 1 | AI vs ML | Keyword rules vs the learned classifier on OpenAlex papers |
| 2 | Data and the ML workflow | API download, cleaning, split, features, tune, test |
| 3–4 | Supervised learning, logistic regression | The selected model |
| 5 | KNN | KNN classifier; nearest-centroid subtopic test; nearest-paper search |
| 6 | Decision trees, random forests | Course-model comparison |
| 7 | Evaluation metrics | Accuracy, precision, recall, F1, confusion matrix, learning and loss curves, recall@k, tuning on validation |
| 8 | Clustering | The site's k-means subtopics: silhouette, NMI, ARI, k scan |
| 9 | Neural networks | MLP with loss curve and early stopping. A frozen-BERT prototype (217 papers, 68.2% test accuracy) is documented in `docs/HOW_THE_SITE_USES_ML.md`. |
| 10 | NLP and embeddings | TF-IDF vs the site's bge-small sentence embeddings. Word2Vec and GloVe give one vector per word; bge gives one vector per paper. |
| 11 | Transformers, LLMs | bge is a BERT-style encoder; the chat LLM is a GPT-style decoder; RAG; a LoRA fine-tuning kit for Qwen2.5-1.5B |
| 12 | Ethics, bias, fairness | The limitations section above |

# AI use statement

I used Perplexity Computer, an AI agent, throughout this project. At my direction, it drafted:

- the download, cleaning, training and evaluation scripts;
- the figures;
- the notebook;
- the Streamlit app;
- the interactive story site;
- this report and the slides.

What I did:

- I built the Research Discovery Network itself.
- I chose the problem, the data, the target and the constraints (no re-embedding, no outside data, keep the original site).
- I reviewed the results.

Every code file has a header comment noting the AI assistance. The numbers in this report are read from the result files the scripts produced. The full chat transcript is submitted with the project, as the syllabus requires. Details are in `AI_USE_STATEMENT.md`.

# References

- arXiv API documentation: <https://info.arxiv.org/help/api/index.html>
- OpenAlex: <https://openalex.org/>
- scikit-learn user guide: <https://scikit-learn.org/stable/user_guide.html>
- Rennie et al., "Tackling the Poor Assumptions of Naive Bayes Text Classifiers" (Complement NB), ICML 2003: <https://people.csail.mit.edu/jrennie/papers/icml03-nb.pdf>
- Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009: <https://www.nowpublishers.com/article/Details/INR-019>
- BAAI bge-small-en-v1.5 model card: <https://huggingface.co/BAAI/bge-small-en-v1.5>
- Research Discovery Network source: <https://github.com/Rmot1202/research-discovery-network>
