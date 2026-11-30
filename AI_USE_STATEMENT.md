# AI Use Statement

CSCI 602 asks for an AI use statement for each assignment. Major projects also need a chat transcript. This file is the statement for this project.

## What I did

- I built the Research Discovery Network myself: the site, database, import pipeline, embeddings, subtopic clustering, Discovery Score, research-gap score, chat and LoRA kit.
- I chose the problem for this project: predicting a paper's field so OpenAlex papers can be filed. I also chose the dataset (the site's own database), the target and the success metric (macro-F1).
- I set the constraints: no re-embedding, no outside datasets, and the original site stays as it is.
- I reviewed the results, decided what goes in the report and presentation, and can explain each step.

## What the AI assistant did

I used **Perplexity Computer**, an AI agent, throughout this project. It drafted, ran and revised:

| Part | AI contribution |
|---|---|
| `fetch_data.py`, `scripts/01_prepare.py` | Drafted the download and cleaning code |
| `scripts/03_classify.py`, `03b_final_model.py`, `03c_course_models.py` | Drafted the training, tuning and evaluation code; proposed the model families and parameter grids, which I accepted |
| `scripts/04_cluster.py`, `05_retrieval.py` | Drafted the evaluations of the site's existing clustering and search |
| `scripts/06_figures.py`, `07_export_web.py` | Drafted the charts and the export for the website |
| `notebooks/`, `streamlit_app.py`, `site/` | Drafted the notebook, the demo app and the interactive story site |
| `docs/` and slides | Drafted the report and slide text from the result files; I edited them |

Each of these files has a header comment saying it was drafted with AI assistance.

The numbers in the report, slides and site are read from the result files the scripts produced. None were typed in by hand or made up.

## Transcript

The full chat transcript (prompts and responses) is in the Perplexity task thread. I will export it and submit it with the project, as the syllabus requires.

## Note

The syllabus does not allow AI to generate entire coding assignments. Most of the code in this repository was drafted by an AI agent at my direction. I am disclosing that in full here, and I will check with Dr. Salaam that this level of assistance is acceptable for the final project.
