# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Shared data loading, cleaning and text preparation.

The text preparation and stop words mirror the Research Discovery Network (RDN) backend
(`backend/analysis_pipeline.py`) so that the models here see papers exactly the way the
live site does.
"""
from __future__ import annotations

import ast
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
RANDOM_STATE = 42

CATEGORY_LABELS = {
    "cs.AI": "Artificial Intelligence", "cs.AR": "Hardware Architecture", "cs.CC": "Computational Complexity",
    "cs.CE": "Computational Engineering, Finance, and Science", "cs.CG": "Computational Geometry",
    "cs.CL": "Computation and Language", "cs.CR": "Cryptography and Security",
    "cs.CV": "Computer Vision and Pattern Recognition", "cs.CY": "Computers and Society", "cs.DB": "Databases",
    "cs.DC": "Distributed, Parallel, and Cluster Computing", "cs.DL": "Digital Libraries",
    "cs.DM": "Discrete Mathematics", "cs.DS": "Data Structures and Algorithms", "cs.ET": "Emerging Technologies",
    "cs.FL": "Formal Languages and Automata Theory", "cs.GL": "General Literature", "cs.GR": "Graphics",
    "cs.GT": "Computer Science and Game Theory", "cs.HC": "Human-Computer Interaction",
    "cs.IR": "Information Retrieval", "cs.IT": "Information Theory", "cs.LG": "Machine Learning",
    "cs.LO": "Logic in Computer Science", "cs.MA": "Multiagent Systems", "cs.MM": "Multimedia",
    "cs.MS": "Mathematical Software", "cs.NA": "Numerical Analysis", "cs.NE": "Neural and Evolutionary Computing",
    "cs.NI": "Networking and Internet Architecture", "cs.OH": "Other Computer Science", "cs.OS": "Operating Systems",
    "cs.PF": "Performance", "cs.PL": "Programming Languages", "cs.RO": "Robotics", "cs.SC": "Symbolic Computation",
    "cs.SD": "Sound", "cs.SE": "Software Engineering", "cs.SI": "Social and Information Networks",
    "cs.SY": "Systems and Control",
}

# Same academic stop words the RDN backend removes before labelling subtopics.
ACADEMIC_STOP_WORDS = {
    "paper", "papers", "propose", "proposed", "proposes", "approach", "approaches", "method", "methods",
    "result", "results", "show", "shows", "shown", "based", "using", "use", "used", "uses", "new", "novel",
    "work", "study", "studies", "problem", "problems", "present", "presents", "existing", "different",
    "performance", "framework", "model", "models", "data", "task", "tasks", "et", "al", "demonstrate",
    "demonstrates", "experiments", "experimental", "state", "art", "significantly", "improve", "improves",
    "improved", "achieve", "achieves", "furthermore", "however", "via", "towards", "toward", "large", "high",
    "low", "set", "sets", "provide", "provides", "introduce", "introduces", "address", "key", "various",
    "applications", "application", "including", "effective", "efficient", "efficiently", "effectively",
    "recent", "recently", "challenge", "challenges", "challenging", "analysis", "learning", "systems", "system",
    "evaluate", "evaluation", "benchmark", "benchmarks", "code", "available", "github", "com", "https", "http",
    "compared", "achieving", "outperforms", "superior", "extensive", "leveraging", "leverages", "leverage",
}


def paper_text(title: str, abstract: str) -> str:
    """Exactly the text the RDN embeds: the title plus the first 1,800 characters of the abstract."""
    return f"{title or ''}. {(abstract or '')[:1800]}"


def _as_list(value) -> list[str]:
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.startswith("["):
        try:
            return list(ast.literal_eval(value))
        except (ValueError, SyntaxError):
            return []
    return []


def _none(value):
    return None if value in (None, "None", "", "null") else value


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def load_raw(path: Path | None = None) -> pd.DataFrame:
    path = path or DATA / "rdn_papers.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return pd.DataFrame(rows)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return the cleaned paper table and a log of every quality step (for the report)."""
    log: dict = {"raw_records": int(len(raw))}
    df = raw.copy()
    for column in ("institution", "country", "openalex_topic", "abstract", "title", "cluster_id", "topic"):
        if column in df:
            df[column] = df[column].map(_none)
    df["categories"] = df["categories"].map(_as_list)
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df["year"] = df["published_at"].dt.year

    log["missing_title"] = int(df["title"].isna().sum())
    log["missing_abstract"] = int(df["abstract"].isna().sum())
    log["missing_date"] = int(df["published_at"].isna().sum())
    log["missing_primary_category"] = int(df["primary_category"].isna().sum())

    before = len(df)
    df = df.drop_duplicates("arxiv_id")
    log["duplicate_ids_removed"] = before - len(df)

    # The same paper can arrive from arXiv and OpenAlex: keep the arXiv record (its category is author-chosen).
    df["title_key"] = df["title"].map(normalize_title)
    df["_rank"] = (df["source"] != "arxiv").astype(int)
    before = len(df)
    df = df.sort_values(["title_key", "_rank"]).drop_duplicates("title_key", keep="first").drop(columns="_rank")
    log["duplicate_titles_removed"] = before - len(df)

    df["abstract"] = df["abstract"].fillna("")
    df["abstract_words"] = df["abstract"].str.split().str.len()
    before = len(df)
    df = df[(df["abstract_words"] >= 20) & df["title"].notna() & df["primary_category"].notna()]
    log["short_or_missing_abstract_removed"] = before - len(df)

    df["text"] = [paper_text(t, a) for t, a in zip(df["title"], df["abstract"])]
    df["n_categories"] = df["categories"].str.len()
    df["era"] = np.where(df["year"] <= 2015, "backfill (1991-2015)", np.where(df["year"] >= 2026, "2026 import", "2016-2025"))
    df = df.sort_values(["published_at", "arxiv_id"]).reset_index(drop=True)
    log["clean_records"] = int(len(df))
    log["clean_by_source"] = df["source"].value_counts().to_dict()
    return df, log


def load_clean() -> pd.DataFrame:
    return pd.read_parquet(DATA / "papers_clean.parquet")
