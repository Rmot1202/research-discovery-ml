# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Clean the full RDN export and write data/papers_clean.parquet plus results/data_quality.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdn_ml.common import DATA, RESULTS, clean, load_raw

raw = load_raw()
df, log = clean(raw)
keep = ["arxiv_id", "title", "abstract", "text", "source", "primary_category", "categories", "n_categories",
        "published_at", "year", "era", "institution", "country", "openalex_topic", "cluster_id", "abstract_words"]
df = df[[c for c in keep if c in df]]
df.to_parquet(DATA / "papers_clean.parquet", index=False)
RESULTS.mkdir(exist_ok=True)
(RESULTS / "data_quality.json").write_text(json.dumps(log, indent=2, default=int))
print(json.dumps(log, indent=2, default=int))
