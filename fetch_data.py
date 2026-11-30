# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Download every paper (with abstract) from the Research Discovery Network public API.

Usage:  python fetch_data.py
Writes data/rdn_papers.jsonl.gz. Pages are cached in data/pages/ so an interrupted run resumes.
"""
import gzip, json, time, urllib.request, concurrent.futures as cf
from pathlib import Path

API = "https://research-discovery-network.onrender.com/api"
DATA = Path(__file__).resolve().parent / "data"; PAGES = DATA / "pages"; PAGES.mkdir(parents=True, exist_ok=True)
KEEP = ["arxiv_id", "source", "title", "abstract", "published_at", "primary_category", "categories",
        "openalex_topic", "institution", "country", "cluster_id", "topic"]

def get_json(url, tries=8):
    for a in range(tries):
        try:
            return json.load(urllib.request.urlopen(url, timeout=240))
        except Exception:
            if a == tries - 1: raise
            time.sleep(5 * (a + 1))

def main():
    totals_file = DATA / "year_totals.json"
    if totals_file.exists():
        year_totals = json.load(open(totals_file))
    else:
        year_totals = {str(y): get_json(f"{API}/papers?limit=1&year={y}")["total"] for y in range(1991, 2027)}
        json.dump(year_totals, open(totals_file, "w"))
    def page(job):
        y, o = job; fn = PAGES / f"{y}_{o:06d}.json"
        if fn.exists(): return json.load(open(fn))
        d = get_json(f"{API}/papers?limit=100&offset={o}&year={y}&sort=newest")
        rows = [{k: p.get(k) for k in KEEP} for p in d["papers"]]
        json.dump(rows, open(fn, "w")); return rows
    jobs = [(y, o) for y, n in year_totals.items() for o in range(0, int(n), 100)]
    print(f"{sum(map(int, year_totals.values())):,} papers in {len(jobs)} pages", flush=True)
    rows = []
    with cf.ThreadPoolExecutor(4) as ex:
        for i, r in enumerate(ex.map(page, jobs)):
            rows += r
            if i % 50 == 0: print(f"  page {i}/{len(jobs)}: {len(rows):,} papers", flush=True)
    with gzip.open(DATA / "rdn_papers.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"Saved {len(rows):,} papers to data/rdn_papers.jsonl.gz")

if __name__ == "__main__":
    main()
