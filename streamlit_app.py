# AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed and run by the author. See AI_USE_STATEMENT.md.
"""Streamlit demo: classify a computer-science paper the way the Research Discovery Network organizes it.

Run locally:  streamlit run streamlit_app.py
"""
from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
SITE = "https://research-discovery-network.onrender.com"
from rdn_ml.common import CATEGORY_LABELS, paper_text  # noqa: E402

st.set_page_config(page_title="Research Discovery ML – Paper Category Classifier", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "category_classifier.joblib")


@st.cache_data
def load_metrics():
    path = ROOT / "results" / "classification" / "summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


def explain(model, text: str, label: str, top: int = 10) -> pd.DataFrame:
    """Words in this text that pushed the model toward `label` (TF-IDF weight × class coefficient)."""
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform([text])
    k = list(clf.classes_).index(label)
    contrib = x.multiply(clf.coef_[k]).tocsr()
    names = vec.get_feature_names_out()
    order = np.argsort(-contrib.data)[:top]
    return pd.DataFrame({"term": names[contrib.indices[order]], "contribution": contrib.data[order].round(3)})


def related_on_site(query: str, category: str, limit: int = 5):
    url = f"{SITE}/api/papers?" + urllib.parse.urlencode({"q": query, "category": category, "limit": limit, "sort": "score"})
    try:
        with urllib.request.urlopen(url, timeout=25) as r:
            return json.load(r).get("papers", [])
    except Exception:
        return None


EXAMPLES = {
    "Pick an example…": ("", ""),
    "Transformer translation": ("Attention Is All You Need",
        "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable."),
    "Phishing detection": ("Detecting phishing websites with URL features",
        "Phishing attacks steal credentials by imitating legitimate websites. We extract lexical and host-based features from URLs and train a classifier that flags malicious pages before users enter passwords. We evaluate on a dataset of benign and phishing URLs and discuss evasion attacks by adversaries."),
    "Robot grasping": ("Learning to grasp unknown objects from depth images",
        "We present a method that lets a robotic arm pick up previously unseen objects. A convolutional network predicts grasp quality from depth camera images, and a motion planner executes the best grasp. Real-world trials on a manipulator show a high success rate in cluttered scenes."),
}

model = load_model()
metrics = load_metrics()
fm = metrics.get("final_model", {}).get("test_metrics", {})

st.title("Where does this paper belong?")
st.markdown(
    "This demo shows the main machine-learning step behind the [Research Discovery Network](%s) (RDN). "
    "The RDN is a site that organizes about 117,000 computer-science papers so students can find topics, subtopics, "
    "and under-studied areas. Paste a paper's title and abstract, and a trained model predicts which of 38 arXiv "
    "computer-science categories it belongs to. It also shows the words that drove the prediction and pulls related "
    "papers from the live site." % SITE)

with st.sidebar:
    st.header("About the model")
    st.markdown(
        f"- **Task:** multi-class text classification with 38 arXiv categories\n"
        f"- **Model:** TF-IDF of words and word pairs, fed to multinomial logistic regression\n"
        f"- **Training data:** {metrics.get('final_model', {}).get('trained_on', '≈82,000'):,} arXiv papers from the RDN database\n"
        f"- **Held-out test:** accuracy {fm.get('accuracy', float('nan')):.1%}, macro-F1 {fm.get('macro_f1', float('nan')):.2f}, "
        f"top-3 accuracy {fm.get('top3_accuracy', float('nan')):.1%}\n"
        "- **Label:** the author-chosen primary category. Many papers fit several categories, so treat the top 3 as the answer.")
    st.caption("Limitations: the model sees only English text. Most training data is from 1991–2015 or 2026, and rare "
               "categories are predicted less reliably. It is a sorting aid, not a judgment of quality.")

tab_one, tab_batch = st.tabs(["One paper", "Upload a CSV"])
with tab_one:
    choice = st.selectbox("Try an example", list(EXAMPLES))
    t0, a0 = EXAMPLES[choice]
    title = st.text_input("Title", value=t0)
    abstract = st.text_area("Abstract", value=a0, height=180)
    if st.button("Predict category", type="primary") and (title or abstract):
        text = paper_text(title, abstract)
        proba = model.predict_proba([text])[0]
        order = np.argsort(-proba)[:5]
        res = pd.DataFrame({"category": model.classes_[order], "name": [CATEGORY_LABELS.get(c, c) for c in model.classes_[order]],
                            "probability": proba[order]})
        best = res.iloc[0]
        c1, c2 = st.columns([3, 2])
        with c1:
            st.subheader(f"{best['name']} ({best['category']})")
            conf = "high" if best["probability"] >= 0.6 else "moderate" if best["probability"] >= 0.35 else "low"
            st.write(f"Confidence: **{best['probability']:.0%}** ({conf}). The next most likely categories are "
                     f"{res.iloc[1]['name']} ({res.iloc[1]['probability']:.0%}) and {res.iloc[2]['name']} ({res.iloc[2]['probability']:.0%}).")
            st.bar_chart(res.set_index("name")["probability"], horizontal=True)
        with c2:
            st.markdown("**Words that pushed toward this category**")
            st.dataframe(explain(model, text, best["category"]), hide_index=True, use_container_width=True)
        st.markdown("**Related papers in the RDN (live site search)**")
        query = explain(model, text, best["category"], 1)["term"].iloc[0] if len(explain(model, text, best["category"], 1)) else title
        papers = related_on_site(query, best["category"])
        if papers is None:
            st.info("The live site did not respond. It may be waking up from sleep; try again in a minute.")
        elif not papers:
            st.write("No matches found.")
        for p in papers or []:
            st.markdown(f"- [{p.get('title')}]({p.get('url') or SITE}) · {str(p.get('published_at', ''))[:4]}")
        st.caption("How this would be used: when a new paper enters the RDN, the predicted category places it on the topic map. "
                   "Low-confidence papers can be sent to a person to check instead of being placed automatically.")

with tab_batch:
    st.write("Upload a CSV with `title` and `abstract` columns, and every row gets a predicted category.")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        if not {"title", "abstract"} <= set(data.columns):
            st.error("The CSV needs `title` and `abstract` columns.")
        else:
            texts = [paper_text(t, a) for t, a in zip(data["title"].fillna(""), data["abstract"].fillna(""))]
            P = model.predict_proba(texts)
            top = np.argsort(-P, axis=1)[:, :3]
            data["predicted_category"] = model.classes_[top[:, 0]]
            data["category_name"] = data["predicted_category"].map(CATEGORY_LABELS)
            data["confidence"] = P[np.arange(len(P)), top[:, 0]].round(3)
            data["top3"] = [", ".join(model.classes_[r]) for r in top]
            st.dataframe(data, use_container_width=True)
            buf = io.StringIO(); data.to_csv(buf, index=False)
            st.download_button("Download predictions", buf.getvalue(), "predictions.csv", "text/csv")
