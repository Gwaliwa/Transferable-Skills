# pages/2_Guided_Topic_Modelling.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
import unicodedata

st.set_page_config(page_title="Guided Topic Modelling", layout="wide")

def _norm(s):
    if s is None: return ""
    return unicodedata.normalize("NFKC", str(s)).strip()

def _lines_from_textarea(val: str):
    if val is None:
        return []
    val = val.replace("\\n", "\n")
    return [s.strip() for s in val.splitlines() if s and s.strip()]

st.title("Guided Topic Modelling (Robust & Explainable)")
up = st.file_uploader("Upload a CSV with a text column", type=["csv"])
text_col = st.text_input("Text column name", value="full_text")

with st.expander("Seed phrases (one per line)", expanded=True):
    seeds = _lines_from_textarea(st.text_area("Seeds", height=140, value="""transferable skills
foundational skills
social emotional learning
inclusion
digital skills
green skills
life skills
pathways to employment
skills development
21st-century skills
""".strip()))

ngram_range = st.slider("n‑gram range (min,max)", 1, 5, (1, 3))
min_df = st.number_input("min_df (ignore rare terms, absolute count)", min_value=1, value=3, step=1)
max_features = st.number_input("max_features (cap vocab size)", min_value=100, value=20000, step=100)

run = st.button("Build guided vocab & search", type="primary")

if run:
    if not up:
        st.error("Please upload a CSV first.")
        st.stop()
    df = pd.read_csv(up)
    if text_col not in df.columns:
        st.error(f"Column '{text_col}' not found. Available columns: {list(df.columns)}")
        st.stop()

    docs = df[text_col].astype(str).fillna("").apply(_norm)

    vec = CountVectorizer(lowercase=True,
                          ngram_range=ngram_range,
                          min_df=min_df,
                          max_features=int(max_features),
                          token_pattern=r"(?u)\b\w[\w\-]+\b")
    try:
        X = vec.fit_transform(docs.tolist())
    except ValueError as e:
        st.error(f"Vectorizer failed: {e}")
        st.stop()

    vocab = np.array(vec.get_feature_names_out(), dtype=np.str_)  # ensure Unicode dtype

    # Match seeds to vocab terms safely
    seeds_clean = [s.lower() for s in seeds if s.strip()]
    if not seeds_clean:
        st.warning("No seeds provided. Add at least one seed phrase.")
        st.stop()

    matched_vocab_idx = []
    for vi, term in enumerate(vocab):
        t = str(term)
        for seed in seeds_clean:
            if seed in t:
                matched_vocab_idx.append(vi)
                break

    if not matched_vocab_idx:
        st.warning("No vocab terms matched your seeds. Try shorter seeds or widen n‑gram range.")
        st.stop()

    matched_vocab_idx = sorted(set(matched_vocab_idx))
    matched_terms = vocab[matched_vocab_idx]

    X_matched = X[:, matched_vocab_idx]
    doc_scores = np.asarray(X_matched.sum(axis=1)).ravel()

    out_rows = []
    for i, score in enumerate(doc_scores):
        if score <= 0: 
            continue
        row = X_matched[i].toarray().ravel()
        present_idx = np.where(row > 0)[0]
        present_terms = [matched_terms[j] for j in present_idx[:15]]
        out_rows.append({
            "doc_index": i,
            "score": int(score),
            "present_terms": ", ".join(present_terms),
            text_col: docs.iloc[i]
        })

    results = pd.DataFrame(out_rows).sort_values("score", ascending=False)

    if results.empty:
        st.warning("No documents matched the guided vocabulary. Loosen seeds or reduce min_df.")
        st.stop()

    st.success(f"Matched {len(results):,} documents via {len(matched_terms):,} guided vocab terms.")
    with st.expander("Matched terms (vocabulary subset)", expanded=False):
        st.write(pd.DataFrame({"term": matched_terms}))

    st.dataframe(results.head(200), use_container_width=True)

    csv_bytes = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download guided-topic results (CSV)",
        data=csv_bytes,
        file_name="guided_topic_results.csv",
        mime="text/csv"
    )
