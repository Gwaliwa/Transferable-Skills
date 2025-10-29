import streamlit as st
import pandas as pd
import numpy as np
import re, os, unicodedata

from utils.defaults_loader import load_defaults

st.set_page_config(page_title="Transferable Skills Analyzer", layout="wide")
st.title("Transferable Skills – Keywords • Equivalents • Semantic Evidence")

def _norm(s):
    if s is None: return ""
    return unicodedata.normalize("NFKC", str(s)).strip()

def _lines_from_textarea(val: str):
    if val is None:
        return []
    # Accept both literal "\n" and real newlines
    val = val.replace("\\n", "\n")
    return [s.strip() for s in val.splitlines() if s and s.strip()]

st.markdown("""
**What this does**
- Extracts **Keywords**, **Keyword Equivalents**, and **Semantic evidence** from CPD/COAR texts.
- Returns **auditable sentences** with **Region, Country, Year, DocType**, the **term**, **hit count**, and **character offsets** (for keywords/equivalents).
- Saves study-style **CSV exports** with your chosen output folder (no hardcoded paths).
""" )

# --- Uploads ---
st.sidebar.header("Inputs")
st.sidebar.write("Upload your verified CSVs or place them next to this app using the common names below.")
ups = st.sidebar.file_uploader("Upload CPD/COAR CSV(s)", type=["csv"], accept_multiple_files=True)

loaded = {}
if ups:
    for up in ups:
        df = pd.read_csv(up)
        if "doctype" not in {c.lower() for c in df.columns}:
            dt = st.sidebar.selectbox(f"DocType for {up.name}", ["CPD", "COAR"], key=f"dt_{up.name}")
            df["doctype"] = dt
        loaded[up.name] = df
else:
    for label, path in [("CPD", "./final_cpd_complete_verified.csv"),
                        ("COAR", "./coars_final_verified.csv")]:
        if os.path.exists(path):
            loaded[label] = pd.read_csv(path)
    if not loaded:
        st.info("Place `final_cpd_complete_verified.csv` and/or `coars_final_verified.csv` in the app folder or upload files via the sidebar.")
        st.stop()

raw = pd.concat(list(loaded.values()), ignore_index=True)

# --- Column mapping ---
def guess(raw, options):
    for c in raw.columns:
        if c.strip().lower() in [o.lower() for o in options]:
            return c
    for c in raw.columns:
        if any(o.lower() in c.strip().lower() for o in options):
            return c
    return None

colmap = {
    "filename": guess(raw, ["filename","file","pdf"]),
    "country": guess(raw, ["country","country_name"]),
    "region": guess(raw, ["unicef_region_name","region_name","region_label","region_text","region","unicef_region"]),
    "year": guess(raw, ["year","doc_year"]),
    "full_text": guess(raw, ["full_text","fulltext","text","content","body"]),
}
for key, val in colmap.items():
    if val is None:
        st.error(f"Missing required column for '{key}'. Please ensure your CSV has it.")
        st.stop()

with st.sidebar.expander("Column mapping (override)", expanded=False):
    colmap["filename"] = st.selectbox("Filename", raw.columns, index=list(raw.columns).index(colmap["filename"]))
    colmap["country"]  = st.selectbox("Country", raw.columns, index=list(raw.columns).index(colmap["country"]))
    colmap["region"]   = st.selectbox("Region", raw.columns, index=list(raw.columns).index(colmap["region"]))
    colmap["year"]     = st.selectbox("Year", raw.columns, index=list(raw.columns).index(colmap["year"]))
    colmap["full_text"]= st.selectbox("Full-text", raw.columns, index=list(raw.columns).index(colmap["full_text"]))

# --- Filters ---
with st.sidebar.expander("Filters", expanded=True):
    regions = sorted(raw[colmap["region"]].dropna().astype(str).unique())
    countries = sorted(raw[colmap["country"]].dropna().astype(str).unique())
    years = sorted(pd.to_numeric(raw[colmap["year"]], errors="coerce").dropna().astype(int).unique())
    region_sel = st.multiselect("Region", regions)
    country_sel = st.multiselect("Country", countries)
    year_sel = st.multiselect("Year", years)
    doctype_sel = st.multiselect("DocType", sorted(raw["doctype"].astype(str).unique()))

fdf = raw.copy()
if region_sel:
    fdf = fdf[fdf[colmap["region"]].astype(str).isin(region_sel)]
if country_sel:
    fdf = fdf[fdf[colmap["country"]].astype(str).isin(country_sel)]
if year_sel:
    fdf = fdf[pd.to_numeric(fdf[colmap["year"]], errors="coerce").isin(year_sel)]
if doctype_sel:
    fdf = fdf[fdf["doctype"].isin(doctype_sel)]

st.success(f"Loaded {len(fdf):,} documents after filters.")

# --- Dictionaries and threshold ---
defaults = load_defaults()
with st.sidebar.expander("Dictionaries (editable)", expanded=True):
    canon = _lines_from_textarea(st.text_area("Canonical Keywords", value="\n".join(defaults["keywords"]), height=140))
    equiv = _lines_from_textarea(st.text_area("Keyword Equivalents", value="\n".join(defaults["equivalents"]), height=160))
    seeds = _lines_from_textarea(st.text_area("Semantic Seeds", value="\n".join(defaults["semantic"]), height=160))
    sem_threshold = st.slider("Semantic threshold (0–1)", 0.0, 1.0, 0.35, 0.01)

# --- Helpers ---
SENT_SPLIT_RX = re.compile(r"(?<=[\.!?])\s+(?=[A-Z0-9(])")

def split_sents(text: str):
    text = _norm(text)
    if not text: return []
    sents = re.split(SENT_SPLIT_RX, text)
    return [s for s in sents if s and not s.isspace()]

def compile_terms(terms):
    compiled = []
    for t in terms:
        t = _norm(t)
        if not t: continue
        compiled.append((t, re.compile(rf"(?i)(?<!\w){re.escape(t)}(?!\w)")))
    return compiled

# Optional sentence-transformers if installed; otherwise fallback to simple counter
_model_cache = {"m": None}
def get_semantic_model():
    import os, sys
    # Hard-disable on Python 3.13+ or if env flag set
    if sys.version_info >= (3, 13) or os.environ.get("TSKILLS_FORCE_NO_TORCH", "0") == "1":
        _model_cache["m"] = None
        return _model_cache["m"]
    if _model_cache["m"] is not None:
        return _model_cache["m"]
    try:
        from sentence_transformers import SentenceTransformer
        _model_cache["m"] = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _model_cache["m"] = None
    return _model_cache["m"]
    try:
        from sentence_transformers import SentenceTransformer
        _model_cache["m"] = SentenceTransformer("all-MiniLM-L6-v2")
    except Exception:
        _model_cache["m"] = None
    return _model_cache["m"]

def semantic_score(sentences, seeds):
    model = get_semantic_model()
    if model is None:
        compiled = compile_terms(seeds)
        scores = []
        for s in sentences:
            cnt = 0
            for _, rx in compiled:
                cnt += len(list(rx.finditer(s)))
            scores.append(cnt)
        return np.array(scores, dtype=float)
    else:
        sent_emb = model.encode(sentences, show_progress_bar=False, normalize_embeddings=True)
        seed_emb = model.encode(seeds, show_progress_bar=False, normalize_embeddings=True)
        mean_seed = seed_emb.mean(axis=0)
        return sent_emb @ mean_seed

def analyze_document(row, compiled_terms, lens_name):
    text = str(row[colmap["full_text"]])
    sents = split_sents(text)
    out = []
    for si, s in enumerate(sents):
        hits = []
        for term, rx in compiled_terms:
            for m in rx.finditer(s):
                hits.append((term, m.start(), m.end()))
        if hits:
            term_counts = {}
            first_hit = {}
            for term, a, b in hits:
                term_counts[term] = term_counts.get(term, 0) + 1
                if term not in first_hit:
                    first_hit[term] = (a,b)
            for term, ct in term_counts.items():
                a,b = first_hit[term]
                out.append({
                    "doctype": str(row.get("doctype","")),
                    "filename": str(row[colmap["filename"]]),
                    "country": str(row[colmap["country"]]),
                    "region": str(row[colmap["region"]]),
                    "year": row[colmap["year"]],
                    "lens": lens_name,
                    "term": term,
                    "sentence": s,
                    "count_in_sentence": int(ct),
                    "sentence_idx": int(si),
                    "char_start": int(a),
                    "char_end": int(b),
                })
    return out

def analyze_semantic(row, seed_phrases, threshold):
    text = str(row[colmap["full_text"]])
    sents = split_sents(text)
    if not sents: return []
    scores = semantic_score(sents, seed_phrases) if seed_phrases else np.zeros(len(sents))
    out = []
    if len(scores)==0: return out
    if float(np.max(scores)) > 0:
        scores_norm = (scores - float(np.min(scores))) / (float(np.max(scores)) - float(np.min(scores)) if float(np.max(scores))>float(np.min(scores)) else 1.0)
    else:
        scores_norm = scores
    for si, (s, sc, scn) in enumerate(zip(sents, scores, scores_norm)):
        if scn >= threshold:
            out.append({
                "doctype": str(row.get("doctype","")),
                "filename": str(row[colmap["filename"]]),
                "country": str(row[colmap["country"]]),
                "region": str(row[colmap["region"]]),
                "year": row[colmap["year"]],
                "lens": "semantic",
                "term": "; ".join(seed_phrases[:5]) + (" …" if len(seed_phrases)>5 else ""),
                "sentence": s,
                "count_in_sentence": float(sc),
                "sentence_idx": int(si),
                "char_start": 0,
                "char_end": 0,
            })
    return out

# --- Run ---
if st.button("Run Extraction", type="primary"):
    rows = []
    with st.spinner("Analyzing documents…"):
        compiled_canon = compile_terms([c for c in canon if c.strip()])
        compiled_equiv = compile_terms([e for e in equiv if e.strip()])
        for _, row in fdf.reset_index(drop=True).iterrows():
            rows += analyze_document(row, compiled_canon, "keyword")
            rows += analyze_document(row, compiled_equiv, "equivalent")
            rows += analyze_semantic(row, seeds, sem_threshold)

    results = pd.DataFrame(rows)
    if results.empty:
        diag = []
        diag.append(f"Docs after filters: {len(fdf):,}")
        diag.append(f"Canonical terms: {len([c for c in canon if c.strip()])}")
        diag.append(f"Equivalent terms: {len([e for e in equiv if e.strip()])}")
        diag.append(f"Semantic seeds: {len([s for s in seeds if s.strip()])}, threshold={sem_threshold:.2f}")
        st.warning("No matches found. Try broadening dictionaries, verify column mapping, or lower threshold.\n\n" + " | ".join(diag))
    else:
        st.success(f"Extraction complete: {len(results):,} auditable rows.")
        with st.expander("Preview (first 500 rows)"):
            st.dataframe(results.head(500), use_container_width=True)

        # Download full results
        csv_bytes = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download full extraction (CSV)",
            data=csv_bytes,
            file_name="transferable_skills_extraction.csv",
            mime="text/csv"
        )

        # Aggregations
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Counts by Lens / Region**")
            st.dataframe(results.groupby(["lens","region"], dropna=False).size().rename("count").reset_index())
        with col2:
            st.markdown("**Counts by Lens / Country**")
            st.dataframe(results.groupby(["lens","country"], dropna=False).size().rename("count").reset_index())
        with col3:
            st.markdown("**Counts by Lens / Year**")
            st.dataframe(results.groupby(["lens","year"], dropna=False).size().rename("count").reset_index())
