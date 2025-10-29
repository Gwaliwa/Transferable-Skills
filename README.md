# Transferable Skills Streamlit Suite

This suite includes:
1. **app.py** – Extraction of **Keywords**, **Equivalents**, and **Semantic** evidence with:
   - Robust column mapping (override in sidebar)
   - Flexible text-area parsing (handles pasted `\n`)
   - Working default dictionaries (or `tskills_defaults.json` if present)
   - CSV download of full results
   - Aggregations by Lens/Region/Country/Year

2. **pages/2_Guided_Topic_Modelling.py** – Guided topic modelling based on seed phrases:
   - No `np.char.find` usage → no `UFuncNoLoopError`
   - Strong dtype handling (Unicode vocab)
   - Configurable n-grams, min_df, max_features
   - CSV download

## Install

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
# If Python 3.13: sentence-transformers may be skipped; app falls back gracefully
```

## Run
Place your CSVs next to `app.py` or upload via the sidebar, then:
```bash
streamlit run app.py
```
Navigate to the **"Guided Topic Modelling"** page from the sidebar for the second tool.

## Notes
- If you paste lists with literal `\n`, the app splits them correctly.
- If your regions appear as codes/numbers, use **Column mapping (override)** to choose the human-readable column.
- Defaults are stored in `tskills_defaults.json` (editable). If absent, the app uses built-in working defaults.
