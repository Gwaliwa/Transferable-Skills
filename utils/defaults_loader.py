import json, os, unicodedata

def _norm(s):
    if s is None: return ""
    return unicodedata.normalize("NFKC", str(s)).strip()

def load_defaults():
    """
    Load default keyword/equivalent/semantic lists.
    Priority:
      1) ./tskills_defaults.json (project root)
      2) ./utils/tskills_defaults.json (optional)
      3) Fallback built-ins (working defaults)
    """
    for path in ["./tskills_defaults.json", "./utils/tskills_defaults.json"]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            out = {
                "keywords": [_norm(x).lower() for x in data.get("keywords", []) if _norm(x)],
                "equivalents": [_norm(x).lower() for x in data.get("equivalents", []) if _norm(x)],
                "semantic": [_norm(x).lower() for x in data.get("semantic", []) if _norm(x)],
            }
            # Ensure not empty
            if not out["keywords"] or not out["equivalents"] or not out["semantic"]:
                break
            return out

    # Working defaults that produced results
    return {
        "keywords": ["skills"],
        "equivalents": [
            "skill",
            "life skills",
            "foundational skills",
            "social emotional learning",
            "social-emotional learning",
            "SEL",
            "digital skills",
            "green skills",
            "21st-century skills",
            "transferable skills"
        ],
        "semantic": [
            "transferable skills",
            "foundational skills",
            "social emotional learning",
            "inclusion",
            "digital skills",
            "green skills",
            "life skills",
            "pathways to employment",
            "skills development",
            "21st-century skills"
        ]
    }
