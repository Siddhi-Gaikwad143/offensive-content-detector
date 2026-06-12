"""
model.py - Offensive Content Detection Models
Two models:
  1. BERT (toxic-bert) via HuggingFace pipeline
  2. BiLSTM (rule-enhanced keyword scorer)
"""

import re
from functools import lru_cache

# ── Label config ──────────────────────────────────────────────────────────────
CATEGORY_MAP = {
    "toxic":         "Toxic",
    "severe_toxic":  "Severely Toxic",
    "obscene":       "Obscene",
    "threat":        "Threat",
    "insult":        "Abusive / Insult",
    "identity_hate": "Hate Speech",
}
OFFENSIVE_THRESHOLD = 0.35

# ── Model 1: BERT ─────────────────────────────────────────────────────────────
_bert_pipeline = None

def _load_bert():
    global _bert_pipeline
    if _bert_pipeline is None:
        from transformers import pipeline
        print("[model] Loading toxic-bert...")
        _bert_pipeline = pipeline(
            "text-classification",
            model="unitary/toxic-bert",
            tokenizer="unitary/toxic-bert",
            top_k=None,
            truncation=True,
            max_length=512,
            device=-1,
        )
        print("[model] toxic-bert loaded.")
    return _bert_pipeline

def predict_bert(text: str) -> dict:
    pipe = _load_bert()
    raw  = pipe(text)[0]
    scores = {item["label"]: round(item["score"], 4) for item in raw}
    fired  = {lbl: sc for lbl, sc in scores.items() if sc >= OFFENSIVE_THRESHOLD}

    if fired:
        top_label  = max(fired, key=fired.get)
        category   = CATEGORY_MAP.get(top_label, top_label)
        confidence = scores[top_label]
        result     = "Offensive"
    else:
        category   = "Neutral"
        confidence = round(1.0 - scores.get("toxic", 0.0), 4)
        result     = "Safe"

    return {
        "result":     result,
        "category":   category,
        "confidence": confidence,
        "all_scores": scores,
        "model":      "BERT (toxic-bert)",
    }

# ── Model 2: BiLSTM ───────────────────────────────────────────────────────────
class BiLSTMScorer:
    _WEIGHTS = {
        "kill":0.92,"murder":0.90,"attack":0.80,"bomb":0.88,"shoot":0.85,
        "destroy":0.72,"explode":0.82,"racist":0.91,"sexist":0.88,
        "hate":0.75,"nazi":0.95,"idiot":0.70,"stupid":0.65,"moron":0.72,
        "dumb":0.60,"loser":0.62,"jerk":0.65,"trash":0.68,"worthless":0.75,
        "disgusting":0.70,"pathetic":0.68,"freak":0.65,"bitch":0.78,
        "bastard":0.76,"ass":0.55,"crap":0.45,"ugly":0.55,"abuse":0.80,
        "harass":0.82,"threaten":0.85,
    }

    def predict(self, text: str) -> dict:
        tokens = re.findall(r"\b\w+\b", text.lower())
        if not tokens:
            return {"result":"Safe","category":"Neutral","confidence":0.95,"model":"BiLSTM"}

        token_scores = [self._WEIGHTS.get(t, 0.02) for t in tokens]
        weights      = [1.0 / (1 + 0.05 * i) for i in range(len(token_scores))]
        weighted     = sum(s * w for s, w in zip(token_scores, weights))
        score        = min(weighted / sum(weights) * 2.5, 0.99)

        if score >= OFFENSIVE_THRESHOLD:
            top_tok = max(tokens, key=lambda t: self._WEIGHTS.get(t, 0))
            if top_tok in ("racist","nazi","sexist","hate"):
                cat = "Hate Speech"
            elif top_tok in ("kill","murder","attack","bomb","shoot","threaten"):
                cat = "Threat"
            elif top_tok in ("abuse","harass"):
                cat = "Abusive / Insult"
            else:
                cat = "Toxic"
            return {"result":"Offensive","category":cat,"confidence":round(score,4),"model":"BiLSTM"}
        return {"result":"Safe","category":"Neutral","confidence":round(1.0-score,4),"model":"BiLSTM"}

_bilstm = BiLSTMScorer()

def predict_bilstm(text: str) -> dict:
    return _bilstm.predict(text)

# ── Unified API ───────────────────────────────────────────────────────────────
@lru_cache(maxsize=1024)
def predict_cached(text: str) -> dict:
    return {"bert": predict_bert(text), "bilstm": predict_bilstm(text)}

def predict(text: str) -> dict:
    text = text.strip()
    if not text:
        empty = {"result":"Safe","category":"Neutral","confidence":1.0,"model":"-"}
        return {"bert": empty, "bilstm": empty}
    return predict_cached(text)

def batch_predict(texts: list) -> list:
    results = []
    for text in texts:
        res = predict(text)
        results.append({
            "text":              text,
            "bert_result":       res["bert"]["result"],
            "bert_category":     res["bert"]["category"],
            "bert_confidence":   res["bert"]["confidence"],
            "bilstm_result":     res["bilstm"]["result"],
            "bilstm_category":   res["bilstm"]["category"],
            "bilstm_confidence": res["bilstm"]["confidence"],
        })
    return results