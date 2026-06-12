"""
utils.py - Utility functions for text cleaning, CSV handling, and statistics
"""

import re
import io
import pandas as pd
from typing import Optional


# ── Text Cleaning ─────────────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Basic text normalisation before model inference:
    - Remove URLs
    - Remove excessive whitespace
    - Remove non-printable characters
    """
    text = re.sub(r"http\S+|www\.\S+", "", text)          # remove URLs
    text = re.sub(r"[^\x20-\x7E\n]", " ", text)           # non-printable → space
    text = re.sub(r"\s+", " ", text).strip()               # collapse whitespace
    return text


# ── CSV Handling ──────────────────────────────────────────────────────────────
def load_csv(file_bytes: bytes) -> tuple[pd.DataFrame, Optional[str]]:
    """
    Load a CSV file from raw bytes.
    Returns (DataFrame, error_message).
    error_message is None on success.
    """
    try:
        df = pd.read_csv(io.BytesIO(file_bytes))
        return df, None
    except Exception as e:
        return pd.DataFrame(), f"Failed to read CSV: {e}"


def find_comment_column(df: pd.DataFrame) -> Optional[str]:
    """
    Auto-detect the comment column by checking common column names.
    Returns the column name or None if not found.
    """
    candidates = [
        "comment", "comments", "text", "review", "reviews",
        "message", "messages", "content", "body", "tweet",
    ]
    for col in df.columns:
        if col.strip().lower() in candidates:
            return col
    # Fallback: return the first string-type column
    for col in df.columns:
        if df[col].dtype == object:
            return col
    return None


def extract_comments_from_csv(
    file_bytes: bytes,
    column: Optional[str] = None,
) -> tuple[list[str], Optional[str]]:
    """
    Load CSV and extract comments list.
    Returns (comments_list, error_message).
    """
    df, err = load_csv(file_bytes)
    if err:
        return [], err

    if column is None:
        column = find_comment_column(df)

    if column is None or column not in df.columns:
        available = ", ".join(df.columns.tolist())
        return [], (
            f"Could not find a comment column. "
            f"Available columns: {available}. "
            f"Please rename your comment column to 'comment' or 'text'."
        )

    comments = (
        df[column]
        .dropna()
        .astype(str)
        .apply(clean_text)
        .tolist()
    )
    comments = [c for c in comments if c.strip()]  # remove empty strings
    return comments, None


# ── Statistics ────────────────────────────────────────────────────────────────
def compute_stats(results: list[dict]) -> dict:
    """
    Compute summary statistics from a list of prediction result dicts.
    Each dict must have keys: bert_result, bert_category.
    """
    total     = len(results)
    offensive = [r for r in results if r.get("bert_result") == "Offensive"]
    safe      = [r for r in results if r.get("bert_result") == "Safe"]

    # Category breakdown
    category_counts: dict[str, int] = {}
    for r in offensive:
        cat = r.get("bert_category", "Unknown")
        category_counts[cat] = category_counts.get(cat, 0) + 1

    toxicity_pct = round(len(offensive) / total * 100, 1) if total else 0.0

    # Agreement between BERT and BiLSTM
    agree = sum(
        1 for r in results
        if r.get("bert_result") == r.get("bilstm_result")
    )
    agreement_pct = round(agree / total * 100, 1) if total else 0.0

    return {
        "total":            total,
        "offensive":        len(offensive),
        "safe":             len(safe),
        "toxicity_pct":     toxicity_pct,
        "category_counts":  category_counts,
        "agreement_pct":    agreement_pct,
    }


def results_to_dataframe(results: list[dict]) -> pd.DataFrame:
    """Convert batch prediction results to a display-ready DataFrame."""
    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)

    # Truncate long text for display
    df["display_text"] = df["text"].str[:120].where(
        df["text"].str.len() <= 120,
        df["text"].str[:120] + "…",
    )

    # Reorder columns
    cols = [
        "display_text",
        "bert_result", "bert_category", "bert_confidence",
        "bilstm_result", "bilstm_category", "bilstm_confidence",
    ]
    existing = [c for c in cols if c in df.columns]
    return df[existing].rename(columns={
        "display_text":      "Comment",
        "bert_result":       "BERT Result",
        "bert_category":     "BERT Category",
        "bert_confidence":   "BERT Confidence",
        "bilstm_result":     "BiLSTM Result",
        "bilstm_category":   "BiLSTM Category",
        "bilstm_confidence": "BiLSTM Confidence",
    })