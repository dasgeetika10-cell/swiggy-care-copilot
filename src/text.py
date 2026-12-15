"""Ticket text cleaning, TF-IDF exploration, and classification for Swiggy Care Copilot."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RAW_TICKETS_PATH = Path("data/raw/tickets.csv")
TFIDF_MODEL_PATH = Path("models/ticket_tfidf_v1.pkl")

_STEMMER = PorterStemmer()

_ORDER_PHRASE_RE = re.compile(r"\border\s+#?ord\d+\b")
_ORDER_HASH_RE = re.compile(r"(?:(?<=\s)|^)#ord\d+\b")
_ORDER_BARE_RE = re.compile(r"\bord\d+\b")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(s: str) -> list[str]:
    """Lowercase, strip order refs/URLs/mentions/hashtags/punctuation/digits, and tokenize."""
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    text = s.lower()
    text = _ORDER_PHRASE_RE.sub(" ", text)
    text = _ORDER_HASH_RE.sub(" ", text)
    text = _ORDER_BARE_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    return text.split()


def preprocess(s: str) -> list[str]:
    """Clean text, remove English stop words, and stem tokens with PorterStemmer."""
    tokens = clean_text(s)
    return [_STEMMER.stem(tok) for tok in tokens if tok not in ENGLISH_STOP_WORDS]


def tfidf_manual(
    corpus: Sequence[Sequence[str] | str], doc_index: int, term: str
) -> float:
    """Compute TF-IDF with relative TF and unsmoothed natural-log IDF."""
    if not (0 <= doc_index < len(corpus)):
        raise IndexError(f"doc_index {doc_index} out of range for corpus of size {len(corpus)}")

    tokenized: list[list[str]] = []
    for doc in corpus:
        if isinstance(doc, str):
            tokenized.append(doc.split())
        else:
            tokenized.append(list(doc))

    doc_tokens = tokenized[doc_index]
    if not doc_tokens:
        return 0.0

    term_norm = _STEMMER.stem(term.lower()) if term.lower() not in doc_tokens else term.lower()
    if term in doc_tokens:
        target = term
    elif term.lower() in doc_tokens:
        target = term.lower()
    else:
        target = term_norm

    tf = doc_tokens.count(target) / len(doc_tokens)
    if tf == 0.0:
        return 0.0

    docs_with_term = sum(1 for d in tokenized if target in d)
    if docs_with_term == 0:
        return 0.0
    idf = math.log(len(tokenized) / docs_with_term)
    return float(tf * idf)


def compute_corpus_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Compute class balance, BoW/TF-IDF matrix statistics, and manual TF-IDF example."""
    preprocessed_docs = [preprocess(t) for t in df["ticket_text"].tolist()]
    joined_docs = [" ".join(toks) for toks in preprocessed_docs]

    bow_vec = CountVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b")
    bow_mat = bow_vec.fit_transform(joined_docs)

    tfidf_vec = TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b")
    tfidf_mat = tfidf_vec.fit_transform(joined_docs)

    bow_total = bow_mat.shape[0] * bow_mat.shape[1]
    tfidf_total = tfidf_mat.shape[0] * tfidf_mat.shape[1]
    bow_zero_pct = 100.0 * (1.0 - bow_mat.nnz / bow_total)
    tfidf_zero_pct = 100.0 * (1.0 - tfidf_mat.nnz / tfidf_total)

    refund_indices = [i for i, toks in enumerate(preprocessed_docs) if "refund" in toks]
    doc_idx = refund_indices[0]
    doc_toks = preprocessed_docs[doc_idx]
    term_counts = Counter(doc_toks)
    n_docs = len(preprocessed_docs)
    df_refund = sum(1 for d in preprocessed_docs if "refund" in d)
    tf_refund = doc_toks.count("refund") / len(doc_toks)
    idf_refund = math.log(n_docs / df_refund)
    manual_val = tfidf_manual(preprocessed_docs, doc_idx, "refund")

    scored_terms = sorted(
        ((t, tfidf_manual(preprocessed_docs, doc_idx, t)) for t in set(doc_toks)),
        key=lambda x: (-x[1], x[0]),
    )

    return {
        "class_counts": df["category"].value_counts().sort_index(),
        "preprocessed_docs": preprocessed_docs,
        "bow_vocab_size": len(bow_vec.vocabulary_),
        "bow_shape": bow_mat.shape,
        "bow_zero_pct": bow_zero_pct,
        "tfidf_vocab_size": len(tfidf_vec.vocabulary_),
        "tfidf_shape": tfidf_mat.shape,
        "tfidf_zero_pct": tfidf_zero_pct,
        "example_idx": doc_idx,
        "example_ticket_id": str(df.iloc[doc_idx]["ticket_id"]),
        "example_raw": str(df.iloc[doc_idx]["ticket_text"]),
        "example_tokens": doc_toks,
        "example_total_terms": len(doc_toks),
        "example_refund_count": term_counts["refund"],
        "example_df_refund": df_refund,
        "example_tf_refund": tf_refund,
        "example_idf_refund": idf_refund,
        "example_manual_refund": manual_val,
        "example_top5": scored_terms[:5],
    }


def split_tickets(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create the deterministic stratified 80/20 split (720 train / 180 test)."""
    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["category"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def evaluate_predictions(
    y_true: Sequence[str], y_pred: Sequence[str], labels: list[str]
) -> dict[str, Any]:
    """Compute per-class precision/recall/F1, macro-F1, and 6x6 confusion matrix."""
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = pd.DataFrame(
        [
            {
                "category": cat,
                "precision": float(report[cat]["precision"]),
                "recall": float(report[cat]["recall"]),
                "f1": float(report[cat]["f1-score"]),
                "support": int(report[cat]["support"]),
            }
            for cat in labels
        ]
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    return {"per_class": per_class, "macro_f1": macro_f1, "confusion_matrix": cm_df}


def train_tfidf_classifier(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    labels: list[str],
    model_path: Path = TFIDF_MODEL_PATH,
) -> dict[str, Any]:
    """Fit TF-IDF + LogisticRegression on training tickets only and save pipeline."""
    pipe = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    tokenizer=preprocess,
                    preprocessor=None,
                    lowercase=False,
                    token_pattern=None,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipe.fit(train_df["ticket_text"].tolist(), train_df["category"].tolist())

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)

    test_pred = pipe.predict(test_df["ticket_text"].tolist())
    test_prob = pipe.predict_proba(test_df["ticket_text"].tolist())
    metrics = evaluate_predictions(test_df["category"].tolist(), test_pred, labels)
    return {
        "pipeline": pipe,
        "test_pred": test_pred,
        "test_prob": test_prob,
        **metrics,
    }


def main() -> None:
    """Verify cleaning invariants, corpus exploration stats, and Classifier 1 evaluation."""
    df = pd.read_csv(RAW_TICKETS_PATH)
    for raw in df["ticket_text"].tolist():
        toks = clean_text(raw)
        joined = " ".join(toks)
        assert not re.search(r"https?://|www\.|@|#|ord\d+|\d|[!.,?;:\"'()\-]", joined), (
            f"Residual forbidden text in: {joined!r}"
        )
    assert clean_text("my order is late") == ["my", "order", "is", "late"]
    assert clean_text("late order #ORD000123") == ["late"]

    stats = compute_corpus_stats(df)
    labels = sorted(df["category"].unique().tolist())
    train_df, test_df = split_tickets(df)
    tfidf_res = train_tfidf_classifier(train_df, test_df, labels)

    print("All 900 tickets passed clean_text audit.")
    print("Split sizes -> train:", len(train_df), "| test:", len(test_df))
    print(f"\n=== CLASSIFIER 1: TF-IDF + LOGISTIC REGRESSION (macro-F1={tfidf_res['macro_f1']:.4f}) ===")
    print(tfidf_res["per_class"].round(4).to_string(index=False))
    print("\nConfusion Matrix (rows=true, cols=pred):")
    print(tfidf_res["confusion_matrix"].to_string())


if __name__ == "__main__":
    main()
