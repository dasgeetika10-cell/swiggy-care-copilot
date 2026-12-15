"""Ticket text cleaning, TF-IDF exploration, and classification for Swiggy Care Copilot."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer

RAW_TICKETS_PATH = Path("data/raw/tickets.csv")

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

    # Pick a representative ticket containing 'refund' for manual step-by-step arithmetic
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


def main() -> None:
    """Verify cleaning invariants and print corpus exploration stats."""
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
    print("All 900 tickets passed clean_text audit.")
    print("\n=== CLASS BALANCE ===")
    print(stats["class_counts"].to_string())
    print("\n=== BoW & TF-IDF MATRICES ===")
    print("BoW vocab:", stats["bow_vocab_size"], "shape:", stats["bow_shape"], f"zeros: {stats['bow_zero_pct']:.2f}%")
    print("TF-IDF vocab:", stats["tfidf_vocab_size"], "shape:", stats["tfidf_shape"], f"zeros: {stats['tfidf_zero_pct']:.2f}%")
    print("\n=== MANUAL TF-IDF EXAMPLE ===")
    print("Index:", stats["example_idx"], "Ticket ID:", stats["example_ticket_id"])
    print("Raw:", stats["example_raw"])
    print("Preprocessed:", stats["example_tokens"])
    print(
        f"tf={stats['example_refund_count']}/{stats['example_total_terms']}={stats['example_tf_refund']:.6f}, "
        f"idf=ln(900/{stats['example_df_refund']})={stats['example_idf_refund']:.6f}, "
        f"tfidf={stats['example_manual_refund']:.6f}"
    )
    print("Top 5 terms:", [(t, round(v, 6)) for t, v in stats["example_top5"]])


if __name__ == "__main__":
    main()
