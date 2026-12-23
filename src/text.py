"""Ticket text cleaning, TF-IDF exploration, embeddings, and classification."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from nltk.stem import PorterStemmer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RAW_TICKETS_PATH = Path("data/raw/tickets.csv")
TFIDF_MODEL_PATH = Path("models/ticket_tfidf_v1.pkl")
MLP_MODEL_PATH = Path("models/ticket_mlp_v1.pt")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

_STEMMER = PorterStemmer()
_ENCODER_CACHE: SentenceTransformer | None = None
_CLASSIFIER_CACHE: dict[str, Any] = {}

_ORDER_PHRASE_RE = re.compile(r"\border\s+#?ord\d+\b")  # Matches the full "order #ord000123" phrase, with an optional #.
_ORDER_HASH_RE = re.compile(r"(?:(?<=\s)|^)#ord\d+\b")  # Matches a hashtag order ID at the start or after whitespace.
_ORDER_BARE_RE = re.compile(r"\bord\d+\b")  # Matches a standalone ID such as "ord000123".
_URL_RE = re.compile(r"https?://\S+|www\.\S+")  # Matches links starting with http://, https://, or www.
_MENTION_RE = re.compile(r"@\w+")  # Matches mentions such as @support.
_HASHTAG_RE = re.compile(r"#\w+")  # Matches hashtags such as #late.
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")  # Matches characters other than lowercase a–z and whitespace.


def clean_text(s: str) -> list[str]:
    """Lowercase, strip order refs/URLs/mentions/hashtags/punctuation/digits, and tokenize."""
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    text = s.lower()
    # Strip URLs before order references so order IDs inside URLs cannot split the URL and leave path tokens behind;
    # strip order references before generic hashtags so #ORD000123 is handled by the order rule first.
    text = _URL_RE.sub(" ", text)
    text = _ORDER_PHRASE_RE.sub(" ", text)
    text = _ORDER_HASH_RE.sub(" ", text)
    text = _ORDER_BARE_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    return text.split()


def preprocess(s: str) -> list[str]:
    """Clean text, remove English stop words, and stem tokens with PorterStemmer."""
    tokens = clean_text(s)
    return [_STEMMER.stem(tok) for tok in tokens if tok not in ENGLISH_STOP_WORDS]


def get_encoder() -> SentenceTransformer:
    """Load and cache the CPU all-MiniLM-L6-v2 sentence encoder."""
    global _ENCODER_CACHE
    if _ENCODER_CACHE is None:
        # Try the local Hugging Face cache first to avoid offline Hub retry delays.
        try:
            _ENCODER_CACHE = SentenceTransformer(
                EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True
            )
        except Exception:
            _ENCODER_CACHE = SentenceTransformer(
                EMBEDDING_MODEL_NAME, device="cpu", local_files_only=False
            )
    return _ENCODER_CACHE


def encode_texts(texts: Sequence[str]) -> np.ndarray:
    """Encode texts into 384-dimensional float32 sentence embeddings on CPU."""
    encoder = get_encoder()
    emb = encoder.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    assert arr.shape[1] == EMBEDDING_DIM, f"Expected {EMBEDDING_DIM} columns, got {arr.shape[1]}"
    return arr


def tfidf_manual(
    corpus: Sequence[Sequence[str] | str], doc_index: int, term: str
) -> float:
    """Compute TF-IDF with relative TF and unsmoothed natural-log IDF."""
    if not (0 <= doc_index < len(corpus)):
        raise IndexError(f"doc_index {doc_index} out of range for corpus of size {len(corpus)}")

    tokenized: list[list[str]] = []
    for doc in corpus:
        if isinstance(doc, str):
            tokenized.append([tok.lower() for tok in doc.split()])
        else:
            tokenized.append([str(tok).lower() for tok in doc])

    doc_tokens = tokenized[doc_index]
    if not doc_tokens:
        return 0.0

    # Match the exact lowercased term without stemming the query so absent variants return 0.0.
    target = term.lower()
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
    """Fit TF-IDF + LogisticRegression on preprocessed training tickets and save cleanly."""
    # Fit TfidfVectorizer on pre-joined tokens so the pickled pipeline stores no __main__.preprocess reference.
    train_text = [" ".join(preprocess(t)) for t in train_df["ticket_text"].tolist()]
    test_text = [" ".join(preprocess(t)) for t in test_df["ticket_text"].tolist()]

    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b")),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipe.fit(train_text, train_df["category"].tolist())

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_path)

    test_pred = pipe.predict(test_text)
    test_prob = pipe.predict_proba(test_text)
    metrics = evaluate_predictions(test_df["category"].tolist(), test_pred, labels)
    return {
        "pipeline": pipe,
        "test_pred": test_pred,
        "test_prob": test_prob,
        **metrics,
    }


class TicketMLP(nn.Module):
    """Two-linear-layer PyTorch MLP with ReLU and Dropout for 384-d MiniLM embeddings."""

    def __init__(
        self,
        in_dim: int = EMBEDDING_DIM,
        hidden_dim: int = 128,
        num_classes: int = 6,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_mlp_checkpoint(model_path: Path = MLP_MODEL_PATH) -> tuple[TicketMLP, list[str]]:
    """Load the saved PyTorch MLP checkpoint with weights_only=True."""
    ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
    classes = list(ckpt["classes"])
    mlp = TicketMLP(
        in_dim=int(ckpt["in_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        num_classes=int(ckpt["num_classes"]),
        dropout=float(ckpt["dropout"]),
    )
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()
    return mlp, classes


def train_mlp_classifier(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    labels: list[str],
    model_path: Path = MLP_MODEL_PATH,
    epochs: int = 120,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    dropout: float = 0.2,
    hidden_dim: int = 128,
) -> dict[str, Any]:
    """Encode lightly cleaned tickets with MiniLM and train a PyTorch MLP classifier."""
    train_clean = [" ".join(clean_text(t)) for t in train_df["ticket_text"].tolist()]
    test_clean = [" ".join(clean_text(t)) for t in test_df["ticket_text"].tolist()]

    X_tr_np = encode_texts(train_clean)
    X_te_np = encode_texts(test_clean)
    assert X_tr_np.shape[1] == EMBEDDING_DIM and X_te_np.shape[1] == EMBEDDING_DIM

    label_to_idx = {cat: idx for idx, cat in enumerate(labels)}
    y_tr_np = np.array([label_to_idx[c] for c in train_df["category"].tolist()], dtype=np.int64)
    y_te_np = np.array([label_to_idx[c] for c in test_df["category"].tolist()], dtype=np.int64)

    torch.manual_seed(42)
    np.random.seed(42)

    X_tr = torch.tensor(X_tr_np, dtype=torch.float32)
    y_tr = torch.tensor(y_tr_np, dtype=torch.long)
    X_te = torch.tensor(X_te_np, dtype=torch.float32)

    model = TicketMLP(
        in_dim=EMBEDDING_DIM,
        hidden_dim=hidden_dim,
        num_classes=len(labels),
        dropout=dropout,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    loss_history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(X_tr)
        loss = criterion(logits, y_tr)
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            loss_history.append({"epoch": epoch, "train_loss": float(loss.item())})

    model.eval()
    with torch.no_grad():
        train_logits = model(X_tr)
        train_loss_final = float(criterion(train_logits, y_tr).item())
        train_pred_idx = torch.argmax(train_logits, dim=1).cpu().numpy()

        test_logits = model(X_te)
        test_loss_final = float(
            criterion(test_logits, torch.tensor(y_te_np, dtype=torch.long)).item()
        )
        test_probs = torch.softmax(test_logits, dim=1).cpu().numpy()
        test_pred_idx = np.argmax(test_probs, axis=1)

    train_pred = [labels[i] for i in train_pred_idx]
    test_pred = [labels[i] for i in test_pred_idx]
    train_macro_f1 = float(
        f1_score(train_df["category"].tolist(), train_pred, labels=labels, average="macro")
    )
    metrics = evaluate_predictions(test_df["category"].tolist(), test_pred, labels)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": list(labels),
            "in_dim": EMBEDDING_DIM,
            "hidden_dim": hidden_dim,
            "num_classes": len(labels),
            "dropout": dropout,
        },
        model_path,
    )

    # Verify the checkpoint reloads cleanly under PyTorch 2.6+ weights_only=True with matching probabilities.
    reloaded, reloaded_classes = load_mlp_checkpoint(model_path)
    with torch.no_grad():
        reloaded_probs = torch.softmax(reloaded(X_te), dim=1).cpu().numpy()
    assert reloaded_classes == labels
    assert np.allclose(test_probs, reloaded_probs, rtol=0.0, atol=1e-7)

    return {
        "model": model,
        "classes": labels,
        "loss_history": pd.DataFrame(loss_history),
        "train_loss_final": train_loss_final,
        "test_loss_final": test_loss_final,
        "train_macro_f1": train_macro_f1,
        "test_pred": test_pred,
        "test_prob": test_probs,
        **metrics,
    }


def _get_routing_classifier() -> tuple[str, Any]:
    """Load and cache the chosen routing classifier (MiniLM MLP)."""
    if "kind" not in _CLASSIFIER_CACHE:
        mlp, classes = load_mlp_checkpoint(MLP_MODEL_PATH)
        _CLASSIFIER_CACHE["kind"] = "mlp"
        _CLASSIFIER_CACHE["model"] = mlp
        _CLASSIFIER_CACHE["classes"] = classes
    return _CLASSIFIER_CACHE["kind"], _CLASSIFIER_CACHE


def classify_ticket(text: str) -> tuple[str, float]:
    """Classify a ticket string and return (category, confidence) using the chosen model."""
    cleaned = " ".join(clean_text(text))
    if not cleaned:
        return "app_or_account", 0.0
    _, cache = _get_routing_classifier()
    emb = encode_texts([cleaned])
    mlp: TicketMLP = cache["model"]
    classes: list[str] = cache["classes"]
    with torch.no_grad():
        probs = torch.softmax(mlp(torch.tensor(emb, dtype=torch.float32)), dim=1)[0].cpu().numpy()
    best_idx = int(np.argmax(probs))
    return str(classes[best_idx]), float(probs[best_idx])


def main() -> None:
    """Run all Part C checks, train both classifiers, compare, and print errors."""
    df = pd.read_csv(RAW_TICKETS_PATH)
    for raw in df["ticket_text"].tolist():
        toks = clean_text(raw)
        joined = " ".join(toks)
        assert not re.search(r"https?://|www\.|@|#|ord\d+|\d|[!.,?;:\"'()\-]", joined), (
            f"Residual forbidden text in: {joined!r}"
        )
    assert clean_text("my order is late") == ["my", "order", "is", "late"]
    assert clean_text("late order #ORD000123") == ["late"]
    assert clean_text("https://example.com/support/ORD000123/details") == []

    stats = compute_corpus_stats(df)
    labels = sorted(df["category"].unique().tolist())
    train_df, test_df = split_tickets(df)
    train_clean_set = {" ".join(clean_text(t)) for t in train_df["ticket_text"].tolist()}
    exact_overlap = sum(
        1 for t in test_df["ticket_text"].tolist() if " ".join(clean_text(t)) in train_clean_set
    )
    tfidf_res = train_tfidf_classifier(train_df, test_df, labels)
    mlp_res = train_mlp_classifier(train_df, test_df, labels)

    print("All 900 tickets passed clean_text audit.")
    print("\n=== CLASS BALANCE ===")
    print(stats["class_counts"].to_string())
    print("\n=== BoW & TF-IDF MATRICES ===")
    print("BoW vocab:", stats["bow_vocab_size"], "shape:", stats["bow_shape"], f"zeros: {stats['bow_zero_pct']:.2f}%")
    print("TF-IDF vocab:", stats["tfidf_vocab_size"], "shape:", stats["tfidf_shape"], f"zeros: {stats['tfidf_zero_pct']:.2f}%")
    print("\n=== MANUAL TF-IDF EXAMPLE ===")
    print("Index:", stats["example_idx"], "Ticket ID:", stats["example_ticket_id"])
    print(
        f"tf={stats['example_refund_count']}/{stats['example_total_terms']}={stats['example_tf_refund']:.6f}, "
        f"idf=ln(900/{stats['example_df_refund']})={stats['example_idf_refund']:.6f}, "
        f"tfidf={stats['example_manual_refund']:.6f}"
    )
    print("Top 5 terms:", [(t, round(v, 6)) for t, v in stats["example_top5"]])
    print(f"\nSplit overlap: {exact_overlap} of {len(test_df)} test tickets match a training cleaned text.")
    print(f"\n=== CLASSIFIER 1: TF-IDF + LR (macro-F1={tfidf_res['macro_f1']:.4f}) ===")
    print(tfidf_res["per_class"].round(4).to_string(index=False))
    print("\nTF-IDF Confusion Matrix:")
    print(tfidf_res["confusion_matrix"].to_string())

    print(f"\n=== CLASSIFIER 2: MiniLM + PyTorch MLP (macro-F1={mlp_res['macro_f1']:.4f}) ===")
    print(
        f"Train macro-F1: {mlp_res['train_macro_f1']:.4f} | Train loss: {mlp_res['train_loss_final']:.4f} "
        f"| Test loss: {mlp_res['test_loss_final']:.4f}"
    )
    print("\nTraining loss every 10 epochs:")
    print(mlp_res["loss_history"].round(4).to_string(index=False))
    print("\nPer-class metrics:")
    print(mlp_res["per_class"].round(4).to_string(index=False))
    print("\nMLP Confusion Matrix:")
    print(mlp_res["confusion_matrix"].to_string())

    comp = pd.DataFrame(
        {
            "category": labels,
            "tfidf_f1": tfidf_res["per_class"]["f1"].round(4),
            "mlp_f1": mlp_res["per_class"]["f1"].round(4),
        }
    )
    print("\n=== F1 COMPARISON ===")
    print(comp.to_string(index=False))
    print(f"Macro-F1 -> TF-IDF: {tfidf_res['macro_f1']:.4f} | MiniLM MLP: {mlp_res['macro_f1']:.4f}")

    print("\n=== MISCLASSIFIED TEST TICKETS ===")
    for model_name, preds in [("MiniLM MLP", mlp_res["test_pred"]), ("TF-IDF + LR", tfidf_res["test_pred"])]:
        print(f"\n-- Errors by {model_name} --")
        for i, (true_c, pred_c) in enumerate(zip(test_df["category"].tolist(), preds)):
            if true_c != pred_c:
                print(
                    f"{test_df.iloc[i]['ticket_id']} | true={true_c} | pred={pred_c} | "
                    f"text={test_df.iloc[i]['ticket_text']}"
                )


if __name__ == "__main__":
    main()
