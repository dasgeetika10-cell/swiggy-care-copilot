"""Policy handbook chunking, cosine retrieval, and baseline evaluation."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src.text import EMBEDDING_DIM, encode_texts

POLICIES_PATH = Path("data/raw/policies.md")
POLICY_STORE_PATH = Path("data/processed/policy_chunks.jsonl")

_SECTION_HEADER_RE = re.compile(r"^##\s+(P\d{2})\s+-\s+(.+)$", re.MULTILINE)
_WORD_RE = re.compile(r"[a-z0-9]+")

_DEFAULT_STORE_CACHE: list[dict[str, Any]] | None = None

IN_SCOPE_QUESTIONS: list[tuple[int, str, str]] = [
    (1, "My food reached after an hour, do I get anything for the wait?", "P01"),
    (2, "How long until the money is back in my bank account after cancelling?", "P02"),
    (3, "They forgot to include my raita", "P03"),
    (4, "The biryani was stone cold and soggy when it arrived", "P04"),
    (5, "Amount debited from my UPI but the order did not go through", "P05"),
    (6, "Can I pay by cash for a 3000 rupee order?", "P06"),
    (7, "I changed my mind right after placing the order, any charge?", "P07"),
    (8, "Can I use two coupons together?", "P08"),
    (9, "I got a new SIM and need to update my registered number", "P09"),
    (10, "The app freezes whenever I open the cart", "P10"),
    (11, "Do Gold members pay delivery fee on small orders?", "P11"),
    (12, "Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_QUESTIONS: list[str] = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def chunk_by_section(handbook_text: str) -> list[dict[str, Any]]:
    """Split the policy handbook into one chunk per headed section (P01..P12)."""
    matches = list(_SECTION_HEADER_RE.finditer(handbook_text))
    chunks: list[dict[str, Any]] = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(handbook_text)
        section_text = handbook_text[start:end].strip()
        chunks.append(
            {
                "chunk_id": match.group(1),
                "title": match.group(2).strip(),
                "text": section_text,
                "start": start,
                "end": end,
            }
        )
    return chunks


def chunk_fixed_size(
    handbook_text: str, chunk_size: int = 200, section_chunks: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Split the full handbook into contiguous fixed-character chunks with span overlap IDs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if section_chunks is None:
        section_chunks = chunk_by_section(handbook_text)

    chunks: list[dict[str, Any]] = []
    for i, start in enumerate(range(0, len(handbook_text), chunk_size), start=1):
        end = min(start + chunk_size, len(handbook_text))
        # Determine which P01..P12 sections overlap this character span for evaluation.
        overlapping = [
            sec["chunk_id"]
            for sec in section_chunks
            if start < sec["end"] and end > sec["start"]
        ]
        chunks.append(
            {
                "chunk_id": f"F{i:02d}",
                "text": handbook_text[start:end],
                "start": start,
                "end": end,
                "overlapping_ids": overlapping,
            }
        )
    return chunks


def cosine_sim(a: Any, b: Any) -> float:
    """Compute cosine similarity from dot product and L2 norms, returning 0.0 on zero norm."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def build_embedded_store(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Embed chunk texts with all-MiniLM-L6-v2 and attach 384-d vectors."""
    vectors = encode_texts([c["text"] for c in chunks])
    assert vectors.shape == (len(chunks), EMBEDDING_DIM)
    store: list[dict[str, Any]] = []
    for chunk, vec in zip(chunks, vectors):
        rec = dict(chunk)
        rec["vector"] = [float(x) for x in vec]
        store.append(rec)
    return store


def save_section_store(store: list[dict[str, Any]], path: Path = POLICY_STORE_PATH) -> None:
    """Persist the section-chunk store as plain JSON Lines under data/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in store:
            payload = {
                "chunk_id": rec["chunk_id"],
                "text": rec["text"],
                "vector": rec["vector"],
            }
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_section_store(path: Path = POLICY_STORE_PATH) -> list[dict[str, Any]]:
    """Load and cache the persisted section-chunk JSONL store once per process."""
    global _DEFAULT_STORE_CACHE
    if path == POLICY_STORE_PATH and _DEFAULT_STORE_CACHE is not None:
        return _DEFAULT_STORE_CACHE

    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if path == POLICY_STORE_PATH:
        _DEFAULT_STORE_CACHE = records
    return records


def retrieve(
    query: str, k: int = 3, store: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks by descending cosine similarity with deterministic tie-breaking."""
    active_store = load_section_store() if store is None else store
    q_vec = encode_texts([query])[0]
    scored: list[dict[str, Any]] = []
    for rec in active_store:
        score = cosine_sim(q_vec, rec["vector"])
        item = {
            "chunk_id": rec["chunk_id"],
            "text": rec["text"],
            "score": float(score),
        }
        if "overlapping_ids" in rec:
            item["overlapping_ids"] = list(rec["overlapping_ids"])
        scored.append(item)

    scored.sort(key=lambda r: (-r["score"], r["chunk_id"]))
    return scored[:k]


def _content_words(text: str) -> set[str]:
    """Lowercase, tokenize words, and remove English stop words."""
    return {tok for tok in _WORD_RE.findall(text.lower()) if tok not in ENGLISH_STOP_WORDS}


def keyword_retrieve(
    query: str, k: int = 3, store: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Score chunks by overlapping non-stopword query words and return top-k descending."""
    active_store = load_section_store() if store is None else store
    q_words = _content_words(query)
    scored: list[dict[str, Any]] = []
    for rec in active_store:
        c_words = _content_words(rec["text"])
        overlap = len(q_words & c_words)
        scored.append(
            {
                "chunk_id": rec["chunk_id"],
                "text": rec["text"],
                "score": float(overlap),
            }
        )
    scored.sort(key=lambda r: (-r["score"], r["chunk_id"]))
    return scored[:k]


def verify_cosine_implementation(vectors: np.ndarray) -> float:
    """Verify cosine_sim matches sklearn cosine_similarity within 1e-6 on >= 20 pairs."""
    rng = np.random.default_rng(42)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(12):
        pairs.append((vectors[i], vectors[(i + 1) % len(vectors)]))
    for _ in range(12):
        pairs.append((rng.normal(size=EMBEDDING_DIM), rng.normal(size=EMBEDDING_DIM)))

    max_diff = 0.0
    for a, b in pairs:
        ours = cosine_sim(a, b)
        theirs = float(cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0])
        max_diff = max(max_diff, abs(ours - theirs))

    assert len(pairs) >= 20
    assert cosine_sim(np.zeros(EMBEDDING_DIM), vectors[0]) == 0.0
    assert max_diff <= 1e-6, f"cosine_sim exceeded 1e-6 tolerance: {max_diff}"
    return max_diff


def evaluate_retrieval_methods(
    section_store: list[dict[str, Any]], fixed_store: list[dict[str, Any]]
) -> dict[str, Any]:
    """Evaluate section embeddings, fixed-size embeddings, and keyword baseline on 12 questions."""
    rows: list[dict[str, Any]] = []
    hits = {
        "section_hit1": 0,
        "section_hit3": 0,
        "fixed_hit1": 0,
        "fixed_hit3": 0,
        "keyword_hit1": 0,
        "keyword_hit3": 0,
    }

    for qnum, question, expected in IN_SCOPE_QUESTIONS:
        sec_top = retrieve(question, k=3, store=section_store)
        fix_top = retrieve(question, k=3, store=fixed_store)
        kw_top = keyword_retrieve(question, k=3, store=section_store)

        sec_ids = [r["chunk_id"] for r in sec_top]
        fix_overlaps = [r.get("overlapping_ids", []) for r in fix_top]
        kw_ids = [r["chunk_id"] for r in kw_top]

        if sec_ids[0] == expected:
            hits["section_hit1"] += 1
        if expected in sec_ids:
            hits["section_hit3"] += 1
        if expected in fix_overlaps[0]:
            hits["fixed_hit1"] += 1
        if any(expected in ov for ov in fix_overlaps):
            hits["fixed_hit3"] += 1
        if kw_ids[0] == expected:
            hits["keyword_hit1"] += 1
        if expected in kw_ids:
            hits["keyword_hit3"] += 1

        rows.append(
            {
                "qnum": qnum,
                "question": question,
                "expected": expected,
                "section_top1": sec_ids[0],
                "section_score1": round(sec_top[0]["score"], 4),
                "fixed_top1": f"{fix_top[0]['chunk_id']} ({','.join(fix_overlaps[0])})",
                "fixed_score1": round(fix_top[0]["score"], 4),
                "keyword_top1": kw_ids[0],
                "keyword_score1": int(kw_top[0]["score"]),
            }
        )

    return {"per_question": rows, "hits": hits}


def main() -> None:
    """Build policy stores, verify cosine_sim, and print retrieval evaluation tables."""
    global _DEFAULT_STORE_CACHE
    handbook_text = POLICIES_PATH.read_text(encoding="utf-8")
    sec_chunks = chunk_by_section(handbook_text)
    fix_chunks = chunk_fixed_size(handbook_text, chunk_size=200, section_chunks=sec_chunks)
    assert len(sec_chunks) == 12, f"Expected 12 section chunks, got {len(sec_chunks)}"

    sec_store = build_embedded_store(sec_chunks)
    fix_store = build_embedded_store(fix_chunks)
    save_section_store(sec_store, POLICY_STORE_PATH)
    _DEFAULT_STORE_CACHE = None

    sec_vecs = np.array([r["vector"] for r in sec_store], dtype=np.float64)
    max_cos_diff = verify_cosine_implementation(sec_vecs)

    print("Section chunks:", len(sec_chunks), "| Fixed 200-char chunks:", len(fix_chunks))
    print(f"cosine_sim max abs error vs sklearn (24 pairs): {max_cos_diff:.3e}")

    print("\n=== SAMPLE FIXED-SIZE CHUNKS (MID-WORD / MID-SENTENCE CUTS) ===")
    for fc in fix_chunks[:5]:
        print(f"{fc['chunk_id']} [{fc['start']}:{fc['end']}] overlaps={fc['overlapping_ids']}: {fc['text']!r}")

    eval_res = evaluate_retrieval_methods(sec_store, fix_store)
    print("\n=== 12-QUESTION RETRIEVAL COMPARISON ===")
    for r in eval_res["per_question"]:
        print(
            f"Q{r['qnum']:02d} (exp={r['expected']}): "
            f"sec={r['section_top1']}({r['section_score1']:.4f}) | "
            f"fix={r['fixed_top1']}({r['fixed_score1']:.4f}) | "
            f"kw={r['keyword_top1']}({r['keyword_score1']})"
        )

    h = eval_res["hits"]
    n = len(IN_SCOPE_QUESTIONS)
    print("\n=== HIT@1 AND HIT@3 SUMMARY ===")
    for label, k1, k3 in [
        ("Section Embeddings", "section_hit1", "section_hit3"),
        ("Fixed-Size Embeddings (200 chars)", "fixed_hit1", "fixed_hit3"),
        ("Keyword Baseline", "keyword_hit1", "keyword_hit3"),
    ]:
        print(
            f"{label:35s} | Hit@1: {h[k1]:2d}/{n} ({100*h[k1]/n:6.2f}%) "
            f"| Hit@3: {h[k3]:2d}/{n} ({100*h[k3]/n:6.2f}%)"
        )

    print("\n=== OUT-OF-SCOPE TOP-1 SCORES (SECTION STORE) ===")
    for q in OUT_OF_SCOPE_QUESTIONS:
        top1 = retrieve(q, k=1)[0]
        print(f"OOS: {q!r} -> {top1['chunk_id']} ({top1['score']:.4f})")


if __name__ == "__main__":
    main()
