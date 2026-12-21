"""Session memory with conversation buffer, guarded key facts, and MiniLM vector recall."""
from __future__ import annotations

import re
from typing import Any

from src.rag import cosine_sim
from src.text import encode_texts

MAX_CONTEXT_TOKENS = 150

SUPPORTED_CITIES = {
    "Bengaluru",
    "Mumbai",
    "Delhi",
    "Hyderabad",
    "Pune",
    "Chennai",
    "Jaipur",
    "Lucknow",
    "Indore",
    "Coimbatore",
}

_NAME_RE = re.compile(r"\b(?i:my name is|i am)\s+([A-Z][a-z]+)\b")
_CITY_RE = re.compile(r"\bfrom\s+([A-Za-z-]+)\b", re.IGNORECASE)
_DISALLOWED_NAMES = {
    "waiting",
    "late",
    "sorry",
    "calling",
    "checking",
    "asking",
    "confused",
    "unable",
    "from",
}


class Memory:
    """Three-part session memory: buffer, key facts, and user-turn vector recall."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        self.max_context_tokens = max_context_tokens
        self.buffer: list[dict[str, str]] = []
        self.facts: dict[str, Any] = {}
        self.vectors: list[dict[str, Any]] = []
        self.user_turn_count: int = 0
        self.last_meta: dict[str, Any] = {}

    def get_fact(self, key: str, default: Any = None) -> Any:
        """Read a key fact safely with .get() and a default."""
        return self.facts.get(key, default)

    def update_facts(self, user_text: str, verified_order_id: str | None = None) -> None:
        """Extract name, supported city, and verified last order ID without corrupting valid facts."""
        if isinstance(user_text, str) and user_text.strip():
            name_match = _NAME_RE.search(user_text)
            if name_match:
                cand_name = name_match.group(1).strip()
                if cand_name.lower() not in _DISALLOWED_NAMES:
                    self.facts["name"] = cand_name

            city_match = _CITY_RE.search(user_text)
            if city_match:
                cand_city = city_match.group(1).strip().title()
                if cand_city in SUPPORTED_CITIES:
                    self.facts["city"] = cand_city

        if verified_order_id:
            self.facts["last_order_id"] = verified_order_id

    def add_turn(self, user_text: str, ai_text: str, store_vector: bool = True) -> None:
        """Append user and AI messages to the buffer and optionally index user turn embedding."""
        self.buffer.append({"role": "user", "text": user_text})
        self.buffer.append({"role": "AI", "text": ai_text})
        if store_vector and isinstance(user_text, str) and user_text.strip():
            self.user_turn_count += 1
            vec = encode_texts([user_text.strip()])[0]
            self.vectors.append(
                {
                    "turn": self.user_turn_count,
                    "text": user_text.strip(),
                    "vector": vec,
                }
            )

    def recall(self, query: str, k: int = 2) -> list[dict[str, Any]]:
        """Return the top-k most similar past user turns by cosine similarity."""
        if not self.vectors or not isinstance(query, str) or not query.strip():
            return []
        q_vec = encode_texts([query.strip()])[0]
        scored = [
            {
                "turn": int(entry["turn"]),
                "text": str(entry["text"]),
                "score": float(cosine_sim(q_vec, entry["vector"])),
            }
            for entry in self.vectors
        ]
        scored.sort(key=lambda r: (-r["score"], r["turn"]))
        return scored[:k]

    def history_for_prompt(self) -> list[dict[str, str]]:
        """Return the most recent complete turns fitting within MAX_CONTEXT_TOKENS words."""
        if not self.buffer:
            return []

        # Group buffer into complete (user, AI) turns when paired, preserving order.
        turns: list[list[dict[str, str]]] = []
        i = 0
        while i < len(self.buffer):
            if i + 1 < len(self.buffer) and self.buffer[i]["role"] == "user" and self.buffer[i + 1]["role"] == "AI":
                turns.append([self.buffer[i], self.buffer[i + 1]])
                i += 2
            else:
                turns.append([self.buffer[i]])
                i += 1

        selected_turns: list[list[dict[str, str]]] = []
        total_words = 0
        for turn_msgs in reversed(turns):
            turn_words = sum(len(m["text"].split()) for m in turn_msgs)
            if total_words + turn_words <= self.max_context_tokens:
                selected_turns.append(turn_msgs)
                total_words += turn_words
            else:
                break

        selected_turns.reverse()
        return [msg for turn_msgs in selected_turns for msg in turn_msgs]

    @staticmethod
    def count_words(messages: list[dict[str, str]]) -> int:
        """Count whitespace-separated words across a list of buffered messages."""
        return sum(len(m["text"].split()) for m in messages)

    def format_facts_summary(self) -> str:
        """Format known key facts into a concise natural-language summary."""
        name = self.get_fact("name")
        city = self.get_fact("city")
        order_id = self.get_fact("last_order_id")
        parts: list[str] = []
        if name:
            parts.append(f"Customer name is {name}.")
        if city:
            parts.append(f"Customer city is {city}.")
        if order_id:
            parts.append(f"Last discussed order ID is {order_id}.")
        if not parts:
            return "No customer facts or order ID have been saved in this session yet."
        return " ".join(parts)
