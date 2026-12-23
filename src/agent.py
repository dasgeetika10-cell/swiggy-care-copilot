"""Rule-driven care agent combining classification, tools, memory, and grounded mock LLM."""
from __future__ import annotations

import re
from typing import Any

from src.llm import MIN_SCORE, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

_ID_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])#?(?:ORD[-_A-Za-z0-9]*|ord[-_0-9][A-Za-z0-9_-]*)(?![A-Za-z0-9])"
)
_VALID_ORDER_RE = re.compile(r"^ORD[0-9]{6}$")
_IGNORED_WORDS = {"order", "orders", "ordered", "ordering", "ordinary"}

_RISK_WORDS = ("risk", "refund risk", "probability", "likely")
_RISK_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in _RISK_WORDS) + r")\b"
)
_COMP_FOLLOWUP_WORDS = ("compensation", "compensate", "credit", "what do i get", "late", "delay")
_QUESTION_RECALL_PATTERNS = (
    "what did i ask",
    "asked earlier",
    "earlier question",
    "previously asked",
    "earlier about",
)
_FACT_RECALL_PATTERNS = (
    "what is my name",
    "who am i",
    "which order",
    "what order",
    "my city",
    "where am i from",
    "remind me",
)
_POLICY_HINT_WORDS = (
    "policy",
    "policies",
    "timeline",
    "timelines",
    "refund",
    "refunds",
    "promo",
    "promos",
    "coupon",
    "coupons",
    "discount",
    "discounts",
    "cancel",
    "cancelled",
    "canceled",
    "cancellation",
    "cash on delivery",
    "cod",
    "gold",
    "free delivery",
    "mobile number",
    "registered",
    "app",
    "froze",
    "freeze",
    "freezes",
    "freezing",
    "crash",
    "crashes",
    "crashing",
    "blank screen",
    "otp",
    "missing",
    "wrong item",
    "wrong items",
    "cold",
    "stale",
    "spilled",
    "unhygienic",
    "debited",
    "deducted",
    "upi",
    "card",
    "wallet",
    "bank account",
    "escalate",
    "escalated",
    "escalation",
)
_POLICY_HINT_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in _POLICY_HINT_WORDS) + r")\b"
)


def _has_policy_hint(lower_msg: str) -> bool:
    """Match whole-word/phrase policy cues so substrings like 'apple' do not match 'app'."""
    return bool(_POLICY_HINT_RE.search(lower_msg))


def extract_order_id_candidates(message: str) -> tuple[list[str], list[str]]:
    """Detect ID-like tokens from raw message and split into valid vs malformed order IDs."""
    valid: list[str] = []
    malformed: list[str] = []
    for raw in _ID_CANDIDATE_RE.findall(message):
        cand = raw.lstrip("#").rstrip(".,!?;:")
        if cand.lower() in _IGNORED_WORDS:
            continue
        if _VALID_ORDER_RE.match(cand):
            if cand not in valid:
                valid.append(cand)
        else:
            if cand not in malformed:
                malformed.append(cand)
    return valid, malformed


def _is_greeting_intro(lower_msg: str) -> bool:
    """Detect pure greeting/self-introduction messages with no policy or order request."""
    has_greet = any(
        lower_msg.startswith(p) or f" {p}" in lower_msg
        for p in ("hi", "hello", "hey", "good morning", "good evening")
    ) or "i am " in lower_msg or "my name is " in lower_msg
    return has_greet and not _has_policy_hint(lower_msg)


def _format_prompt_history(
    session: Memory,
    history_view: list[dict[str, str]],
    recalled: list[dict[str, Any]],
) -> str:
    """Bundle saved key facts, the <=150-word recent buffer, and recalled turns for ### History."""
    sections: list[str] = []
    if session.facts:
        sections.append(f"Saved facts: {session.format_facts_summary()}")
    if history_view:
        recent_lines = [f"{item.get('role', 'user')}: {item.get('text', '')}" for item in history_view]
        sections.append("Recent conversation:\n" + "\n".join(recent_lines))
    if recalled:
        recall_lines = [
            f"Turn {item['turn']} (score={item['score']:.4f}): {item['text']}"
            for item in recalled
        ]
        sections.append("Recalled turns:\n" + "\n".join(recall_lines))
    return "\n\n".join(sections)


def run_agent(message: str, session: Memory) -> dict[str, Any]:
    """Run Perceive -> Reason -> Act -> Observe and return {'answer': str, 'trace': list}."""
    # ------------------------------------------------------------------ Perceive
    if not isinstance(message, str) or not message.strip():
        reply = "Please enter a non-empty care question or order ID (for example ORD000266) so I can help."
        session.last_meta = {
            "rule": "empty_or_whitespace",
            "buffer_words": session.count_words(session.history_for_prompt()),
            "dropped_turns": False,
            "recalled": [],
        }
        return {"answer": reply, "trace": []}

    raw_text = message.strip()
    lower_msg = raw_text.lower()
    valid_ids, malformed_ids = extract_order_id_candidates(raw_text)
    ticket_category, ticket_conf = classify_ticket(raw_text)

    # Recall past user turns BEFORE storing the current turn.
    recalled = session.recall(raw_text, k=2)
    history_view = session.history_for_prompt()
    buffer_words = session.count_words(history_view)
    dropped_turns = len(history_view) < len(session.buffer)

    trace: list[dict[str, Any]] = []

    # -------------------------------------------------------- Reason & Act
    if malformed_ids:
        bad = ", ".join(malformed_ids)
        reply = (
            f"The order ID {bad} appears malformed. Please provide an order ID starting with "
            "ORD followed by exactly six digits (for example ORD000266)."
        )
        session.update_facts(raw_text, verified_order_id=None)
        session.add_turn(raw_text, reply, store_vector=True)
        session.last_meta = {
            "rule": "malformed_order_id",
            "ticket_category": ticket_category,
            "buffer_words": buffer_words,
            "dropped_turns": dropped_turns,
            "recalled": recalled,
        }
        return {"answer": reply, "trace": []}

    chunks: list[dict[str, Any]] = []
    sufficient = True
    chosen_rule = ""

    if valid_ids:
        oid = valid_ids[0]
        thought_lookup = f"Explicit well-formed order ID {oid} detected ({ticket_category}); verify order details."
        details = get_order_details(oid)
        trace.append(
            {
                "thought": thought_lookup,
                "action": "get_order_details",
                "action_input": {"order_id": oid},
                "observation": details,
            }
        )
        if "error" in details:
            chosen_rule = "unknown_explicit_order_id"
            reply = (
                f"I could not find order {oid} in our records. Please double-check the order ID "
                "and try again."
            )
            session.update_facts(raw_text, verified_order_id=None)
            session.add_turn(raw_text, reply, store_vector=True)
            session.last_meta = {
                "rule": chosen_rule,
                "ticket_category": ticket_category,
                "buffer_words": buffer_words,
                "dropped_turns": dropped_turns,
                "recalled": recalled,
            }
            return {"answer": reply, "trace": trace}

        # Verified known order: record fact and run compensation check.
        chosen_rule = "known_explicit_order_id"
        session.update_facts(raw_text, verified_order_id=oid)
        comp = check_delay_compensation(oid)
        trace.append(
            {
                "thought": f"Order {oid} verified; apply P01 late-delivery compensation rules.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": oid},
                "observation": comp,
            }
        )

        risk_requested = bool(_RISK_RE.search(lower_msg))
        risk_obs: dict[str, Any] | None = None
        if risk_requested:
            risk_obs = predict_refund_risk(oid)
            trace.append(
                {
                    "thought": f"Refund risk requested for {oid}; score with champion model_v2.",
                    "action": "predict_refund_risk",
                    "action_input": {"order_id": oid},
                    "observation": risk_obs,
                }
            )

        p01_summary_chunk = {
            "chunk_id": "P01",
            "text": (
                f"Order {oid} arrived {comp['delay_min']} minutes after the promised "
                f"{details['promised_eta_min']}-minute ETA ({details['actual_delivery_min']} minutes actual). "
                f"Under late delivery compensation, you receive INR {comp['compensation_inr']} wallet credit."
            ),
        }

        if risk_obs is not None:
            chosen_rule = "risk_for_explicit_order_id"
            chunks.append(
                {
                    "chunk_id": "MODEL",
                    "text": (
                        f"Model model_v2 predicts refund risk probability {risk_obs['risk_probability']:.4f} "
                        f"for order {oid} (threshold {risk_obs['threshold']:.2f}, high_risk={risk_obs['is_high_risk']}). "
                        f"Under P01, the delivery delay is {comp['delay_min']} minutes with INR "
                        f"{comp['compensation_inr']} wallet credit. "
                        "Under P12, high-risk orders receive human review before any automatic rejection."
                    ),
                }
            )
            chunks.append(p01_summary_chunk)
        elif _has_policy_hint(lower_msg):
            chosen_rule = "policy_with_explicit_order_id"
            pol = search_policy(raw_text)
            trace.append(
                {
                    "thought": f"Order {oid} verified; search policy handbook to answer policy question.",
                    "action": "search_policy",
                    "action_input": {"query": raw_text},
                    "observation": pol,
                }
            )
            results = pol.get("results", [])
            top_score = float(results[0]["score"]) if results else 0.0
            if results and top_score >= MIN_SCORE:
                # Put the retrieved handbook policy first so mock_llm answers the policy question directly.
                chunks.extend(results)
                chunks.append(p01_summary_chunk)
            else:
                sufficient = False
        else:
            chunks.append(p01_summary_chunk)

    elif any(p in lower_msg for p in _QUESTION_RECALL_PATTERNS):
        chosen_rule = "recall_earlier_question"
        session.update_facts(raw_text, verified_order_id=None)
        if recalled:
            top = recalled[0]
            chunks.append(
                {
                    "chunk_id": "MEMORY",
                    "text": (
                        f"Earlier in Turn {top['turn']}, you asked: \"{top['text']}\""
                    ),
                }
            )
        else:
            chunks.append(
                {
                    "chunk_id": "MEMORY",
                    "text": "There are no earlier questions stored in this session yet.",
                }
            )

    elif any(p in lower_msg for p in _FACT_RECALL_PATTERNS):
        chosen_rule = "recall_key_facts"
        session.update_facts(raw_text, verified_order_id=None)
        name = session.get_fact("name", "unknown")
        city = session.get_fact("city")
        last_oid = session.get_fact("last_order_id", "none")
        city_part = f" from {city}" if city else ""
        chunks.append(
            {
                "chunk_id": "MEMORY",
                "text": (
                    f"Your name is {name}{city_part}, and the order you complained about is {last_oid}."
                ),
            }
        )

    elif session.get_fact("last_order_id") and any(w in lower_msg for w in _COMP_FOLLOWUP_WORDS):
        chosen_rule = "remembered_order_compensation"
        session.update_facts(raw_text, verified_order_id=None)
        oid = str(session.get_fact("last_order_id"))
        details = get_order_details(oid)
        trace.append(
            {
                "thought": f"Lateness/compensation follow-up using remembered order {oid}; fetch details.",
                "action": "get_order_details",
                "action_input": {"order_id": oid},
                "observation": details,
            }
        )
        comp = check_delay_compensation(oid)
        trace.append(
            {
                "thought": f"Check P01 delay compensation for remembered order {oid}.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": oid},
                "observation": comp,
            }
        )
        chunks.append(
            {
                "chunk_id": "P01",
                "text": (
                    f"For your remembered order {oid}, delivery was delayed by {comp['delay_min']} minutes "
                    f"(promised {details['promised_eta_min']} vs actual {details['actual_delivery_min']} minutes), "
                    f"so you qualify for INR {comp['compensation_inr']} compensation under policy P01."
                ),
            }
        )

    elif _is_greeting_intro(lower_msg):
        chosen_rule = "greeting_or_profile_intro"
        session.update_facts(raw_text, verified_order_id=None)
        name = session.get_fact("name")
        city = session.get_fact("city")
        if name and city:
            greet_text = f"Hello {name} from {city}! I have saved your details and am ready to help with your order or policy questions."
        elif name:
            greet_text = f"Hello {name}! I have saved your name and am ready to help with your order or policy questions."
        else:
            greet_text = "Hello! How can I help with your order or a care policy question today?"
        chunks.append({"chunk_id": "MEMORY", "text": greet_text})

    else:
        chosen_rule = "policy_search"
        session.update_facts(raw_text, verified_order_id=None)
        pol = search_policy(raw_text)
        trace.append(
            {
                "thought": f"No order ID; search policy handbook for {ticket_category} query.",
                "action": "search_policy",
                "action_input": {"query": raw_text},
                "observation": pol,
            }
        )
        results = pol.get("results", [])
        top_score = float(results[0]["score"]) if results else 0.0
        if top_score >= MIN_SCORE:
            chunks.extend(results)
        else:
            sufficient = False

    # Include key facts and top recalled context after the primary source chunk when sufficient.
    if sufficient:
        if chosen_rule not in ("recall_key_facts", "recall_earlier_question", "greeting_or_profile_intro"):
            facts_summary = session.format_facts_summary()
            chunks.append({"chunk_id": "MEMORY", "text": facts_summary})
        if chosen_rule != "recall_earlier_question" and recalled:
            top_rec = recalled[0]
            chunks.append(
                {
                    "chunk_id": "MEMORY",
                    "text": f"Related earlier Turn {top_rec['turn']}: {top_rec['text']}",
                }
            )

    # ---------------------------------------------------------------- Observe
    prompt_history = _format_prompt_history(session, history_view, recalled)
    prompt = build_prompt(
        query=raw_text,
        chunks=chunks if sufficient else [],
        history=prompt_history,
        sufficient=sufficient,
    )
    reply = mock_llm(prompt)

    session.add_turn(raw_text, reply, store_vector=True)
    session.last_meta = {
        "rule": chosen_rule,
        "ticket_category": ticket_category,
        "ticket_confidence": ticket_conf,
        "buffer_words": buffer_words,
        "dropped_turns": dropped_turns,
        "recalled": recalled,
        "prompt": prompt,
    }
    return {"answer": reply, "trace": trace}


SCRIPTED_12_TURNS: list[str] = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS_8: list[tuple[int, str, str]] = [
    (1, "ORD000266 was delivered so late, what do I get?", "delay 104, INR 100, policy P01"),
    (2, "Order ORD000047 arrived late", "delay 58, INR 50, policy P01"),
    (3, "ORD000009 reached after a long wait", "delay 30, INR 50, policy P01"),
    (4, "ORD000001 was a bit late", "delay 29, INR 0"),
    (5, "ORD000002 was fine, just checking the status", "delay 8, INR 0"),
    (6, "ORD999999 never reached me", "only get_order_details called, polite refusal"),
    (7, "Where is ORD00026?", "malformed ID rejected, no tool called"),
    (8, "How long does a card refund take?", "no order ID, search_policy, policy P02"),
]


def main() -> None:
    """Run the 12-turn session, 8 scenarios, risk check, and validation checks."""
    print("=== 12-TURN SCRIPTED SESSION ===")
    session = Memory()
    for turn_num, msg in enumerate(SCRIPTED_12_TURNS, start=1):
        out = run_agent(msg, session)
        meta = session.last_meta
        tools_called = [step["action"] for step in out["trace"]]
        for step in out["trace"]:
            assert set(step.keys()) == {"thought", "action", "action_input", "observation"}
        assert meta["buffer_words"] <= 150
        rec_summary = [(r["turn"], round(r["score"], 4)) for r in meta["recalled"]]
        print(
            f"Turn {turn_num:02d} | rule={meta['rule']} | tools={tools_called} | "
            f"buf_words={meta['buffer_words']} | dropped={meta['dropped_turns']} | recalled={rec_summary}"
        )
        print(f"  User: {msg}")
        print(f"  AI  : {out['answer']}")

        if turn_num == 1:
            assert "Aarav" in out["answer"] and not tools_called
            assert session.get_fact("city") == "Pune"
        elif turn_num == 3:
            assert "ORD000266" in out["answer"] and "104" in out["answer"] and "100" in out["answer"]
        elif turn_num == 11:
            assert meta["dropped_turns"] is True
            assert "Aarav" in out["answer"] and "ORD000266" in out["answer"]
            assert session.get_fact("city") == "Pune"
            for marker in ("### History", "Saved facts:", "Recent conversation:", "Recalled turns:"):
                assert marker in meta["prompt"], f"Missing {marker!r} in Turn 11 prompt"
        elif turn_num == 12:
            assert "Turn 6" in out["answer"] and "registered mobile number" in out["answer"]
            for marker in ("### History", "Saved facts:", "Recent conversation:", "Recalled turns:"):
                assert marker in meta["prompt"], f"Missing {marker!r} in Turn 12 prompt"
            assert "Customer city is Pune." in meta["prompt"]
            assert "How do I change my registered mobile number?" in meta["prompt"]

    print("\n=== 8 SINGLE-MESSAGE SCENARIOS ===")
    for idx, msg, expected in SCENARIOS_8:
        res = run_agent(msg, Memory())
        tools_called = [step["action"] for step in res["trace"]]
        print(f"Scenario {idx}: tools={tools_called} | answer={res['answer']} | expected=({expected})")
        if idx == 6:
            assert tools_called == ["get_order_details"]
        elif idx == 7:
            assert tools_called == []
        elif idx == 8:
            assert tools_called == ["search_policy"] and res["answer"].endswith("[P02]")

    print("\n=== EMPTY, WHITESPACE, DISTRACTOR & RISK CHECKS ===")
    for bad in ["", "   \n\t  "]:
        res = run_agent(bad, Memory())
        assert res["trace"] == []
        print(f"Invalid {bad!r}: trace={res['trace']} | answer={res['answer']}")

    s_distractor = Memory()
    run_agent("Hi, I am Aarav from Pune.", s_distractor)
    run_agent("money got debited from my account on my order", s_distractor)
    assert s_distractor.get_fact("name") == "Aarav" and s_distractor.get_fact("city") == "Pune"
    print("Distractor preservation check PASSED:", s_distractor.facts)

    risk_out = run_agent("What is the refund risk for ORD000266?", Memory())
    risk_tools = [step["action"] for step in risk_out["trace"]]
    assert risk_tools == ["get_order_details", "check_delay_compensation", "predict_refund_risk"]
    assert risk_out["answer"].endswith("[MODEL]")
    assert "model_v2" in risk_out["answer"] and "P01" in risk_out["answer"] and "P12" in risk_out["answer"]
    print("Risk scenario tools:", risk_tools, "| answer:", risk_out["answer"])

    pol_ord_out = run_agent("How long does a card refund take for ORD000266?", Memory())
    pol_ord_tools = [step["action"] for step in pol_ord_out["trace"]]
    assert pol_ord_tools == ["get_order_details", "check_delay_compensation", "search_policy"]
    assert pol_ord_out["answer"].endswith("[P02]"), pol_ord_out["answer"]
    print("Policy+order scenario tools:", pol_ord_tools, "| answer:", pol_ord_out["answer"])

    delay_q_out = run_agent("How long was ORD000266 delayed?", Memory())
    delay_q_tools = [step["action"] for step in delay_q_out["trace"]]
    assert delay_q_tools == ["get_order_details", "check_delay_compensation"]
    assert "104 minutes" in delay_q_out["answer"] and delay_q_out["answer"].endswith("[P01]"), delay_q_out["answer"]
    print("Order delay duration check PASSED:", delay_q_out["answer"])

    substr_out = run_agent("ORD000266 apple pie order arrived late", Memory())
    substr_tools = [step["action"] for step in substr_out["trace"]]
    assert substr_tools == ["get_order_details", "check_delay_compensation"]
    assert substr_out["answer"].endswith("[P01]"), substr_out["answer"]
    print("Whole-word 'app' boundary check PASSED:", substr_out["answer"])

    orig_search = globals()["search_policy"]
    try:
        for fake_results in ([], [{"chunk_id": "P02", "text": "Low score", "score": MIN_SCORE - 0.05}]):
            globals()["search_policy"] = lambda q, _res=fake_results: {"query": q, "results": _res}
            low_out = run_agent("How long does a card refund take for ORD000266?", Memory())
            assert [s["action"] for s in low_out["trace"]] == ["get_order_details", "check_delay_compensation", "search_policy"]
            assert low_out["answer"] == "No policy found for this question.", low_out["answer"]
    finally:
        globals()["search_policy"] = orig_search
    print("Low/empty policy+order refusal check PASSED.")


if __name__ == "__main__":
    main()
