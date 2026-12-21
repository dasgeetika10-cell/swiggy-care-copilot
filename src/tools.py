"""Documented care tools backed by cleaned orders, refund-risk model, and policy RAG."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.data import CLEAN_ORDERS_PATH
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

_VALID_ORDER_RE = re.compile(r"^ORD[0-9]{6}$")
_ORDERS_CACHE: pd.DataFrame | None = None


def _get_orders_table() -> pd.DataFrame:
    """Load and cache data/processed/orders_clean.csv indexed by order_id."""
    global _ORDERS_CACHE
    if _ORDERS_CACHE is None:
        df = pd.read_csv(CLEAN_ORDERS_PATH)
        _ORDERS_CACHE = df.set_index("order_id", drop=False)
    return _ORDERS_CACHE


def compute_delay_minutes(promised_eta_min: int, actual_delivery_min: int) -> int:
    """Compute delivery delay in minutes relative to promised ETA."""
    return int(actual_delivery_min) - int(promised_eta_min)


def get_order_details(order_id: str) -> dict[str, Any]:
    """Validate an order ID (ORD + 6 digits) and return cleaned order details or an error dict."""
    if not isinstance(order_id, str) or not order_id.strip():
        return {"error": f"Malformed order_id: {order_id!r}. Expected ORD followed by 6 digits."}
    oid = order_id.strip()
    if not _VALID_ORDER_RE.match(oid):
        return {"error": f"Malformed order_id: {order_id!r}. Expected ORD followed by 6 digits."}

    table = _get_orders_table()
    if oid not in table.index:
        return {"error": f"Order {oid} was not found."}

    row = table.loc[oid]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": oid,
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": compute_delay_minutes(promised, actual),
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict[str, Any]:
    """Apply policy P01 (30+ min -> 50 INR, 60+ min -> 100 INR) for a verified order."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = int(details["delay_min"])
    if delay >= 60:
        amount_inr = 100
    elif delay >= 30:
        amount_inr = 50
    else:
        amount_inr = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": amount_inr,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict[str, Any]:
    """Build Part A features for a verified order and score refund risk with model_v2.pkl."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    table = _get_orders_table()
    row_dict = table.loc[details["order_id"]].drop(labels=["refund_requested"]).to_dict()
    prob = float(predict_one(row_dict))
    return {
        "order_id": details["order_id"],
        "risk_probability": prob,
        "threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict[str, Any]:
    """Retrieve the top-3 matching policy chunks for a query using Part D retrieval."""
    if not isinstance(query, str) or not query.strip():
        return {"query": "", "results": []}
    results = retrieve(query.strip(), k=3)
    return {"query": query.strip(), "results": results}


def main() -> None:
    """Verify all four tools on scenario IDs, invalid IDs, and a policy query."""
    for oid, exp_delay, exp_amt in [
        ("ORD000266", 104, 100),
        ("ORD000047", 58, 50),
        ("ORD000009", 30, 50),
        ("ORD000001", 29, 0),
        ("ORD000002", 8, 0),
    ]:
        det = get_order_details(oid)
        comp = check_delay_compensation(oid)
        assert det["delay_min"] == exp_delay and comp["compensation_inr"] == exp_amt
        print(f"{oid}: promised={det['promised_eta_min']} actual={det['actual_delivery_min']} delay={comp['delay_min']} comp=INR {comp['compensation_inr']}")

    assert "error" in get_order_details("ORD999999")
    assert "error" in get_order_details("ORD00026")
    assert "error" in check_delay_compensation("ORD00026")
    assert "error" in predict_refund_risk("ORD999999")

    risk = predict_refund_risk("ORD000266")
    pol = search_policy("How long does a card refund take?")
    assert pol["results"][0]["chunk_id"] == "P02"
    print("ORD000266 risk:", risk)
    print("Card refund search top-1:", pol["results"][0]["chunk_id"], round(pol["results"][0]["score"], 4))
    print("All four tools verified.")


if __name__ == "__main__":
    main()
