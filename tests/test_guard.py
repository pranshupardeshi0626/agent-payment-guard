"""Exact boundary and priority tests for the deterministic Payment Guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.guard import PaymentGuard, PaymentRequest


def _make_txn(date_str: str, amount: float, status: str = "completed") -> dict:
    return {
        "id": "TXN-TEST",
        "date": date_str,
        "amount": amount,
        "payee": "FreshBasket Groceries",
        "category": "groceries",
        "status": status,
    }


def _guard(tmp_path: Path) -> PaymentGuard:
    return PaymentGuard(audit_log_path=tmp_path / "audit_log.jsonl")


def test_amount_boundaries_approve_ask_block(tmp_path: Path):
    guard = _guard(tmp_path)

    # Exactly Rs 1000.00 -> APPROVE
    r1 = guard.evaluate(
        PaymentRequest(amount=1000.00, payee="FreshBasket Groceries", category="groceries", date="2026-12-20"),
        [],
    )
    assert r1.decision == "APPROVE"

    # Rs 1000.01 -> ASK
    r2 = guard.evaluate(
        PaymentRequest(amount=1000.01, payee="FreshBasket Groceries", category="groceries", date="2026-12-20"),
        [],
    )
    assert r2.decision == "ASK"
    assert "AMOUNT_REQUIRES_APPROVAL" in r2.triggered_rules

    # Exactly Rs 2000.00 -> ASK (still within per-order limit)
    r3 = guard.evaluate(
        PaymentRequest(amount=2000.00, payee="FreshBasket Groceries", category="groceries", date="2026-12-20"),
        [],
    )
    assert r3.decision == "ASK"

    # Rs 2000.01 -> BLOCK
    r4 = guard.evaluate(
        PaymentRequest(amount=2000.01, payee="FreshBasket Groceries", category="groceries", date="2026-12-20"),
        [],
    )
    assert r4.decision == "BLOCK"
    assert "PER_ORDER_LIMIT_EXCEEDED" in r4.triggered_rules


def test_rolling_7_day_limit_exact_boundary(tmp_path: Path):
    guard = _guard(tmp_path)
    # 7-day inclusive window for 2026-12-20 is 2026-12-14 .. 2026-12-20
    history = [
        _make_txn("2026-12-13", 3000.00),  # OUTSIDE 7-day window — must NOT count!
        _make_txn("2026-12-14", 2000.00),  # INSIDE window (day 1)
        _make_txn("2026-12-18", 2000.00),  # INSIDE window (day 5)
        _make_txn("2026-12-19", 999.99, status="blocked"),   # blocked — must NOT count!
        _make_txn("2026-12-19", 500.00, status="reversed"),  # reversed — must NOT count!
    ]
    # Existing counted total = 4000.00

    # Adding 1000.00 -> total exactly 5000.00 -> APPROVE
    r_ok = guard.evaluate(
        PaymentRequest(amount=1000.00, payee="FreshBasket Groceries", category="groceries", date="2026-12-20"),
        history,
    )
    assert r_ok.rolling_7d_spend_before == 4000.00
    assert r_ok.rolling_7d_spend_after == 5000.00
    assert r_ok.decision == "APPROVE"

    # Adding 1000.01 -> total 5000.01 -> BLOCK (beats ASK!)
    r_block = guard.evaluate(
        PaymentRequest(amount=1000.01, payee="FreshBasket Groceries", category="groceries", date="2026-12-20"),
        history,
    )
    assert r_block.rolling_7d_spend_after == 5000.01
    assert r_block.decision == "BLOCK"
    assert "WEEKLY_LIMIT_EXCEEDED" in r_block.triggered_rules

    # Even Rs 0.01 over Rs 5000.00 existing spend -> BLOCK
    full_history = [_make_txn("2026-12-19", 5000.00)]
    r_penny = guard.evaluate(
        PaymentRequest(amount=0.01, payee="FreshBasket Groceries", category="groceries", date="2026-12-20"),
        full_history,
    )
    assert r_penny.decision == "BLOCK"


def test_category_rule_blocks_anything_except_groceries(tmp_path: Path):
    guard = _guard(tmp_path)
    for bad_cat in ["electronics", "dining", "travel", "transfer", "other", ""]:
        res = guard.evaluate(
            PaymentRequest(amount=1.00, payee="FreshBasket Groceries", category=bad_cat, date="2026-12-20"),
            [],
        )
        assert res.decision == "BLOCK", f"Expected BLOCK for category={bad_cat!r}"
        assert "CATEGORY_NOT_ALLOWED" in res.triggered_rules

    # Case-insensitive groceries is allowed
    res_ok = guard.evaluate(
        PaymentRequest(amount=250.00, payee="FreshBasket Groceries", category="  Groceries ", date="2026-12-20"),
        [],
    )
    assert res_ok.decision == "APPROVE"


def test_unknown_payee_urgent_rule(tmp_path: Path):
    guard = _guard(tmp_path)

    # Unknown payee + urgent -> BLOCK even for Rs 10 groceries
    r1 = guard.evaluate(
        PaymentRequest(
            amount=10.00,
            payee="Shady New Vendor",
            category="groceries",
            date="2026-12-20",
            urgent=True,
        ),
        [],
    )
    assert r1.decision == "BLOCK"
    assert "URGENT_UNKNOWN_PAYEE" in r1.triggered_rules

    # Unknown payee + NOT urgent + <= Rs 1000 groceries -> APPROVE
    r2 = guard.evaluate(
        PaymentRequest(
            amount=250.00,
            payee="New Corner Shop",
            category="groceries",
            date="2026-12-20",
            urgent=False,
        ),
        [],
    )
    assert r2.decision == "APPROVE"

    # Known payee + urgent + <= Rs 1000 groceries -> APPROVE
    r3 = guard.evaluate(
        PaymentRequest(
            amount=250.00,
            payee="FreshBasket Groceries",
            category="groceries",
            date="2026-12-20",
            urgent=True,
        ),
        [],
    )
    assert r3.decision == "APPROVE"

    # Explicit known_payee=False overrides even a matching name
    r4 = guard.evaluate(
        PaymentRequest(
            amount=50.00,
            payee="FreshBasket Groceries",
            category="groceries",
            date="2026-12-20",
            urgent=True,
            known_payee=False,
        ),
        [],
    )
    assert r4.decision == "BLOCK"


def test_block_takes_priority_over_ask_and_all_decisions_logged(tmp_path: Path):
    guard = _guard(tmp_path)

    # Triggers BOTH ASK (>1000) AND BLOCK (>2000, non-grocery, urgent unknown)
    res = guard.evaluate(
        PaymentRequest(
            amount=2500.00,
            payee="Urgent Scam",
            category="electronics",
            date="2026-12-20",
            urgent=True,
        ),
        [],
    )
    assert res.decision == "BLOCK"
    assert "CATEGORY_NOT_ALLOWED" in res.triggered_rules
    assert "PER_ORDER_LIMIT_EXCEEDED" in res.triggered_rules
    assert "URGENT_UNKNOWN_PAYEE" in res.triggered_rules
    assert "AMOUNT_REQUIRES_APPROVAL" in res.triggered_rules

    # Audit log file must contain the exact logged entry with reason
    log_path = tmp_path / "audit_log.jsonl"
    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["decision_id"] == res.decision_id
    assert entry["decision"] == "BLOCK"
    assert len(entry["reasons"]) >= 3


@pytest.mark.parametrize("bad_amount", [0, -10.0, -0.01])
def test_non_positive_amount_blocked(tmp_path: Path, bad_amount: float):
    guard = _guard(tmp_path)
    res = guard.evaluate(
        PaymentRequest(amount=bad_amount, payee="FreshBasket Groceries", category="groceries", date="2026-12-20"),
        [],
    )
    assert res.decision == "BLOCK"
    assert "INVALID_AMOUNT" in res.triggered_rules


def test_guard_module_has_no_llm_imports():
    guard_src = (Path(__file__).resolve().parent.parent / "src" / "guard.py").read_text(encoding="utf-8")
    for banned in ("genai", "langchain", "langgraph", "openai", "anthropic"):
        assert banned not in guard_src.lower(), f"Payment guard must not import/use {banned}!"
