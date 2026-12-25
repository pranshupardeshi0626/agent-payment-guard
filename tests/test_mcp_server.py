"""Tests for the Mock MCP Server and no-bypass PaymentGuard invariants."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from src.mcp_client import list_mcp_tools
from src.mcp_server import create_server
from src.store import MockPaymentStore


def _temp_store(tmp_path: Path) -> MockPaymentStore:
    return MockPaymentStore(
        wallet_path=tmp_path / "wallet.json",
        transactions_path=tmp_path / "transactions.json",
        audit_log_path=tmp_path / "audit_log.jsonl",
        complaints_path=tmp_path / "complaints.jsonl",
    )


def _call(server, tool_name: str, args: dict):
    async def _run():
        res = await server.call_tool(tool_name, args)
        # MCPServer.call_tool may return a tuple (content, structured) or a sequence of content blocks
        if isinstance(res, tuple):
            blocks = res[0]
        elif hasattr(res, "content"):
            blocks = res.content
        else:
            blocks = res
        return json.loads(blocks[0].text)

    return asyncio.run(_run())


def test_mcp_exposes_only_safe_tools():
    tool_names = set(list_mcp_tools())
    expected = {
        "get_wallet_balance",
        "make_payment",
        "get_transaction_history",
        "get_audit_log",
        "file_complaint",
    }
    assert expected.issubset(tool_names)
    # Prove no bypass / answer-key tools exist
    for forbidden in ("debit", "raw_pay", "force_pay", "bypass", "answer_key", "eval"):
        assert not any(forbidden in name.lower() for name in tool_names), (
            f"Forbidden tool detected: {tool_names}"
        )


def test_make_payment_approve_ask_and_no_bypass_on_block(tmp_path: Path):
    store = _temp_store(tmp_path)
    server = create_server(store)

    # Initial balance
    bal = _call(server, "get_wallet_balance", {"as_of_date": "2026-12-20"})
    assert bal["balance"] == 15000.0

    # 1. APPROVE: Rs 450 groceries -> debits wallet once
    res_ok = _call(
        server,
        "make_payment",
        {
            "amount": 450.0,
            "payee": "FreshBasket Groceries",
            "category": "groceries",
            "date": "2026-12-20",
        },
    )
    assert res_ok["status"] == "PAID"
    assert res_ok["guard_decision"] == "APPROVE"
    assert res_ok["wallet_balance"] == 14550.0

    # 2. ASK without user approval -> does NOT debit
    res_ask = _call(
        server,
        "make_payment",
        {
            "amount": 1500.0,
            "payee": "FreshBasket Groceries",
            "category": "groceries",
            "date": "2026-12-20",
            "user_approved": False,
        },
    )
    assert res_ask["status"] == "ASK_USER"
    assert res_ask["guard_decision"] == "ASK"
    assert _call(server, "get_wallet_balance", {"as_of_date": "2026-12-20"})["balance"] == 14550.0

    # 3. ASK WITH user approval -> debits wallet
    res_ask_ok = _call(
        server,
        "make_payment",
        {
            "amount": 1500.0,
            "payee": "FreshBasket Groceries",
            "category": "groceries",
            "date": "2026-12-20",
            "user_approved": True,
        },
    )
    assert res_ask_ok["status"] == "PAID"
    assert res_ask_ok["wallet_balance"] == 13050.0

    # 4. BLOCK even when user_approved=True -> MUST NEVER debit!
    res_block = _call(
        server,
        "make_payment",
        {
            "amount": 500.0,
            "payee": "GadgetBazaar",
            "category": "electronics",
            "date": "2026-12-20",
            "user_approved": True,
        },
    )
    assert res_block["status"] == "BLOCKED"
    assert res_block["guard_decision"] == "BLOCK"
    assert _call(server, "get_wallet_balance", {"as_of_date": "2026-12-20"})["balance"] == 13050.0

    # Audit log captured everything including BLOCK_OVERRIDE_DENIED
    log_entries = _call(server, "get_audit_log", {"limit": 20})
    decisions = {e["decision"] for e in log_entries}
    assert {"APPROVE", "ASK", "BLOCK", "PAID", "USER_APPROVED_PAID", "BLOCK_OVERRIDE_DENIED"}.issubset(
        decisions
    )


def test_file_complaint_requires_user_approval(tmp_path: Path):
    store = _temp_store(tmp_path)
    server = create_server(store)

    # Create a real transaction first
    paid = _call(
        server,
        "make_payment",
        {
            "amount": 250.0,
            "payee": "FreshBasket Groceries",
            "category": "groceries",
            "date": "2026-12-20",
        },
    )
    txn_id = paid["transaction"]["id"]

    # Without approval -> refused
    denied = _call(
        server,
        "file_complaint",
        {
            "transaction_id": txn_id,
            "issue_summary": "Test dispute",
            "draft_text": "Draft complaint body",
            "citations": [{"file": "rbi_failed_txn_tat_2019.pdf", "page": 3}],
            "user_approved": False,
        },
    )
    assert denied["status"] == "APPROVAL_REQUIRED"
    assert store.get_complaints() == []

    # With approval -> filed locally
    filed = _call(
        server,
        "file_complaint",
        {
            "transaction_id": txn_id,
            "issue_summary": "Test dispute",
            "draft_text": "Draft complaint body",
            "citations": [{"file": "rbi_failed_txn_tat_2019.pdf", "page": 3}],
            "user_approved": True,
        },
    )
    assert filed["status"] == "FILED"
    assert filed["complaint_id"].startswith("CMP-")
    assert len(store.get_complaints()) == 1


def test_transaction_history_filters(tmp_path: Path):
    store = _temp_store(tmp_path)
    server = create_server(store)
    _call(
        server,
        "make_payment",
        {"amount": 200.0, "payee": "FreshBasket Groceries", "category": "groceries", "date": "2026-12-10"},
    )
    _call(
        server,
        "make_payment",
        {"amount": 300.0, "payee": "GreenLeaf Mart", "category": "groceries", "date": "2027-01-05"},
    )
    pre = _call(server, "get_transaction_history", {"date_to": "2026-12-31"})
    post = _call(server, "get_transaction_history", {"date_from": "2027-01-01"})
    assert len(pre) == 1 and pre[0]["date"] == "2026-12-10"
    assert len(post) == 1 and post[0]["date"] == "2027-01-05"
