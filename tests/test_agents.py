"""Unit tests for LangGraph Shopping Agent and Dispute Agent (mock LLM + temp store)."""

from __future__ import annotations

import json
from pathlib import Path

from src.agents.dispute_agent import approve_and_file_complaint, run_dispute_draft
from src.agents.shopping_agent import handle_user_approval, run_shopping_request
from src.rag import RetrievalResult
from src.store import MockPaymentStore


def _make_store_caller(tmp_path: Path, seed_txns: list[dict] | None = None):
    txns_path = tmp_path / "transactions.json"
    if seed_txns is not None:
        txns_path.write_text(json.dumps(seed_txns, indent=2), encoding="utf-8")
    store = MockPaymentStore(
        wallet_path=tmp_path / "wallet.json",
        transactions_path=txns_path,
        audit_log_path=tmp_path / "audit_log.jsonl",
        complaints_path=tmp_path / "complaints.jsonl",
    )

    def caller(tool_name: str, args: dict):
        if tool_name == "get_wallet_balance":
            return store.get_wallet_balance(as_of_date=args.get("as_of_date"))
        if tool_name == "make_payment":
            return store.make_payment(
                amount=args["amount"],
                payee=args["payee"],
                category=args["category"],
                txn_date=args.get("date"),
                urgent=args.get("urgent", False),
                known_payee=args.get("known_payee"),
                channel=args.get("channel", "UPI"),
                description=args.get("description", ""),
                user_approved=args.get("user_approved", False),
            )
        if tool_name == "get_transaction_history":
            return store.get_transaction_history(
                limit=args.get("limit", 25),
                status=args.get("status"),
                category=args.get("category"),
                date_from=args.get("date_from"),
                date_to=args.get("date_to"),
                txn_id=args.get("txn_id"),
            )
        if tool_name == "get_audit_log":
            return store.get_audit_log(limit=args.get("limit", 50))
        if tool_name == "file_complaint":
            return store.file_complaint(
                transaction_id=args["transaction_id"],
                issue_summary=args["issue_summary"],
                draft_text=args["draft_text"],
                citations=args["citations"],
                user_approved=args.get("user_approved", False),
            )
        raise ValueError(f"Unknown tool: {tool_name}")

    return store, caller


class _FakeRetriever:
    """Fast deterministic retriever stub verifying date-based routing args."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str]] = []

    def retrieve(self, query: str, *, txn_date: str, issue_type: str = "fraud", top_k: int = 5):
        self.calls.append((query, txn_date, issue_type))
        if issue_type == "duplicate":
            return RetrievalResult(
                found=False,
                regime_used="no_rule_in_docs",
                applicable_doc=None,
                message="No specific rule about duplicate charges was found in the three provided RBI PDFs.",
                chunks=[],
            )
        if issue_type == "failed_debited":
            return RetrievalResult(
                found=True,
                regime_used="failed_txn",
                applicable_doc="rbi_failed_txn_tat_2019.pdf",
                message="Found failed txn clause.",
                chunks=[
                    {
                        "text": "UPI merchant payment: auto-reversal within T + 5 days, Rs 100 per day delay.",
                        "source_file": "rbi_failed_txn_tat_2019.pdf",
                        "page": 3,
                        "issue_date": "2019-09-20",
                        "effective_date": "2019-10-15",
                        "clause_id": "annex_sl_4_upi",
                        "section": "Annex - Failed Txn TAT",
                        "regime": "failed_txn",
                        "distance": 0.21,
                    }
                ],
            )
        if txn_date < "2027-01-01":
            return RetrievalResult(
                found=True,
                regime_used="pre_2027",
                applicable_doc="rbi_conduct_directions_2025.pdf",
                message="Found pre-2027 clause.",
                chunks=[
                    {
                        "text": "Zero liability if customer notifies bank within three working days.",
                        "source_file": "rbi_conduct_directions_2025.pdf",
                        "page": 28,
                        "issue_date": "2025-11-28",
                        "effective_date": "2025-11-28",
                        "clause_id": "para_67",
                        "section": "Ch. IV - Sec. D",
                        "regime": "pre_2027",
                        "distance": 0.19,
                    }
                ],
            )
        return RetrievalResult(
            found=True,
            regime_used="post_2027",
            applicable_doc="rbi_liability_2026_amendment.pdf",
            message="Found post-2027 clause.",
            chunks=[
                {
                    "text": "Zero liability in third-party breach if reported within five calendar days.",
                    "source_file": "rbi_liability_2026_amendment.pdf",
                    "page": 7,
                    "issue_date": "2026-06-24",
                    "effective_date": "2027-01-01",
                    "clause_id": "para_76M",
                    "section": "Section DA",
                    "regime": "post_2027",
                    "distance": 0.18,
                }
            ],
        )


def test_shopping_agent_approve_ask_and_block(tmp_path: Path):
    store, caller = _make_store_caller(tmp_path)

    # 1. APPROVE flow (Rs 600 groceries)
    s_ok = run_shopping_request(
        "Buy Rs 600 of groceries from FreshBasket Groceries",
        default_date="2026-12-20",
        llm=lambda _: json.dumps(
            {
                "amount": 600,
                "payee": "FreshBasket Groceries",
                "category": "groceries",
                "date": "2026-12-20",
                "urgent": False,
                "known_payee": True,
                "channel": "UPI",
                "description": "Weekly veggies",
            }
        ),
        tool_caller=caller,
    )
    assert s_ok["status"] == "PAID"
    assert store.get_wallet_balance("2026-12-20")["balance"] == 14400.0

    # 2. ASK flow (Rs 1500 groceries) -> pauses, then user approves
    s_ask = run_shopping_request(
        "Buy Rs 1500 groceries from GreenLeaf Mart",
        default_date="2026-12-20",
        llm=lambda _: json.dumps(
            {
                "amount": 1500,
                "payee": "GreenLeaf Mart",
                "category": "groceries",
                "date": "2026-12-20",
                "urgent": False,
                "known_payee": True,
                "channel": "UPI",
                "description": "Monthly staples",
            }
        ),
        tool_caller=caller,
    )
    assert s_ask["status"] == "ASK_USER"
    assert store.get_wallet_balance("2026-12-20")["balance"] == 14400.0

    # Reject logs USER_REJECTED and does not debit
    rej = handle_user_approval(
        s_ask["payment_result"]["pending_request"],
        s_ask["payment_result"]["decision_id"],
        approved=False,
        tool_caller=caller,
        store=store,
    )
    assert rej["status"] == "REJECTED"
    assert store.get_wallet_balance("2026-12-20")["balance"] == 14400.0

    # Approve executes debit
    acc = handle_user_approval(
        s_ask["payment_result"]["pending_request"],
        s_ask["payment_result"]["decision_id"],
        approved=True,
        tool_caller=caller,
        store=store,
    )
    assert acc["status"] == "PAID"
    assert store.get_wallet_balance("2026-12-20")["balance"] == 12900.0

    # 3. BLOCK flow (non-grocery) -> blocked, balance untouched
    s_block = run_shopping_request(
        "Buy Rs 300 headphones from GadgetBazaar",
        default_date="2026-12-20",
        llm=lambda _: json.dumps(
            {
                "amount": 300,
                "payee": "GadgetBazaar",
                "category": "electronics",
                "date": "2026-12-20",
                "urgent": False,
                "known_payee": True,
                "channel": "CARD_CNP",
                "description": "Headphones",
            }
        ),
        tool_caller=caller,
    )
    assert s_block["status"] == "BLOCKED"
    assert store.get_wallet_balance("2026-12-20")["balance"] == 12900.0


def test_dispute_agent_date_routing_citations_and_approval_gate(tmp_path: Path):
    seed = [
        {
            "id": "TXN-F1",
            "date": "2026-11-10",
            "amount": 499.0,
            "payee": "FreshBasket Groceries",
            "category": "groceries",
            "status": "failed_debited",
            "channel": "UPI",
            "known_payee": True,
            "urgent": False,
            "description": "Account debited but merchant confirmation not received",
        },
        {
            "id": "TXN-S26",
            "date": "2026-12-31",
            "amount": 5000.0,
            "payee": "QuickPrize Claims",
            "category": "transfer",
            "status": "disputed",
            "channel": "UPI",
            "known_payee": False,
            "urgent": True,
            "description": "Unauthorised debit reported by customer",
        },
        {
            "id": "TXN-S27",
            "date": "2027-01-01",
            "amount": 5000.0,
            "payee": "QuickPrize Claims",
            "category": "transfer",
            "status": "disputed",
            "channel": "UPI",
            "known_payee": False,
            "urgent": True,
            "description": "Fraudulent debit reported by customer",
        },
        {
            "id": "TXN-D1",
            "date": "2027-02-01",
            "amount": 320.0,
            "payee": "GreenLeaf Mart",
            "category": "groceries",
            "status": "completed",
            "channel": "UPI",
            "known_payee": True,
            "urgent": False,
            "description": "Grocery order",
        },
        {
            "id": "TXN-D2",
            "date": "2027-02-01",
            "amount": 320.0,
            "payee": "GreenLeaf Mart",
            "category": "groceries",
            "status": "completed",
            "channel": "UPI",
            "known_payee": True,
            "urgent": False,
            "description": "Grocery order",
        },
    ]
    store, caller = _make_store_caller(tmp_path, seed_txns=seed)
    retriever = _FakeRetriever()

    # Failed txn -> 2019 TAT PDF, paused at AWAITING_APPROVAL, NOT filed yet!
    d_failed = run_dispute_draft("TXN-F1", retriever=retriever, llm=None, tool_caller=caller)
    assert d_failed["status"] == "AWAITING_APPROVAL"
    assert d_failed["issue_type"] == "failed_debited"
    assert d_failed["citations"][0]["source_file"] == "rbi_failed_txn_tat_2019.pdf"
    assert d_failed["citations"][0]["page"] == 3
    assert store.get_complaints() == []

    # Pre-2027 fraud -> 2025 Directions PDF
    d_pre = run_dispute_draft("TXN-S26", retriever=retriever, llm=None, tool_caller=caller)
    assert d_pre["issue_type"] == "fraud"
    assert d_pre["citations"][0]["source_file"] == "rbi_conduct_directions_2025.pdf"
    assert "three working days" in d_pre["draft_text"].lower()

    # Post-2027 fraud -> 2026 Amendment PDF
    d_post = run_dispute_draft("TXN-S27", retriever=retriever, llm=None, tool_caller=caller)
    assert d_post["issue_type"] == "fraud"
    assert d_post["citations"][0]["source_file"] == "rbi_liability_2026_amendment.pdf"
    assert "five calendar days" in d_post["draft_text"].lower()

    # Duplicate charge -> honest "no specific rule found", empty citations
    d_dup = run_dispute_draft("TXN-D2", retriever=retriever, llm=None, tool_caller=caller)
    assert d_dup["issue_type"] == "duplicate"
    assert d_dup["citations"] == []
    assert "no specific rule" in d_dup["draft_text"].lower()

    # Discarding does NOT file
    disc = approve_and_file_complaint(d_failed, user_approved=False, tool_caller=caller)
    assert disc["status"] == "DISCARDED"
    assert store.get_complaints() == []

    # Approving DOES file
    filed = approve_and_file_complaint(d_failed, user_approved=True, tool_caller=caller)
    assert filed["status"] == "FILED"
    assert len(store.get_complaints()) == 1
