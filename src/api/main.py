"""FastAPI backend for Agent Payment Guard.

This file is a thin, simple wrapper around the existing Python modules.
It does NOT change any guard rules, agents, MCP tools, or RAG logic.
Streamlit talks to this API over HTTP (http://127.0.0.1:8000).
"""

from __future__ import annotations

import csv
import io
import logging
import re
from datetime import date
from typing import Any

# On Windows Python 3.13, importing torch before pandas/pyarrow prevents a
# DLL load-order error (WinError 1114 on c10.dll) when sentence-transformers runs.
import torch  # noqa: F401
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.agents.dispute_agent import approve_and_file_complaint, run_dispute_draft
from src.agents.shopping_agent import run_shopping_request

logger = logging.getLogger(__name__)
from src.config import (
    ALLOWED_CATEGORIES,
    AMENDMENT_2026_PDF,
    AMENDMENT_EFFECTIVE_DATE,
    ASK_THRESHOLD_INR,
    CONDUCT_2025_PDF,
    FAILED_TXN_PDF,
    KNOWN_PAYEES,
    ORDER_BLOCK_LIMIT_INR,
    WEEKLY_BLOCK_LIMIT_INR,
    WEEKLY_WINDOW_DAYS,
)
from src.mcp_client import call_mcp_tool
from src.rag import RuleRetriever
from src.store import MockPaymentStore

app = FastAPI(title="Agent Payment Guard API", version="1.0.0")

# Cached singletons so we do not reload the local embedding model on every click.
_store = MockPaymentStore()
_retriever: RuleRetriever | None = None


def _get_retriever() -> RuleRetriever:
    """Load the local Chroma RuleRetriever once and reuse it."""
    global _retriever
    if _retriever is None:
        _retriever = RuleRetriever()
    return _retriever


# ---------------------------------------------------------------------------
# Request body schemas (keep these simple and clear)
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    default_date: str | None = None


class ChatDecisionRequest(BaseModel):
    decision_id: str
    approved: bool
    # Accepted only for backwards compatibility; ignored server-side to prevent tampering.
    pending_request: dict[str, Any] | None = None


class DisputeAnalyzeRequest(BaseModel):
    transaction_id: str
    user_note: str = ""


class DisputeFileRequest(BaseModel):
    transaction_id: str
    issue_summary: str
    draft_text: str
    citations: list[dict[str, Any]]
    user_approved: bool


# ---------------------------------------------------------------------------
# Small helper to list deadlines directly from retrieved RBI clause text
# (Never invents rules — only pulls numbers/timelines present in cited chunks.)
# ---------------------------------------------------------------------------

def _extract_deadlines(retrieval: dict[str, Any]) -> list[dict[str, str]]:
    """Return short deadline notes citing the exact retrieved file and page."""
    if not retrieval.get("found"):
        return []
    deadlines: list[dict[str, str]] = []
    seen: set[str] = set()
    patterns = [
        (r"T\s*\+\s*1\s*day", "Reversal/resolution within T + 1 day"),
        (r"T\s*\+\s*5\s*days?", "Reversal/adjustment within T + 5 days"),
        (r"100/?-?\s*per day", "Delay compensation of Rs 100 per day beyond TAT"),
        (r"three working days", "Report within 3 working days for zero liability"),
        (r"four to seven working days", "Report in 4 to 7 working days for capped liability"),
        (r"10 working days", "Shadow reversal within 10 working days of notification"),
        (r"90 days", "Final resolution within 90 days of complaint receipt"),
        (
            r"third-party breach.*five calendar days|five calendar days.*occurrence",
            "Report within 5 calendar days of occurrence (third-party breach / 1930 portal for para 76T)",
        ),
        (
            r"credit card.*five calendar days|shadow reversal.*five calendar days",
            "Credit cards only: shadow reversal within 5 calendar days of notification (para 76R)",
        ),
        (
            r"within five calendar days of receipt of the application",
            "Small-value fraud payout within 5 calendar days of receiving claim form (para 76T(5))",
        ),
        (r"45 calendar days", "Domestic complaint resolution within 45 calendar days"),
        (r"60 calendar days", "Cross-border complaint resolution within 60 calendar days"),
    ]
    for chunk in retrieval.get("chunks", []):
        text = " ".join(chunk.get("text", "").split())
        src = chunk.get("source_file", "")
        page = chunk.get("page", "")
        for pat, label in patterns:
            if re.search(pat, text, flags=re.IGNORECASE) and label not in seen:
                seen.add(label)
                deadlines.append({"label": label, "source": f"{src}, p. {page}"})
    return deadlines


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health() -> dict[str, Any]:
    """Simple readiness check used by run.py and Streamlit."""
    return {"status": "ok"}


@app.get("/api/dashboard")
def get_dashboard(as_of_date: str | None = Query(default=None)) -> dict[str, Any]:
    """Return summary KPIs and recent transactions for the Dashboard page."""
    ref_date = as_of_date or date.today().isoformat()
    wallet = _store.get_wallet_balance(as_of_date=ref_date)
    all_txns = _store.get_transaction_history(limit=0)
    audit_entries = _store.get_audit_log(limit=0)
    complaints = _store.get_complaints()

    filed_txn_ids = {c.get("transaction_id") for c in complaints}

    # Count blocked payments recorded by the guard (plus blocked sample transactions)
    blocked_guard_count = sum(
        1 for entry in audit_entries if str(entry.get("decision", "")).upper() == "BLOCK"
    )
    blocked_txn_count = sum(
        1 for txn in all_txns if str(txn.get("status", "")).lower() == "blocked"
    )

    # Open disputes = failed_debited or disputed transactions with no filed complaint yet
    open_disputes_count = sum(
        1
        for txn in all_txns
        if str(txn.get("status", "")).lower() in {"failed_debited", "disputed"}
        and txn.get("id") not in filed_txn_ids
    )

    return {
        "as_of_date": ref_date,
        "wallet_balance": wallet["balance"],
        "rolling_7d_spend": wallet["rolling_7d_spend"],
        "weekly_limit": WEEKLY_BLOCK_LIMIT_INR,
        "weekly_window_days": WEEKLY_WINDOW_DAYS,
        "blocked_payments": blocked_guard_count,
        "blocked_sample_transactions": blocked_txn_count,
        "open_disputes": open_disputes_count,
        "filed_complaints": len(complaints),
        "total_transactions": len(all_txns),
        "recent_transactions": all_txns[:10],
    }


@app.get("/api/transactions")
def list_transactions(
    search: str = Query(default=""),
    status: str | None = Query(default=None),
    date_from: str | None = Query(default=None),
    date_to: str | None = Query(default=None),
    limit: int = Query(default=500, ge=1, le=1000),
) -> list[dict[str, Any]]:
    """Return filtered synthetic transactions."""
    rows = _store.get_transaction_history(
        limit=limit,
        status=status if status and status != "all" else None,
        date_from=date_from or None,
        date_to=date_to or None,
    )
    q = search.strip().lower()
    if q:
        rows = [
            r
            for r in rows
            if q in str(r.get("id", "")).lower()
            or q in str(r.get("payee", "")).lower()
            or q in str(r.get("channel", "")).lower()
            or q in str(r.get("category", "")).lower()
            or q in str(r.get("description", "")).lower()
        ]
    return rows


@app.post("/api/chat")
def chat_payment(body: ChatRequest) -> dict[str, Any]:
    """Run the existing Shopping Agent through the guard-gated MCP server."""
    try:
        state = run_shopping_request(
            body.message,
            default_date=body.default_date or date.today().isoformat(),
            tool_caller=call_mcp_tool,
        )
        return dict(state)
    except Exception:
        logger.exception("Error in /api/chat")
        raise HTTPException(status_code=500, detail="Could not process payment request.") from None


@app.post("/api/chat/decision")
def chat_decision(body: ChatDecisionRequest) -> dict[str, Any]:
    """Handle Approve or Reject using ONLY the server-saved pending ASK request."""
    try:
        result = _store.approve_pending_payment(body.decision_id, approved=body.approved)
        if result.get("status") == "NOT_FOUND":
            raise HTTPException(status_code=404, detail="Pending approval not found.")
        return result
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error in /api/chat/decision")
        raise HTTPException(status_code=500, detail="Could not save approval decision.") from None


@app.post("/api/disputes/analyze")
def analyze_dispute(body: DisputeAnalyzeRequest) -> dict[str, Any]:
    """Run the existing Dispute Agent + date-aware RAG for one transaction."""
    try:
        retriever = _get_retriever()
        state = run_dispute_draft(
            body.transaction_id,
            user_note=body.user_note,
            retriever=retriever,
            tool_caller=call_mcp_tool,
        )
        if state.get("status") == "NOT_FOUND":
            raise HTTPException(status_code=404, detail=f"Transaction {body.transaction_id} not found.")
        payload = dict(state)
        payload["deadlines"] = _extract_deadlines(payload.get("retrieval", {}))
        return payload
    except HTTPException:
        raise
    except Exception:
        logger.exception("Error in /api/disputes/analyze")
        raise HTTPException(status_code=500, detail="Dispute analysis failed. Please try again.") from None


@app.post("/api/disputes/file")
def file_dispute(body: DisputeFileRequest) -> dict[str, Any]:
    """File a mock complaint via MCP — only when user_approved is True."""
    try:
        state = {
            "transaction_id": body.transaction_id,
            "issue_summary": body.issue_summary,
            "draft_text": body.draft_text,
            "citations": body.citations,
        }
        return approve_and_file_complaint(
            state,
            user_approved=body.user_approved,
            edited_draft=body.draft_text,
            tool_caller=call_mcp_tool,
        )
    except Exception:
        logger.exception("Error in /api/disputes/file")
        raise HTTPException(status_code=500, detail="Could not file complaint. Please try again.") from None


@app.get("/api/complaints")
def list_complaints() -> list[dict[str, Any]]:
    """Return filed mock complaints (newest first)."""
    return list(reversed(_store.get_complaints()))


@app.get("/api/audit-log")
def list_audit_log(
    decision: str | None = Query(default=None),
    search: str = Query(default=""),
    limit: int = Query(default=500, ge=1, le=2000),
) -> list[dict[str, Any]]:
    """Return guard audit log entries (newest first) with optional filters."""
    entries = list(reversed(_store.get_audit_log(limit=limit)))
    if decision and decision.lower() != "all":
        entries = [e for e in entries if str(e.get("decision", "")).upper() == decision.upper()]
    q = search.strip().lower()
    if q:
        entries = [
            e
            for e in entries
            if q in str(e.get("decision_id", "")).lower()
            or q in str((e.get("request") or {}).get("payee", "")).lower()
            or q in " ".join(e.get("reasons", [])).lower()
        ]
    return entries


@app.get("/api/audit-log/export")
def export_audit_log_csv() -> StreamingResponse:
    """Download the full guard audit log as a CSV file."""
    entries = list(reversed(_store.get_audit_log(limit=2000)))
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["timestamp", "decision_id", "decision", "amount_inr", "payee", "category", "reasons"])
    for e in entries:
        req = e.get("request") or {}
        writer.writerow(
            [
                e.get("timestamp", ""),
                e.get("decision_id", ""),
                e.get("decision", ""),
                req.get("amount", ""),
                req.get("payee", ""),
                req.get("category", ""),
                " | ".join(e.get("reasons", [])),
            ]
        )
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=audit_log.csv"},
    )


@app.get("/api/rules")
def get_rules() -> dict[str, Any]:
    """Return the deterministic spending rules, trusted payees, and source PDFs."""
    return {
        "rules": [
            {
                "priority": 1,
                "decision": "BLOCK",
                "title": "Category restriction",
                "detail": f"Only {', '.join(sorted(ALLOWED_CATEGORIES))} payments are allowed. Everything else is blocked.",
            },
            {
                "priority": 1,
                "decision": "BLOCK",
                "title": "Per-order limit",
                "detail": f"Any single order above Rs {ORDER_BLOCK_LIMIT_INR:,.2f} is blocked.",
            },
            {
                "priority": 1,
                "decision": "BLOCK",
                "title": "7-day rolling limit",
                "detail": f"If total spending over {WEEKLY_WINDOW_DAYS} days exceeds Rs {WEEKLY_BLOCK_LIMIT_INR:,.2f}, the payment is blocked.",
            },
            {
                "priority": 1,
                "decision": "BLOCK",
                "title": "Urgent unknown payee",
                "detail": "Payments to an unknown payee marked as urgent are blocked.",
            },
            {
                "priority": 2,
                "decision": "ASK",
                "title": "Approval threshold",
                "detail": f"Grocery orders above Rs {ASK_THRESHOLD_INR:,.2f} (and within all limits) require your approval.",
            },
            {
                "priority": 3,
                "decision": "APPROVE",
                "title": "Auto-approved",
                "detail": "Allowed category, within all limits, not urgent to an unknown payee.",
            },
        ],
        "trusted_payees": sorted(KNOWN_PAYEES),
        "limits": {
            "ask_threshold_inr": ASK_THRESHOLD_INR,
            "order_block_limit_inr": ORDER_BLOCK_LIMIT_INR,
            "weekly_block_limit_inr": WEEKLY_BLOCK_LIMIT_INR,
            "weekly_window_days": WEEKLY_WINDOW_DAYS,
        },
        "source_documents": [
            {
                "file": FAILED_TXN_PDF.name,
                "covers": "Failed or debited-but-not-credited payments",
                "issued": "20 Sep 2019",
                "effective": "15 Oct 2019",
            },
            {
                "file": CONDUCT_2025_PDF.name,
                "covers": "Unauthorised transactions before 1 Jan 2027 (Ch. I definitions & Ch. IV Sec. C, D)",
                "issued": "28 Nov 2025",
                "effective": "28 Nov 2025",
            },
            {
                "file": AMENDMENT_2026_PDF.name,
                "covers": f"Fraudulent transactions from {AMENDMENT_EFFECTIVE_DATE.strftime('%d %b %Y')} (Section DA)",
                "issued": "24 Jun 2026",
                "effective": "1 Jan 2027",
            },
        ],
        "known_gaps": [
            "No NPCI documents are loaded yet.",
            "No specific duplicate-charge rule exists in the three provided RBI PDFs.",
        ],
    }
