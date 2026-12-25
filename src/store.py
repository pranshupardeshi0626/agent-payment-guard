"""Mock storage layer for Agent Payment Guard.

All balances, transactions, and complaints are fake local JSON/JSONL files.
SECURITY INVARIANT: The only method that can debit the wallet is `make_payment`,
which ALWAYS evaluates the deterministic PaymentGuard first. There is no raw
debit method, and a BLOCK decision can never be overridden with user_approved=True.
"""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from src.config import (
    AUDIT_LOG_FILE,
    COMPLAINTS_FILE,
    INITIAL_WALLET_BALANCE_INR,
    TRANSACTIONS_FILE,
    WALLET_FILE,
)
from src.guard import PaymentGuard, PaymentRequest, _to_money, compute_rolling_7d_spend


class MockPaymentStore:
    """Thread-safe-enough local JSON store behind the PaymentGuard."""

    def __init__(
        self,
        *,
        wallet_path: Path = WALLET_FILE,
        transactions_path: Path = TRANSACTIONS_FILE,
        audit_log_path: Path = AUDIT_LOG_FILE,
        complaints_path: Path = COMPLAINTS_FILE,
    ) -> None:
        self.wallet_path = wallet_path
        self.transactions_path = transactions_path
        self.audit_log_path = audit_log_path
        self.complaints_path = complaints_path
        self.pending_path = audit_log_path.parent / "pending_approvals.json"
        self.guard = PaymentGuard(audit_log_path=audit_log_path)

    # ---- Pending ASK approvals (server-side source of truth) ----
    def _load_pending(self) -> dict[str, dict[str, Any]]:
        if not self.pending_path.exists():
            return {}
        return json.loads(self.pending_path.read_text(encoding="utf-8"))

    def _save_pending(self, pending: dict[str, dict[str, Any]]) -> None:
        self.pending_path.parent.mkdir(parents=True, exist_ok=True)
        self.pending_path.write_text(json.dumps(pending, indent=2), encoding="utf-8")

    def _find_paid_by_request_id(self, request_id: str) -> dict[str, Any] | None:
        """Return existing PAID audit entry for an idempotency request_id, if any."""
        for entry in self.guard.read_log():
            if entry.get("request_id") == request_id and entry.get("decision") in {"PAID", "USER_APPROVED_PAID"}:
                return entry
        return None

    # ---- Wallet ----
    def _load_wallet(self) -> dict[str, Any]:
        if not self.wallet_path.exists():
            self.wallet_path.parent.mkdir(parents=True, exist_ok=True)
            state = {
                "currency": "INR",
                "balance": INITIAL_WALLET_BALANCE_INR,
                "note": "Synthetic fake wallet balance for learning only.",
            }
            self.wallet_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            return state
        return json.loads(self.wallet_path.read_text(encoding="utf-8"))

    def _save_wallet(self, state: dict[str, Any]) -> None:
        self.wallet_path.parent.mkdir(parents=True, exist_ok=True)
        self.wallet_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def get_wallet_balance(self, as_of_date: str | None = None) -> dict[str, Any]:
        """Return fake wallet balance plus current 7-day rolling spend."""
        wallet = self._load_wallet()
        ref_date = date.fromisoformat(as_of_date[:10]) if as_of_date else date.today()
        txns = self._load_transactions()
        rolling = compute_rolling_7d_spend(txns, ref_date)
        return {
            "currency": wallet.get("currency", "INR"),
            "balance": round(float(wallet.get("balance", 0.0)), 2),
            "as_of_date": ref_date.isoformat(),
            "rolling_7d_spend": float(rolling),
            "note": "Fake wallet for learning only.",
        }

    # ---- Transactions ----
    def _load_transactions(self) -> list[dict[str, Any]]:
        if not self.transactions_path.exists():
            return []
        return json.loads(self.transactions_path.read_text(encoding="utf-8"))

    def _save_transactions(self, txns: list[dict[str, Any]]) -> None:
        self.transactions_path.parent.mkdir(parents=True, exist_ok=True)
        self.transactions_path.write_text(json.dumps(txns, indent=2), encoding="utf-8")

    def get_transaction_history(
        self,
        *,
        limit: int = 25,
        status: str | None = None,
        category: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        txn_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query synthetic transactions (most recent first unless filtered by ID)."""
        txns = self._load_transactions()
        results: list[dict[str, Any]] = []
        for t in txns:
            if txn_id and t.get("id") != txn_id:
                continue
            if status and str(t.get("status", "")).lower() != status.lower():
                continue
            if category and str(t.get("category", "")).lower() != category.lower():
                continue
            if date_from and str(t.get("date", "")) < date_from:
                continue
            if date_to and str(t.get("date", "")) > date_to:
                continue
            results.append(t)

        results.sort(key=lambda x: (x.get("date", ""), x.get("id", "")), reverse=True)
        if limit > 0:
            results = results[:limit]
        return results

    def _next_txn_id(self, txns: list[dict[str, Any]]) -> str:
        max_num = 0
        for t in txns:
            tid = str(t.get("id", ""))
            if tid.startswith("TXN-"):
                tail = tid[4:]
                if tail.isdigit():
                    max_num = max(max_num, int(tail))
        return f"TXN-{max_num + 1:04d}"

    # ---- Guard-gated payment (ONLY path that debits wallet) ----
    def make_payment(
        self,
        *,
        amount: float,
        payee: str,
        category: str,
        txn_date: str | None = None,
        urgent: bool = False,
        known_payee: bool | None = None,
        channel: str = "UPI",
        description: str = "",
        user_approved: bool = False,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Attempt a payment — ALWAYS gated by the deterministic PaymentGuard."""
        pay_date = txn_date or date.today().isoformat()
        txns = self._load_transactions()
        req = PaymentRequest(
            amount=amount,
            payee=payee,
            category=category,
            date=pay_date,
            urgent=urgent,
            known_payee=known_payee,
            channel=channel,
            description=description,
        )

        # Idempotency check: if this request_id was already paid, return cleanly without double-debiting.
        if request_id:
            existing = self._find_paid_by_request_id(request_id)
            if existing is not None:
                txn_list = (
                    self.get_transaction_history(txn_id=existing.get("txn_id"), limit=1)
                    if existing.get("txn_id")
                    else []
                )
                return {
                    "status": "PAID",
                    "guard_decision": "APPROVE",
                    "decision_id": existing.get("decision_id"),
                    "reasons": [
                        f"Duplicate request_id '{request_id}' ignored; returning original payment receipt."
                    ],
                    "wallet_balance": self.get_wallet_balance(pay_date)["balance"],
                    "transaction": txn_list[0] if txn_list else None,
                    "idempotent_replay": True,
                }

        # Every payment attempt goes through PaymentGuard FIRST.
        decision = self.guard.evaluate(req, txns, log_decision=True, request_id=request_id)

        # Rule 1: BLOCK can NEVER be overridden, even if user_approved=True.
        if decision.decision == "BLOCK":
            if user_approved:
                self.guard.log_followup(
                    decision.decision_id,
                    "BLOCK_OVERRIDE_DENIED",
                    "Blocked payment cannot be overridden by user_approved=True.",
                )
            return {
                "status": "BLOCKED",
                "guard_decision": decision.decision,
                "decision_id": decision.decision_id,
                "reasons": decision.reasons,
                "triggered_rules": decision.triggered_rules,
                "rolling_7d_spend_before": decision.rolling_7d_spend_before,
                "wallet_balance": self.get_wallet_balance(pay_date)["balance"],
                "transaction": None,
            }

        # Rule 2: ASK pauses until explicit user approval (saved server-side by decision_id).
        if decision.decision == "ASK" and not user_approved:
            pending = self._load_pending()
            pending[decision.decision_id] = {
                "request": decision.request,
                "consumed": False,
                "created_at": decision.timestamp,
            }
            self._save_pending(pending)
            return {
                "status": "ASK_USER",
                "guard_decision": decision.decision,
                "decision_id": decision.decision_id,
                "reasons": decision.reasons,
                "triggered_rules": decision.triggered_rules,
                "rolling_7d_spend_before": decision.rolling_7d_spend_before,
                "rolling_7d_spend_after": decision.rolling_7d_spend_after,
                "wallet_balance": self.get_wallet_balance(pay_date)["balance"],
                "pending_request": decision.request,
                "transaction": None,
            }

        # Rule 3: Execute debit only for APPROVE or user-approved ASK.
        wallet = self._load_wallet()
        balance = _to_money(wallet.get("balance", 0.0))
        amt = _to_money(amount)

        if balance < amt:
            reason = (
                f"Insufficient fake wallet balance: available Rs {balance:.2f}, "
                f"required Rs {amt:.2f}."
            )
            self.guard.log_followup(decision.decision_id, "INSUFFICIENT_FUNDS", reason)
            return {
                "status": "INSUFFICIENT_FUNDS",
                "guard_decision": decision.decision,
                "decision_id": decision.decision_id,
                "reasons": [reason],
                "wallet_balance": float(balance),
                "transaction": None,
            }

        new_balance = balance - amt
        wallet["balance"] = float(new_balance)
        self._save_wallet(wallet)

        txn_id = self._next_txn_id(txns)
        txn_record = {
            "id": txn_id,
            "date": pay_date[:10],
            "amount": float(amt),
            "payee": payee,
            "category": category.strip().lower(),
            "status": "completed",
            "channel": channel,
            "known_payee": decision.request["known_payee"],
            "urgent": urgent,
            "reported_date": None,
            "cyber_portal_reported": False,
            "description": description or f"Payment approved via guard ({decision.decision_id})",
        }
        txns.append(txn_record)
        self._save_transactions(txns)

        followup_outcome = "USER_APPROVED_PAID" if (decision.decision == "ASK" and user_approved) else "PAID"
        followup_entry = self.guard.log_followup(
            decision.decision_id,
            followup_outcome,
            f"Debited Rs {amt:.2f} to '{payee}' (new balance Rs {new_balance:.2f}).",
            txn_id=txn_id,
        )
        if request_id:
            followup_entry["request_id"] = request_id
            # Log an explicit idempotency lookup entry so retries are prevented safely.
            self.guard.append_log(
                {
                    "decision_id": decision.decision_id,
                    "timestamp": followup_entry["timestamp"],
                    "decision": followup_outcome,
                    "reasons": [f"Idempotency recorded for request_id '{request_id}'."],
                    "txn_id": txn_id,
                    "request_id": request_id,
                }
            )

        return {
            "status": "PAID",
            "guard_decision": decision.decision,
            "decision_id": decision.decision_id,
            "reasons": decision.reasons,
            "wallet_balance": float(new_balance),
            "transaction": txn_record,
        }

    def approve_pending_payment(self, decision_id: str, *, approved: bool) -> dict[str, Any]:
        """Resolve a saved ASK decision using ONLY the server-saved request (ignores client edits)."""
        pending = self._load_pending()
        record = pending.get(decision_id)
        if not record:
            return {
                "status": "NOT_FOUND",
                "decision_id": decision_id,
                "reasons": [f"No pending approval found for decision '{decision_id}'."],
            }
        if record.get("consumed"):
            return {
                "status": "ALREADY_PROCESSED",
                "decision_id": decision_id,
                "reasons": [f"Decision '{decision_id}' was already processed and cannot be replayed."],
            }

        # Mark consumed before executing so double-clicks cannot debit twice.
        record["consumed"] = True
        record["outcome"] = "APPROVED" if approved else "REJECTED"
        self._save_pending(pending)

        saved_req = record["request"]
        if not approved:
            self.record_user_rejection(
                decision_id,
                f"User rejected ASK prompt for Rs {saved_req.get('amount')} to {saved_req.get('payee')}.",
            )
            return {
                "status": "REJECTED",
                "decision_id": decision_id,
                "reasons": ["User rejected the payment request. No money was debited."],
            }

        return self.make_payment(
            amount=float(saved_req["amount"]),
            payee=str(saved_req["payee"]),
            category=str(saved_req["category"]),
            txn_date=str(saved_req["date"]),
            urgent=bool(saved_req.get("urgent", False)),
            known_payee=None,  # Re-check server allowlist fresh at payment time.
            channel=str(saved_req.get("channel", "UPI")),
            description=str(saved_req.get("description", "")),
            user_approved=True,
            request_id=f"approval:{decision_id}",
        )

    def record_user_rejection(self, decision_id: str, reason: str = "User rejected ASK prompt.") -> dict[str, Any]:
        """Log when a user clicks Reject on an ASK prompt."""
        return self.guard.log_followup(decision_id, "USER_REJECTED", reason)

    # ---- Audit log ----
    def get_audit_log(self, limit: int = 100) -> list[dict[str, Any]]:
        entries = self.guard.read_log()
        if limit > 0:
            return entries[-limit:]
        return entries

    # ---- Complaints (human-approved only) ----
    def file_complaint(
        self,
        *,
        transaction_id: str,
        issue_summary: str,
        draft_text: str,
        citations: list[dict[str, Any]],
        user_approved: bool = False,
    ) -> dict[str, Any]:
        """File a mock complaint ONLY after explicit user approval."""
        if not user_approved:
            return {
                "status": "APPROVAL_REQUIRED",
                "message": "Complaint was NOT filed because explicit user approval is required.",
                "complaint_id": None,
            }

        txn_list = self.get_transaction_history(txn_id=transaction_id, limit=1)
        if not txn_list:
            return {
                "status": "NOT_FOUND",
                "message": f"Transaction '{transaction_id}' does not exist.",
                "complaint_id": None,
            }

        complaint_id = f"CMP-{uuid.uuid4().hex[:8].upper()}"
        record = {
            "complaint_id": complaint_id,
            "filed_at": datetime.now(timezone.utc).isoformat(),
            "transaction_id": transaction_id,
            "transaction_date": txn_list[0]["date"],
            "amount": txn_list[0]["amount"],
            "payee": txn_list[0]["payee"],
            "issue_summary": issue_summary,
            "draft_text": draft_text,
            "citations": citations,
            "status": "FILED_MOCK",
            "note": "Mock complaint stored locally. Not sent to any real bank or RBI.",
        }
        self.complaints_path.parent.mkdir(parents=True, exist_ok=True)
        with self.complaints_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        return {
            "status": "FILED",
            "complaint_id": complaint_id,
            "complaint": record,
        }

    def get_complaints(self) -> list[dict[str, Any]]:
        if not self.complaints_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.complaints_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows
