"""Deterministic Payment Guard — NO LLM calls allowed here.

Rules (BLOCK rules are always evaluated first and take priority over ASK/APPROVE):
1. Allowed category: 'groceries'. Anything else -> BLOCK.
2. Amount > Rs 2000 per order -> BLOCK.
3. Rolling 7-day spend + amount > Rs 5000 -> BLOCK.
4. Unknown payee marked urgent -> BLOCK.
5. Amount > Rs 1000 -> ASK user for approval.
6. Otherwise -> APPROVE.

Every single decision is appended to data/audit_log.jsonl with its exact reason(s).
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable, Literal

from src.config import (
    ALLOWED_CATEGORIES,
    ASK_THRESHOLD_INR,
    AUDIT_LOG_FILE,
    KNOWN_PAYEES,
    ORDER_BLOCK_LIMIT_INR,
    WEEKLY_BLOCK_LIMIT_INR,
    WEEKLY_WINDOW_DAYS,
)

DecisionType = Literal["APPROVE", "ASK", "BLOCK"]

# Statuses that count toward the rolling 7-day spend total.
SPEND_COUNTING_STATUSES = frozenset({"completed", "pending", "failed_debited", "disputed"})


def _to_money(value: float | int | str | Decimal) -> Decimal:
    """Convert a finite numeric value safely to exact 2-decimal-place Decimal (INR)."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Amount must be a finite number.")
    try:
        dec = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Amount is not a valid number.") from exc
    if not dec.is_finite():
        raise ValueError("Amount must be a finite number.")
    return dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class PaymentRequest:
    """Structured payment request passed to PaymentGuard."""

    amount: float
    payee: str
    category: str
    date: str  # ISO YYYY-MM-DD
    urgent: bool = False
    known_payee: bool | None = None
    channel: str = "UPI"
    description: str = ""


@dataclass(frozen=True)
class GuardDecision:
    """Result returned by PaymentGuard.evaluate()."""

    decision_id: str
    timestamp: str
    decision: DecisionType
    reasons: list[str]
    request: dict[str, Any]
    rolling_7d_spend_before: float
    rolling_7d_spend_after: float
    triggered_rules: list[str]
    request_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_rolling_7d_spend(
    transactions: Iterable[dict[str, Any]],
    as_of_date: date,
    window_days: int = WEEKLY_WINDOW_DAYS,
) -> Decimal:
    """Sum spend over the inclusive 7-day window [as_of_date - (window_days - 1), as_of_date]."""
    start_date = as_of_date - timedelta(days=window_days - 1)
    total = Decimal("0.00")
    for txn in transactions:
        status = str(txn.get("status", "")).lower()
        if status not in SPEND_COUNTING_STATUSES:
            continue
        raw_date = txn.get("date")
        if not raw_date:
            continue
        txn_date = date.fromisoformat(str(raw_date)[:10])
        if start_date <= txn_date <= as_of_date:
            total += _to_money(txn.get("amount", 0))
    return total


def is_known_payee(payee: str, explicit_flag: bool | None = None) -> bool:
    """Determine if a payee is trusted using the server-side allowlist.

    SECURITY: An explicit False can downgrade a payee to unknown (stricter),
    but an explicit True NEVER bypasses the server-side KNOWN_PAYEES allowlist.
    """
    if explicit_flag is False:
        return False
    normalized = payee.strip().lower()
    return any(known.lower() == normalized for known in KNOWN_PAYEES)


class PaymentGuard:
    """Plain deterministic rule engine with append-only JSONL audit logging."""

    def __init__(self, audit_log_path: Path = AUDIT_LOG_FILE) -> None:
        self.audit_log_path = audit_log_path

    def evaluate(
        self,
        request: PaymentRequest,
        recent_transactions: Iterable[dict[str, Any]],
        *,
        log_decision: bool = True,
        request_id: str | None = None,
    ) -> GuardDecision:
        """Evaluate a PaymentRequest against all deterministic rules.

        BLOCK rules are checked first and ALWAYS take priority over ASK/APPROVE.
        """
        amount_valid = True
        try:
            amount = _to_money(request.amount)
        except ValueError:
            amount = Decimal("0.00")
            amount_valid = False

        ask_limit = _to_money(ASK_THRESHOLD_INR)
        order_limit = _to_money(ORDER_BLOCK_LIMIT_INR)
        weekly_limit = _to_money(WEEKLY_BLOCK_LIMIT_INR)

        category_norm = request.category.strip().lower()
        order_date = date.fromisoformat(request.date[:10])
        payee_known = is_known_payee(request.payee, request.known_payee)

        rolling_before = compute_rolling_7d_spend(recent_transactions, order_date)
        rolling_after = rolling_before + (amount if amount > 0 else Decimal("0.00"))

        block_reasons: list[str] = []
        block_rules: list[str] = []
        ask_reasons: list[str] = []
        ask_rules: list[str] = []

        # --- Sanity check ---
        if not amount_valid:
            block_reasons.append(
                f"Invalid amount {request.amount!r}: must be a finite number greater than Rs 0.00."
            )
            block_rules.append("INVALID_AMOUNT")
        elif amount <= Decimal("0.00"):
            block_reasons.append(
                f"Invalid amount Rs {amount:.2f}: payment amount must be greater than Rs 0.00."
            )
            block_rules.append("INVALID_AMOUNT")

        # --- BLOCK rules (highest priority) ---
        if category_norm not in ALLOWED_CATEGORIES:
            allowed_str = ", ".join(sorted(ALLOWED_CATEGORIES))
            block_reasons.append(
                f"Category '{request.category}' is not allowed (only: {allowed_str})."
            )
            block_rules.append("CATEGORY_NOT_ALLOWED")

        if amount > order_limit:
            block_reasons.append(
                f"Amount Rs {amount:.2f} exceeds per-order limit of Rs {order_limit:.2f}."
            )
            block_rules.append("PER_ORDER_LIMIT_EXCEEDED")

        if rolling_after > weekly_limit:
            block_reasons.append(
                f"7-day total Rs {rolling_after:.2f} (existing Rs {rolling_before:.2f} + "
                f"Rs {amount:.2f}) exceeds weekly limit of Rs {weekly_limit:.2f}."
            )
            block_rules.append("WEEKLY_LIMIT_EXCEEDED")

        if (not payee_known) and request.urgent:
            block_reasons.append(
                f"Unknown payee '{request.payee}' marked urgent (common scam pattern)."
            )
            block_rules.append("URGENT_UNKNOWN_PAYEE")

        # --- ASK rules (evaluated only if no BLOCK rule fired) ---
        if amount > ask_limit:
            ask_reasons.append(
                f"Amount Rs {amount:.2f} exceeds Rs {ask_limit:.2f} auto-approve threshold; "
                "user approval required."
            )
            ask_rules.append("AMOUNT_REQUIRES_APPROVAL")

        # --- Final priority resolution: BLOCK > ASK > APPROVE ---
        if block_reasons:
            decision: DecisionType = "BLOCK"
            reasons = block_reasons
            triggered = block_rules + ask_rules
        elif ask_reasons:
            decision = "ASK"
            reasons = ask_reasons
            triggered = ask_rules
        else:
            decision = "APPROVE"
            reasons = [
                f"Allowed category '{category_norm}', amount Rs {amount:.2f} <= "
                f"Rs {ask_limit:.2f}, 7-day total Rs {rolling_after:.2f} <= "
                f"Rs {weekly_limit:.2f}, and not an urgent unknown payee."
            ]
            triggered = []

        req_snapshot = {
            "amount": float(amount),
            "payee": request.payee,
            "category": request.category,
            "date": order_date.isoformat(),
            "urgent": request.urgent,
            "known_payee": payee_known,
            "channel": request.channel,
            "description": request.description,
        }

        result = GuardDecision(
            decision_id=f"GRD-{uuid.uuid4().hex[:10].upper()}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            decision=decision,
            reasons=reasons,
            request=req_snapshot,
            rolling_7d_spend_before=float(rolling_before),
            rolling_7d_spend_after=float(rolling_after),
            triggered_rules=triggered,
            request_id=request_id,
        )

        if log_decision:
            self.append_log(result.to_dict())

        return result

    def append_log(self, entry: dict[str, Any]) -> None:
        """Append one JSON record to the audit log file."""
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def log_followup(
        self,
        decision_id: str,
        outcome: str,
        reason: str,
        *,
        txn_id: str | None = None,
    ) -> dict[str, Any]:
        """Log a follow-up event (e.g., USER_APPROVED_ASK, USER_REJECTED_ASK, PAID, INSUFFICIENT_FUNDS)."""
        entry = {
            "decision_id": decision_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "decision": outcome,
            "reasons": [reason],
            "txn_id": txn_id,
        }
        self.append_log(entry)
        return entry

    def read_log(self) -> list[dict[str, Any]]:
        """Read all audit log entries in chronological order."""
        if not self.audit_log_path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.audit_log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                entries.append(json.loads(line))
        return entries
