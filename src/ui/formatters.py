"""Small presentation helpers for Agent Payment Guard UI.

Keeps number formatting (Indian rupee style) and text+colour status badges
in one easy-to-read place.
"""

from __future__ import annotations

import html
from decimal import Decimal, ROUND_HALF_UP


def format_inr(amount: float | int | str | Decimal) -> str:
    """Format a number as full Indian Rupees, e.g. ₹1,23,456.78.

    Examples:
        0        -> ₹0.00
        500      -> ₹500.00
        15000    -> ₹15,000.00
        123456.7 -> ₹1,23,456.70
    """
    val = Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    sign = "-" if val < 0 else ""
    val = abs(val)

    integer_part, frac_part = f"{val:.2f}".split(".")
    if len(integer_part) <= 3:
        grouped = integer_part
    else:
        last_three = integer_part[-3:]
        rest = integer_part[:-3]
        # Indian grouping puts a comma every 2 digits to the left of the last 3 digits.
        pairs: list[str] = []
        while len(rest) > 2:
            pairs.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            pairs.insert(0, rest)
        grouped = ",".join(pairs) + "," + last_three

    return f"{sign}₹{grouped}.{frac_part}"


def status_badge_html(raw_status: str | None) -> str:
    """Return an HTML pill badge that ALWAYS shows a clear text label."""
    key = (raw_status or "").strip().lower()

    mapping: dict[str, tuple[str, str]] = {
        # Green = approved / completed / paid
        "approve": ("Approved", "badge-green"),
        "approved": ("Approved", "badge-green"),
        "paid": ("Paid", "badge-green"),
        "user_approved_paid": ("Approved & Paid", "badge-green"),
        "completed": ("Completed", "badge-green"),
        "filed": ("Filed (mock)", "badge-green"),
        "filed_mock": ("Filed (mock)", "badge-green"),
        # Amber = needs approval / waiting
        "ask": ("Needs approval", "badge-amber"),
        "ask_user": ("Needs approval", "badge-amber"),
        "awaiting_approval": ("Awaiting approval", "badge-amber"),
        "pending": ("Pending", "badge-amber"),
        "disputed": ("Disputed", "badge-amber"),
        # Red = blocked / rejected / failed
        "block": ("Blocked", "badge-red"),
        "blocked": ("Blocked", "badge-red"),
        "block_override_denied": ("Blocked", "badge-red"),
        "rejected": ("Rejected", "badge-red"),
        "user_rejected": ("Rejected", "badge-red"),
        "insufficient_funds": ("Insufficient funds", "badge-red"),
        "failed_debited": ("Failed (debited)", "badge-red"),
        # Neutral slate
        "reversed": ("Reversed", "badge-slate"),
        "no_rule_in_docs": ("No rule found", "badge-slate"),
    }

    label, css_class = mapping.get(key, (raw_status or "Unknown", "badge-slate"))
    return f'<span class="badge {css_class}"><span class="badge-dot"></span>{html.escape(label)}</span>'


def escape_text(value: object) -> str:
    """Safely escape text before placing it inside an HTML snippet."""
    return html.escape("" if value is None else str(value))
