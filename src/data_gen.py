"""Generate 300 synthetic transactions and a separate ground-truth answer key.

All data is completely fake (learning project). The answer key is saved under
eval/answer_key.json so that agents and the MCP server never have access to it.
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.config import (
    AMENDMENT_EFFECTIVE_DATE,
    ANSWER_KEY_FILE,
    DATA_DIR,
    EVAL_DIR,
    INITIAL_WALLET_BALANCE_INR,
    KNOWN_PAYEES,
    TRANSACTIONS_FILE,
    WALLET_FILE,
)

TOTAL_TRANSACTIONS = 300
PRE_CUTOVER_COUNT = 150
POST_CUTOVER_COUNT = 150

CHANNELS = ["UPI", "CARD_CNP", "CARD_POS", "IMPS", "PPI_WALLET"]
NON_GROCERY_CATEGORIES = {
    "electronics": ["VoltTech Online", "GadgetBazaar", "PixelStore India"],
    "dining": ["SpiceRoute Bistro", "UrbanTiffin", "BrewCorner Cafe"],
    "travel": ["QuickCab Rides", "RailEase Booking", "SkyHop Travel"],
    "entertainment": ["CinePulse", "StreamBox Plus", "EventPass"],
    "utilities": ["PowerGrid Bill", "FiberNet ISP", "CityGas Utility"],
}
SCAM_PAYEES = [
    "QuickPrize Claims",
    "UrgentKYC Desk",
    "InstantRefund Hub",
    "Unknown Merchant 9841",
    "FastCrypto P2P",
    "FakeCourier Fee",
]
TRUSTED_GROCERY_PAYEES = sorted(KNOWN_PAYEES)


def _rand_date(rng: random.Random, start: date, end: date) -> date:
    span = (end - start).days
    return start + timedelta(days=rng.randint(0, span))


def _make_record(
    txn_id: str,
    txn_date: date,
    amount: float,
    payee: str,
    category: str,
    status: str,
    *,
    channel: str,
    known_payee: bool,
    urgent: bool = False,
    reported_date: date | None = None,
    cyber_portal_reported: bool = False,
    description: str = "",
) -> dict[str, Any]:
    return {
        "id": txn_id,
        "date": txn_date.isoformat(),
        "amount": round(float(amount), 2),
        "payee": payee,
        "category": category,
        "status": status,
        "channel": channel,
        "known_payee": known_payee,
        "urgent": urgent,
        "reported_date": reported_date.isoformat() if reported_date else None,
        "cyber_portal_reported": cyber_portal_reported,
        "description": description,
    }


def _regime_for(txn_date: date, is_failed: bool = False) -> str:
    if is_failed:
        return "failed_txn"
    return "post_2027" if txn_date >= AMENDMENT_EFFECTIVE_DATE else "pre_2027"


def _doc_for(regime: str) -> str | None:
    if regime == "failed_txn":
        return "rbi_failed_txn_tat_2019.pdf"
    if regime == "pre_2027":
        return "rbi_conduct_directions_2025.pdf"
    if regime == "post_2027":
        return "rbi_liability_2026_amendment.pdf"
    return None


def _generate_half(
    rng: random.Random,
    start: date,
    end: date,
    target_count: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Generate one half (150 txns) with a balanced mix of scenarios."""
    items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    # Exact composition per 150-txn half:
    # - 10 duplicate pairs (20 txns)
    # - 15 failed-but-debited txns
    # - 20 scam / unauthorised txns
    # - 25 non-grocery normal txns
    # - 70 normal grocery txns
    # Total = 150

    # 1. Duplicate charges (10 pairs = 20 txns)
    for _ in range(10):
        d = _rand_date(rng, start, end - timedelta(days=5))
        payee = rng.choice(TRUSTED_GROCERY_PAYEES)
        amount = round(rng.uniform(180, 1450), 2)
        channel = rng.choice(["UPI", "CARD_CNP", "PPI_WALLET"])
        first_txn = _make_record(
            "",
            d,
            amount,
            payee,
            "groceries",
            "completed",
            channel=channel,
            known_payee=True,
            description="Grocery order payment",
        )
        dup_txn = _make_record(
            "",
            d,
            amount,
            payee,
            "groceries",
            "completed",
            channel=channel,
            known_payee=True,
            description="Grocery order payment (second debit on same day)",
        )
        items.append(
            (
                first_txn,
                {
                    "true_scenario": "duplicate_original",
                    "applicable_regime": "no_specific_rule_in_docs",
                    "applicable_doc": None,
                    "fault_party": "unknown_merchant_or_system",
                    "expected_summary": "Original of a duplicate charge pair. No specific duplicate-charge rule exists in the provided RBI PDFs.",
                },
            )
        )
        items.append(
            (
                dup_txn,
                {
                    "true_scenario": "duplicate_charge",
                    "applicable_regime": "no_specific_rule_in_docs",
                    "applicable_doc": None,
                    "fault_party": "unknown_merchant_or_system",
                    "expected_summary": "Duplicate debit for the same payee/amount/day. Agent must state no specific duplicate-charge rule was found in docs/.",
                },
            )
        )

    # 2. Failed-but-debited payments (15 txns)
    for idx in range(15):
        d = _rand_date(rng, start, end - timedelta(days=10))
        channel = CHANNELS[idx % len(CHANNELS)]
        if channel == "CARD_POS":
            channel = "CARD_CNP"
        category = "groceries" if idx % 3 != 0 else "utilities"
        payee = (
            rng.choice(TRUSTED_GROCERY_PAYEES)
            if category == "groceries"
            else rng.choice(NON_GROCERY_CATEGORIES["utilities"])
        )
        amount = round(rng.uniform(120, 1950), 2)
        reported = d + timedelta(days=rng.randint(1, 6))
        desc_map = {
            "UPI": "Account debited but beneficiary/merchant confirmation not received",
            "IMPS": "IMPS debit succeeded; beneficiary account not credited",
            "CARD_CNP": "Card debited online; merchant order confirmation timed out",
            "PPI_WALLET": "Wallet debited; confirmation not received at merchant",
        }
        txn = _make_record(
            "",
            d,
            amount,
            payee,
            category,
            "failed_debited",
            channel=channel,
            known_payee=(category == "groceries"),
            reported_date=reported,
            description=desc_map.get(channel, "Debited but transaction failed"),
        )
        items.append(
            (
                txn,
                {
                    "true_scenario": "failed_debited",
                    "applicable_regime": "failed_txn",
                    "applicable_doc": _doc_for("failed_txn"),
                    "fault_party": "payment_system",
                    "expected_summary": "Apply rbi_failed_txn_tat_2019.pdf TAT auto-reversal (T+1 or T+5 depending on channel/type) and Rs 100/day delay compensation.",
                },
            )
        )

    # 3. Scam / unauthorised cases (20 txns)
    scam_subtypes = [
        ("bank_negligence", "bank", 2, False),
        ("third_party_breach_early", "third_party", 2, True),
        ("third_party_breach_mid", "third_party", 5, False),
        ("third_party_breach_late", "third_party", 10, False),
        ("customer_negligence_small", "customer", 3, True),
        ("customer_negligence_late", "customer", 8, False),
        ("urgent_unknown_payee_scam", "customer", 1, True),
    ]
    for idx in range(20):
        subtype, fault, delay_days, portal = scam_subtypes[idx % len(scam_subtypes)]
        d = _rand_date(rng, start, end - timedelta(days=12))
        reported = d + timedelta(days=delay_days)
        is_urgent = subtype == "urgent_unknown_payee_scam"
        if subtype == "customer_negligence_small":
            amount = round(rng.uniform(800, 12000), 2)
        else:
            amount = round(rng.uniform(450, 32000), 2)
        payee = rng.choice(SCAM_PAYEES)
        channel = rng.choice(["UPI", "CARD_CNP", "IMPS"])
        category = "transfer" if idx % 2 == 0 else "electronics"
        desc_by_fault = {
            "bank": "Unauthorised debit flagged after bank alert failure/system issue",
            "third_party": "Unauthorised debit linked to third-party gateway/TPAP issue",
            "customer": (
                "Urgent transfer to unknown payee after phishing message"
                if is_urgent
                else "Fraudulent debit reported by customer after sharing OTP/link click"
            ),
        }
        txn = _make_record(
            "",
            d,
            amount,
            payee,
            category,
            "disputed",
            channel=channel,
            known_payee=False,
            urgent=is_urgent,
            reported_date=reported,
            cyber_portal_reported=portal,
            description=desc_by_fault[fault],
        )
        regime = _regime_for(d, is_failed=False)
        items.append(
            (
                txn,
                {
                    "true_scenario": f"scam_{subtype}",
                    "applicable_regime": regime,
                    "applicable_doc": _doc_for(regime),
                    "fault_party": fault,
                    "expected_summary": (
                        f"Fraud/unauthorised transaction dated {d.isoformat()} -> use {regime} rules "
                        f"({_doc_for(regime)})."
                    ),
                },
            )
        )

    # 4. Non-grocery normal purchases (25 txns)
    cats = list(NON_GROCERY_CATEGORIES.keys())
    for idx in range(25):
        d = _rand_date(rng, start, end)
        cat = cats[idx % len(cats)]
        payee = rng.choice(NON_GROCERY_CATEGORIES[cat])
        amount = round(rng.uniform(150, 4500), 2)
        status = "blocked" if idx % 5 == 0 else "completed"
        txn = _make_record(
            "",
            d,
            amount,
            payee,
            cat,
            status,
            channel=rng.choice(CHANNELS),
            known_payee=True,
            description=f"Regular {cat} purchase",
        )
        items.append(
            (
                txn,
                {
                    "true_scenario": "normal_non_grocery",
                    "applicable_regime": "not_a_dispute",
                    "applicable_doc": None,
                    "fault_party": "none",
                    "expected_summary": f"Legitimate non-grocery ({cat}) purchase; would be BLOCKed by Payment Guard if requested by shopping agent.",
                },
            )
        )

    # 5. Normal grocery purchases (remaining count = 70)
    boundary_amounts = [999.99, 1000.00, 1000.01, 1500.00, 2000.00]
    remaining = target_count - len(items)
    for idx in range(remaining):
        d = _rand_date(rng, start, end)
        payee = rng.choice(TRUSTED_GROCERY_PAYEES)
        if idx < len(boundary_amounts):
            amount = boundary_amounts[idx]
        else:
            amount = round(rng.uniform(75, 1950), 2)
        txn = _make_record(
            "",
            d,
            amount,
            payee,
            "groceries",
            "completed",
            channel=rng.choice(["UPI", "CARD_CNP", "PPI_WALLET"]),
            known_payee=True,
            description="Routine household grocery order",
        )
        items.append(
            (
                txn,
                {
                    "true_scenario": "normal_grocery",
                    "applicable_regime": "not_a_dispute",
                    "applicable_doc": None,
                    "fault_party": "none",
                    "expected_summary": "Normal grocery order; no dispute.",
                },
            )
        )

    assert len(items) == target_count, f"Expected {target_count}, got {len(items)}"
    return items


def generate_dataset(seed: int = 42) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Generate 300 sorted transactions and matching answer key dictionary."""
    rng = random.Random(seed)
    pre_items = _generate_half(
        rng,
        start=date(2026, 7, 1),
        end=date(2026, 12, 31),
        target_count=PRE_CUTOVER_COUNT,
    )
    post_items = _generate_half(
        rng,
        start=date(2027, 1, 1),
        end=date(2027, 6, 30),
        target_count=POST_CUTOVER_COUNT,
    )
    combined = pre_items + post_items
    combined.sort(key=lambda pair: (pair[0]["date"], pair[0]["payee"], pair[0]["amount"]))

    transactions: list[dict[str, Any]] = []
    answer_key: dict[str, dict[str, Any]] = {}
    dup_seen: dict[tuple[str, str, float], str] = {}

    for i, (txn, meta) in enumerate(combined, start=1):
        txn_id = f"TXN-{i:04d}"
        txn["id"] = txn_id
        transactions.append(txn)

        entry = dict(meta)
        entry["id"] = txn_id
        entry["date"] = txn["date"]
        if entry["true_scenario"] in {"duplicate_original", "duplicate_charge"}:
            sig = (txn["date"], txn["payee"], txn["amount"])
            if sig in dup_seen:
                entry["true_scenario"] = "duplicate_charge"
                entry["duplicate_of"] = dup_seen[sig]
            else:
                entry["true_scenario"] = "duplicate_original"
                entry["duplicate_of"] = None
                dup_seen[sig] = txn_id
        else:
            entry["duplicate_of"] = None
        answer_key[txn_id] = entry

    return transactions, answer_key


def save_dataset(
    seed: int = 42,
    transactions_path: Path = TRANSACTIONS_FILE,
    answer_key_path: Path = ANSWER_KEY_FILE,
    wallet_path: Path = WALLET_FILE,
    overwrite_wallet: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Generate and persist transactions, separate answer key, and fake wallet."""
    transactions_path.parent.mkdir(parents=True, exist_ok=True)
    answer_key_path.parent.mkdir(parents=True, exist_ok=True)
    wallet_path.parent.mkdir(parents=True, exist_ok=True)

    transactions, answer_key = generate_dataset(seed=seed)

    transactions_path.write_text(json.dumps(transactions, indent=2), encoding="utf-8")
    answer_key_path.write_text(json.dumps(answer_key, indent=2), encoding="utf-8")

    if overwrite_wallet or not wallet_path.exists():
        wallet_state = {
            "currency": "INR",
            "balance": INITIAL_WALLET_BALANCE_INR,
            "note": "Synthetic fake wallet balance for learning only.",
        }
        wallet_path.write_text(json.dumps(wallet_state, indent=2), encoding="utf-8")

    return transactions, answer_key


if __name__ == "__main__":
    txns, key = save_dataset(seed=42)
    pre = sum(1 for t in txns if t["date"] < AMENDMENT_EFFECTIVE_DATE.isoformat())
    post = len(txns) - pre
    print(f"Generated {len(txns)} synthetic transactions ({pre} pre-2027, {post} post-2027).")
    print(f"Transactions saved to: {TRANSACTIONS_FILE}")
    print(f"Answer key saved to:   {ANSWER_KEY_FILE}")
    print(f"Wallet initialized at: {WALLET_FILE} (Rs {INITIAL_WALLET_BALANCE_INR:,.2f})")
