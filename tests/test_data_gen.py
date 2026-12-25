"""Tests for synthetic dataset generation and answer-key isolation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.config import AMENDMENT_EFFECTIVE_DATE, PROJECT_ROOT
from src.data_gen import generate_dataset, save_dataset


def test_dataset_count_and_required_fields():
    txns, key = generate_dataset(seed=42)
    assert len(txns) == 300
    assert len(key) == 300

    required = {"id", "date", "amount", "payee", "category", "status"}
    forbidden_leak_fields = {
        "true_scenario",
        "applicable_regime",
        "applicable_doc",
        "fault_party",
        "duplicate_of",
    }
    ids = set()
    for t in txns:
        assert required.issubset(t.keys())
        assert forbidden_leak_fields.isdisjoint(t.keys())
        assert t["amount"] > 0
        ids.add(t["id"])
    assert len(ids) == 300


def test_dataset_dates_split_around_2027():
    txns, key = generate_dataset(seed=42)
    cutoff = AMENDMENT_EFFECTIVE_DATE.isoformat()
    pre = [t for t in txns if t["date"] < cutoff]
    post = [t for t in txns if t["date"] >= cutoff]
    assert len(pre) == 150
    assert len(post) == 150

    # Verify fraud scenarios route to correct doc by date
    for t in txns:
        entry = key[t["id"]]
        if entry["true_scenario"].startswith("scam_"):
            if t["date"] < cutoff:
                assert entry["applicable_regime"] == "pre_2027"
                assert entry["applicable_doc"] == "rbi_conduct_directions_2025.pdf"
            else:
                assert entry["applicable_regime"] == "post_2027"
                assert entry["applicable_doc"] == "rbi_liability_2026_amendment.pdf"


def test_dataset_contains_duplicates_failed_and_scams():
    txns, key = generate_dataset(seed=42)
    scenarios = Counter(v["true_scenario"] for v in key.values())

    assert scenarios["duplicate_charge"] == 20
    assert scenarios["duplicate_original"] == 20
    assert scenarios["failed_debited"] == 30
    scam_total = sum(v for k, v in scenarios.items() if k.startswith("scam_"))
    assert scam_total == 40

    # Every duplicate_charge must point to a real duplicate_original with matching fields
    by_id = {t["id"]: t for t in txns}
    for txn_id, entry in key.items():
        if entry["true_scenario"] == "duplicate_charge":
            orig_id = entry["duplicate_of"]
            assert orig_id in by_id
            assert by_id[txn_id]["date"] == by_id[orig_id]["date"]
            assert by_id[txn_id]["payee"] == by_id[orig_id]["payee"]
            assert by_id[txn_id]["amount"] == by_id[orig_id]["amount"]


def test_save_dataset_writes_separate_files(tmp_path: Path):
    txns_path = tmp_path / "data" / "transactions.json"
    key_path = tmp_path / "eval" / "answer_key.json"
    wallet_path = tmp_path / "data" / "wallet.json"

    save_dataset(
        seed=42,
        transactions_path=txns_path,
        answer_key_path=key_path,
        wallet_path=wallet_path,
    )

    assert txns_path.exists()
    assert key_path.exists()
    assert wallet_path.exists()
    assert txns_path.parent != key_path.parent
    wallet = json.loads(wallet_path.read_text(encoding="utf-8"))
    assert wallet["balance"] == 15000.0


def test_agents_and_mcp_never_reference_answer_key():
    """Guardrail check: no agent or MCP code should read eval/answer_key.json."""
    targets = [
        PROJECT_ROOT / "src" / "mcp_server.py",
        PROJECT_ROOT / "src" / "store.py",
        PROJECT_ROOT / "src" / "agents" / "shopping_agent.py",
        PROJECT_ROOT / "src" / "agents" / "dispute_agent.py",
    ]
    for path in targets:
        if path.exists():
            text = path.read_text(encoding="utf-8")
            assert "answer_key" not in text.lower(), f"{path} must not reference answer_key!"
            assert "ANSWER_KEY_FILE" not in text, f"{path} must not import ANSWER_KEY_FILE!"
