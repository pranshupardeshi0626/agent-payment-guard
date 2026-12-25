"""Tests for the thin FastAPI backend wrapping existing modules."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_dashboard_endpoint_returns_expected_fields():
    res = client.get("/api/dashboard", params={"as_of_date": "2027-07-15"})
    assert res.status_code == 200
    data = res.json()
    for key in (
        "wallet_balance",
        "rolling_7d_spend",
        "weekly_limit",
        "blocked_payments",
        "open_disputes",
        "recent_transactions",
    ):
        assert key in data
    assert data["weekly_limit"] == 5000.0
    assert len(data["recent_transactions"]) == 10


def test_transactions_search_and_filter():
    res = client.get("/api/transactions", params={"status": "failed_debited", "search": "TXN-0013"})
    assert res.status_code == 200
    rows = res.json()
    assert len(rows) == 1
    assert rows[0]["id"] == "TXN-0013"


def test_rules_endpoint():
    res = client.get("/api/rules")
    assert res.status_code == 200
    data = res.json()
    assert len(data["rules"]) == 6
    assert len(data["source_documents"]) == 3
    assert "trusted_payees" in data


def test_audit_log_and_csv_export():
    res = client.get("/api/audit-log")
    assert res.status_code == 200
    assert isinstance(res.json(), list)

    csv_res = client.get("/api/audit-log/export")
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]
    assert "decision_id" in csv_res.text


def test_file_dispute_without_approval_is_refused():
    res = client.post(
        "/api/disputes/file",
        json={
            "transaction_id": "TXN-0013",
            "issue_summary": "Test",
            "draft_text": "Draft",
            "citations": [],
            "user_approved": False,
        },
    )
    assert res.status_code == 200
    assert res.json()["status"] == "DISCARDED"
    assert res.json()["complaint_id"] is None
