"""Tests for clause-level chunking, metadata, date routing, and honesty checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.rag import (
    RuleRetriever,
    build_index,
    chunk_amendment_2026_pdf,
    chunk_conduct_2025_pdf,
    chunk_failed_txn_pdf,
)


def test_conduct_2025_chunk_scope_and_completeness():
    chunks = chunk_conduct_2025_pdf()
    assert len(chunks) > 20

    pages = {c.page for c in chunks}
    # ONLY Ch. I definitions (3-8) and Ch. IV Sec. C & D (26-32)
    assert pages.issubset({3, 4, 5, 6, 7, 8, 26, 27, 28, 29, 30, 31, 32})
    assert 3 in pages and 8 in pages and 26 in pages and 32 in pages

    all_text = "\n".join(c.text for c in chunks)
    # Footnotes & Tables included
    assert "Table 1" in all_text
    assert "Table 2" in all_text
    assert "Digital Payment Transaction" in all_text
    assert "11 Substituted" in all_text or "11\n" in all_text or "footnote" in all_text.lower() or "Governance) Amendment Directions, 2026" in all_text
    # Section E (para 77+) excluded!
    assert "E. Levy of Service Charges" not in all_text
    assert "service charges for various types of services" not in all_text.lower()
    # Pre-2027 rules ONLY (no 2027 Section DA / 5 calendar days)
    assert "three working days" in all_text.lower()
    assert "76T" not in all_text
    assert "five calendar days" not in all_text.lower()


def test_failed_txn_and_amendment_full_page_coverage():
    failed_chunks = chunk_failed_txn_pdf()
    failed_pages = {c.page for c in failed_chunks}
    assert {1, 2, 3, 4}.issubset(failed_pages)
    failed_text = "\n".join(c.text for c in failed_chunks)
    assert "T + 1" in failed_text
    assert "T + 5" in failed_text
    assert "100" in failed_text

    amend_chunks = chunk_amendment_2026_pdf()
    amend_pages = {c.page for c in amend_chunks}
    assert amend_pages == set(range(1, 15))
    amend_text = "\n".join(c.text for c in amend_chunks)
    assert "five calendar days" in amend_text.lower()
    assert "85 per cent" in amend_text.lower()
    assert "1930" in amend_text
    assert all(c.effective_date == "2027-01-01" for c in amend_chunks)


def test_all_chunks_have_required_metadata():
    required_keys = {
        "source_file",
        "page",
        "issue_date",
        "effective_date",
        "clause_id",
        "section",
        "regime",
    }
    for c in chunk_failed_txn_pdf() + chunk_conduct_2025_pdf() + chunk_amendment_2026_pdf():
        meta = c.metadata()
        assert required_keys.issubset(meta.keys())
        assert isinstance(meta["page"], int) and meta["page"] >= 1
        assert meta["source_file"].endswith(".pdf")


@pytest.fixture(scope="module")
def indexed_retriever(tmp_path_factory):
    chroma_dir = tmp_path_factory.mktemp("chroma_test")
    summary = build_index(chroma_dir=chroma_dir, collection_name="test_rbi_rules", rebuild=True)
    assert summary["total_chunks"] > 50
    return RuleRetriever(chroma_dir=chroma_dir, collection_name="test_rbi_rules")


def test_date_routing_pre_2027_vs_post_2027(indexed_retriever: RuleRetriever):
    # Dec 31, 2026 -> pre_2027 ONLY
    res_pre = indexed_retriever.retrieve(
        "unauthorised transaction reported within three working days zero liability",
        txn_date="2026-12-31",
        issue_type="fraud",
    )
    assert res_pre.found is True
    assert res_pre.regime_used == "pre_2027"
    assert res_pre.applicable_doc == "rbi_conduct_directions_2025.pdf"
    assert all(c["source_file"] == "rbi_conduct_directions_2025.pdf" for c in res_pre.chunks)
    assert any("three working days" in c["text"].lower() for c in res_pre.chunks)

    # Jan 1, 2027 -> post_2027 ONLY
    res_post = indexed_retriever.retrieve(
        "fraudulent transaction reported within five calendar days compensation 85 percent",
        txn_date="2027-01-01",
        issue_type="fraud",
    )
    assert res_post.found is True
    assert res_post.regime_used == "post_2027"
    assert res_post.applicable_doc == "rbi_liability_2026_amendment.pdf"
    assert all(c["source_file"] == "rbi_liability_2026_amendment.pdf" for c in res_post.chunks)


def test_failed_txn_routes_to_2019_tat_pdf(indexed_retriever: RuleRetriever):
    res = indexed_retriever.retrieve(
        "UPI account debited but merchant confirmation not received auto reversal penalty",
        txn_date="2027-02-15",
        issue_type="failed_debited",
    )
    assert res.found is True
    assert res.applicable_doc == "rbi_failed_txn_tat_2019.pdf"
    assert any(c["page"] == 3 for c in res.chunks)
    assert any("UPI" in c["text"] or "Unified Payments Interface" in c["text"] for c in res.chunks)


def test_duplicate_charges_reports_not_found(indexed_retriever: RuleRetriever):
    res = indexed_retriever.retrieve(
        "I was charged twice duplicate debit on the same grocery order",
        txn_date="2026-11-10",
        issue_type="duplicate",
    )
    assert res.found is False
    assert res.chunks == []
    assert "no specific rule" in res.message.lower()


def test_irrelevant_query_reports_not_found(indexed_retriever: RuleRetriever):
    res = indexed_retriever.retrieve(
        "quantum entanglement baking recipe for chocolate souffle on mars",
        txn_date="2026-11-10",
        issue_type="fraud",
    )
    assert res.found is False
    assert res.chunks == []
