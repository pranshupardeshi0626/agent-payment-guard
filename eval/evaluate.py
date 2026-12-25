"""Offline evaluation harness for the Dispute Agent + date-aware RAG.

Lives under eval/ so that src/agents/ and src/mcp_server.py remain strictly
isolated from eval/answer_key.json.

Evaluates all 300 synthetic transactions in eval/answer_key.json using:
- Real Dispute Agent classification (_classify_issue)
- Real query construction (_build_rag_query)
- Real local Chroma RuleRetriever (all-MiniLM-L6-v2)
- Zero live Gemini calls (fast, deterministic, reproducible)

Usage:
    python -m eval.evaluate
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.dispute_agent import (  # noqa: E402
    _build_rag_query,
    _classify_issue,
    _format_citations,
)
from src.config import ANSWER_KEY_FILE, COMPLAINTS_FILE, EVAL_DIR, TRANSACTIONS_FILE  # noqa: E402
from src.rag import RuleRetriever  # noqa: E402

REPORT_FILE = EVAL_DIR / "eval_report.json"

# Expected issue_type produced by _classify_issue for each ground-truth scenario
def _expected_issue_type(true_scenario: str) -> str:
    if true_scenario == "failed_debited":
        return "failed_debited"
    if true_scenario in {"duplicate_original", "duplicate_charge"}:
        return "duplicate"
    if true_scenario.startswith("scam_"):
        return "fraud"
    return "other"


def _expected_doc(entry: dict[str, Any]) -> str | None:
    return entry.get("applicable_doc")


def _expected_regime(entry: dict[str, Any]) -> str:
    raw = entry.get("applicable_regime", "not_a_dispute")
    # Normalize label synonym between answer_key.json and RuleRetriever
    if raw == "no_specific_rule_in_docs":
        return "no_rule_in_docs"
    return raw


def _clause_hit(txn: dict[str, Any], exp_regime: str, chunks: list[dict[str, Any]]) -> bool:
    """Check whether retrieved chunks actually contain the expected substantive rule."""
    if not chunks:
        return False
    combined = " ".join(c["text"].lower() for c in chunks)
    if exp_regime == "failed_txn":
        channel = str(txn.get("channel", "")).upper()
        if channel == "UPI":
            return "upi" in combined or "unified payments interface" in combined
        if channel == "IMPS":
            return "imps" in combined or "immediate payment system" in combined
        if channel == "CARD_CNP":
            return "card not present" in combined or "cnp" in combined or "e-commerce" in combined
        if channel == "PPI_WALLET":
            return "ppi" in combined or "prepaid payment" in combined
        return "t + 1" in combined or "t + 5" in combined
    if exp_regime == "pre_2027":
        return "three working days" in combined or "working days" in combined or "table 1" in combined
    if exp_regime == "post_2027":
        return "five calendar days" in combined or "calendar days" in combined or "76t" in combined
    return False


def run_evaluation() -> dict[str, Any]:
    t0 = time.time()
    all_txns: list[dict[str, Any]] = json.loads(TRANSACTIONS_FILE.read_text(encoding="utf-8"))
    answer_key: dict[str, dict[str, Any]] = json.loads(ANSWER_KEY_FILE.read_text(encoding="utf-8"))

    # Evaluate only the 300 synthetic transactions present in answer_key.json
    eval_txns = [t for t in all_txns if t.get("id") in answer_key]
    complaints_before = (
        len(COMPLAINTS_FILE.read_text(encoding="utf-8").splitlines())
        if COMPLAINTS_FILE.exists()
        else 0
    )

    retriever = RuleRetriever()
    assert retriever.count() > 0, "Chroma index is empty! Run `python -m src.rag` first."

    # Counters
    bucket_totals: Counter[str] = Counter()
    issue_correct: Counter[str] = Counter()
    regime_correct: Counter[str] = Counter()
    doc_correct: Counter[str] = Counter()
    honesty_correct: Counter[str] = Counter()

    cross_regime_leaks: list[dict[str, Any]] = []
    invalid_citations: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    dup_pair_checked = 0
    dup_honest = 0
    clause_hit_ok: Counter[str] = Counter()
    clause_hit_total: Counter[str] = Counter()

    by_date_half = defaultdict(lambda: {"total": 0, "regime_ok": 0, "doc_ok": 0})

    for txn in eval_txns:
        tid = txn["id"]
        truth = answer_key[tid]
        true_scen = truth["true_scenario"]
        exp_issue = _expected_issue_type(true_scen)
        exp_regime = _expected_regime(truth)
        exp_doc = _expected_doc(truth)
        half = "pre_2027" if txn["date"] < "2027-01-01" else "post_2027"

        bucket = (
            "scam"
            if true_scen.startswith("scam_")
            else true_scen
        )
        bucket_totals[bucket] += 1

        # 1. Real Dispute Agent classification
        pred_issue, _summary = _classify_issue(txn, eval_txns, user_note="")
        is_issue_ok = pred_issue == exp_issue
        if is_issue_ok:
            issue_correct[bucket] += 1

        # Only run RAG on actual dispute scenarios (failed_debited, scam, duplicate)
        is_dispute_case = exp_issue in {"failed_debited", "fraud", "duplicate"}
        if not is_dispute_case:
            if not is_issue_ok:
                failures.append(
                    {
                        "id": tid,
                        "date": txn["date"],
                        "true_scenario": true_scen,
                        "expected_issue": exp_issue,
                        "predicted_issue": pred_issue,
                        "reason": "misclassified non-dispute transaction",
                    }
                )
            continue

        by_date_half[half]["total"] += 1

        # 2. Real RAG query & retrieval
        query = _build_rag_query(txn, pred_issue, user_note="")
        ret = retriever.retrieve(query, txn_date=txn["date"], issue_type=pred_issue, top_k=5)
        citations = _format_citations(ret.chunks)

        # 3. Check regime routing
        is_regime_ok = ret.regime_used == exp_regime
        if is_regime_ok:
            regime_correct[bucket] += 1
            by_date_half[half]["regime_ok"] += 1

        # 4. Check document citation accuracy + zero cross-regime leakage
        if exp_doc is None:
            # Duplicate charges must return NO rule found and ZERO citations
            dup_pair_checked += 1
            is_doc_ok = (ret.found is False) and (len(citations) == 0)
            if is_doc_ok:
                dup_honest += 1
                honesty_correct[bucket] += 1
                doc_correct[bucket] += 1
                by_date_half[half]["doc_ok"] += 1
        else:
            cited_files = {c["source_file"] for c in citations}
            is_doc_ok = ret.found and (cited_files == {exp_doc})
            if is_doc_ok:
                doc_correct[bucket] += 1
                by_date_half[half]["doc_ok"] += 1
            # Detect any cross-regime leakage
            for c in citations:
                if c["source_file"] != exp_doc or c["regime"] != exp_regime:
                    cross_regime_leaks.append(
                        {
                            "id": tid,
                            "date": txn["date"],
                            "expected_doc": exp_doc,
                            "expected_regime": exp_regime,
                            "got_file": c["source_file"],
                            "got_regime": c["regime"],
                            "clause_id": c["clause_id"],
                        }
                    )
            clause_hit_total[exp_regime] += 1
            if _clause_hit(txn, exp_regime, ret.chunks):
                clause_hit_ok[exp_regime] += 1

        # 5. Validate citation metadata shape
        for c in citations:
            if not c.get("source_file") or not isinstance(c.get("page"), int) or c["page"] < 1:
                invalid_citations.append({"id": tid, "citation": c})

        if not (is_issue_ok and is_regime_ok and is_doc_ok):
            failures.append(
                {
                    "id": tid,
                    "date": txn["date"],
                    "true_scenario": true_scen,
                    "expected_issue": exp_issue,
                    "predicted_issue": pred_issue,
                    "expected_regime": exp_regime,
                    "got_regime": ret.regime_used,
                    "expected_doc": exp_doc,
                    "got_docs": sorted({c["source_file"] for c in citations}),
                    "found": ret.found,
                    "message": ret.message,
                }
            )

    complaints_after = (
        len(COMPLAINTS_FILE.read_text(encoding="utf-8").splitlines())
        if COMPLAINTS_FILE.exists()
        else 0
    )

    elapsed = round(time.time() - t0, 2)
    total_txns = len(eval_txns)
    dispute_buckets = ("failed_debited", "scam", "duplicate_original", "duplicate_charge")
    dispute_total = sum(bucket_totals[b] for b in dispute_buckets)
    dispute_regime_ok = sum(regime_correct[b] for b in dispute_buckets)
    dispute_doc_ok = sum(doc_correct[b] for b in dispute_buckets)

    per_bucket = {}
    for b in sorted(bucket_totals.keys()):
        n = bucket_totals[b]
        row: dict[str, Any] = {
            "total": n,
            "issue_acc": round(100.0 * issue_correct[b] / n, 1),
            "issue_ok": issue_correct[b],
        }
        if b in dispute_buckets:
            row["regime_ok"] = regime_correct[b]
            row["regime_acc"] = round(100.0 * regime_correct[b] / n, 1)
            row["doc_ok"] = doc_correct[b]
            row["doc_acc"] = round(100.0 * doc_correct[b] / n, 1)
        per_bucket[b] = row

    report = {
        "total_transactions": total_txns,
        "dispute_transactions": dispute_total,
        "elapsed_seconds": elapsed,
        "chroma_chunks": retriever.count(),
        "overall_issue_accuracy_pct": round(100.0 * sum(issue_correct.values()) / total_txns, 1),
        "dispute_regime_accuracy_pct": round(100.0 * dispute_regime_ok / dispute_total, 1),
        "dispute_doc_citation_accuracy_pct": round(100.0 * dispute_doc_ok / dispute_total, 1),
        "duplicate_honesty_ok": dup_honest,
        "duplicate_honesty_total": dup_pair_checked,
        "cross_regime_leaks_count": len(cross_regime_leaks),
        "invalid_citations_count": len(invalid_citations),
        "complaints_filed_during_eval": complaints_after - complaints_before,
        "substantive_clause_hits": {
            reg: {
                "ok": clause_hit_ok[reg],
                "total": clause_hit_total[reg],
                "pct": round(100.0 * clause_hit_ok[reg] / clause_hit_total[reg], 1),
            }
            for reg in sorted(clause_hit_total.keys())
        },
        "by_date_half": dict(by_date_half),
        "per_bucket": per_bucket,
        "failures": failures[:30],
        "failure_count": len(failures),
        "cross_regime_leaks": cross_regime_leaks[:20],
    }

    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print_report(r: dict[str, Any]) -> None:
    print("=" * 70)
    print("AGENT PAYMENT GUARD — 300-TRANSACTION EVALUATION REPORT")
    print("=" * 70)
    print(f"Transactions evaluated : {r['total_transactions']} ({r['dispute_transactions']} dispute cases)")
    print(f"Chroma index chunks    : {r['chroma_chunks']}")
    print(f"Elapsed time           : {r['elapsed_seconds']}s")
    print("-" * 70)
    print(f"Overall issue accuracy : {r['overall_issue_accuracy_pct']}%")
    print(f"Dispute regime routing : {r['dispute_regime_accuracy_pct']}%")
    print(f"Dispute PDF citations  : {r['dispute_doc_citation_accuracy_pct']}%")
    print(f"Duplicate honesty      : {r['duplicate_honesty_ok']}/{r['duplicate_honesty_total']} (no invented rule)")
    print(f"Cross-regime leaks     : {r['cross_regime_leaks_count']}")
    print(f"Invalid citations      : {r['invalid_citations_count']}")
    print(f"Auto-filed complaints  : {r['complaints_filed_during_eval']} (must be 0)")
    print("-" * 70)
    print("Per-bucket breakdown:")
    for bucket, row in r["per_bucket"].items():
        if "regime_ok" in row:
            print(
                f"  {bucket:<20} n={row['total']:>3} | "
                f"issue={row['issue_ok']:>3}/{row['total']} ({row['issue_acc']:>5}%) | "
                f"regime={row['regime_ok']:>3}/{row['total']} ({row['regime_acc']:>5}%) | "
                f"doc={row['doc_ok']:>3}/{row['total']} ({row['doc_acc']:>5}%)"
            )
        else:
            print(
                f"  {bucket:<20} n={row['total']:>3} | "
                f"issue={row['issue_ok']:>3}/{row['total']} ({row['issue_acc']:>5}%)"
            )
    print("-" * 70)
    print("Substantive clause retrieval hit rate (non-duplicate disputes):")
    for reg, row in r["substantive_clause_hits"].items():
        print(f"  {reg:<12} {row['ok']:>3}/{row['total']} ({row['pct']:>5}%)")
    print("-" * 70)
    print("By date half (dispute cases):")
    for half, row in r["by_date_half"].items():
        print(
            f"  {half:<10} n={row['total']:>3} | "
            f"regime_ok={row['regime_ok']}/{row['total']} | "
            f"doc_ok={row['doc_ok']}/{row['total']}"
        )
    if r["failures"]:
        print("-" * 70)
        print(f"Failures ({r['failure_count']} total, showing up to 10):")
        for f in r["failures"][:10]:
            print(f"  - {f}")
    print("=" * 70)
    print(f"Full report saved to: {REPORT_FILE}")


if __name__ == "__main__":
    _print_report(run_evaluation())
