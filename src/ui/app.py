"""Streamlit UI for Agent Payment Guard.

All business logic (guard, agents, MCP tools, RAG) runs inside the FastAPI
backend at http://127.0.0.1:8000. This file only displays data and sends user
actions to FastAPI. All custom CSS lives in src/ui/styles.css.
"""

from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

# Allow importing src.ui.formatters when launched with `streamlit run src/ui/app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui.formatters import escape_text, format_inr, status_badge_html  # noqa: E402

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
STYLES_PATH = Path(__file__).resolve().parent / "styles.css"


# ---------------------------------------------------------------------------
# Small helpers to load CSS and talk to FastAPI
# ---------------------------------------------------------------------------

def load_styles() -> None:
    """Read styles.css and inject it into the Streamlit page."""
    css = STYLES_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def api_get(
    path: str,
    params: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> tuple[Any, str | None]:
    """Send a GET request to FastAPI and return (json_data, error_message)."""
    try:
        resp = httpx.get(f"{API_BASE_URL}{path}", params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except httpx.ConnectError:
        return None, (
            f"Cannot reach the FastAPI backend at {API_BASE_URL}. "
            "Start both services with: python run.py (or docker compose up --build)."
        )
    except httpx.HTTPStatusError as exc:
        return None, f"Backend error ({exc.response.status_code}). Please try again."
    except Exception:
        return None, "Could not load data from the backend. Please try again."


def api_post(
    path: str,
    payload: dict[str, Any],
    timeout: float = 90.0,
) -> tuple[Any, str | None]:
    """Send a POST request to FastAPI and return (json_data, error_message)."""
    try:
        resp = httpx.post(f"{API_BASE_URL}{path}", json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except httpx.ConnectError:
        return None, (
            f"Cannot reach the FastAPI backend at {API_BASE_URL}. "
            "Start both services with: python run.py (or docker compose up --build)."
        )
    except httpx.TimeoutException:
        return None, "The request took too long and timed out. Please try again."
    except httpx.HTTPStatusError as exc:
        detail = ""
        try:
            detail = exc.response.json().get("detail", "")
        except Exception:
            detail = ""
        return None, detail or f"Backend error ({exc.response.status_code})."
    except Exception:
        return None, "Could not complete this request. Please try again."


def api_get_bytes(path: str) -> tuple[bytes | None, str | None]:
    """Fetch binary/CSV file content from FastAPI for download buttons."""
    try:
        resp = httpx.get(f"{API_BASE_URL}{path}", timeout=20.0)
        resp.raise_for_status()
        return resp.content, None
    except Exception:
        return None, "Could not download the CSV file right now."


def page_header(title: str, subtitle: str, chip: str | None = None) -> None:
    """Render a consistent page header at the top of each view."""
    chip_html = f'<div class="date-chip">{escape_text(chip)}</div>' if chip else ""
    html = (
        '<div class="page-header">'
        f'<div><h1 class="page-title">{escape_text(title)}</h1>'
        f'<p class="page-subtitle">{escape_text(subtitle)}</p></div>'
        f'{chip_html}'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def init_session() -> None:
    """Set up default session state values once."""
    st.session_state.setdefault("active_page", "Dashboard")
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("pending_ask", None)
    st.session_state.setdefault("dispute_result", None)
    st.session_state.setdefault("dispute_confirm_open", False)
    st.session_state.setdefault("dispute_notice", None)
    st.session_state.setdefault("last_selected_txn_id", None)


# ---------------------------------------------------------------------------
# Sidebar navigation (clean, no developer notes or API key message)
# ---------------------------------------------------------------------------

def render_sidebar() -> tuple[str, str]:
    nav_items = ["Dashboard", "Chat", "Disputes", "Audit Log", "Spending Rules"]

    with st.sidebar:
        brand_html = (
            '<div class="brand-row">'
            '<div class="brand-icon"><span class="brand-monogram">PG</span></div>'
            '<div><div class="sidebar-brand">Agent Payment Guard</div>'
            '<div class="sidebar-brand-sub">Payment Controls</div></div>'
            '</div>'
            '<div class="demo-pill"><span class="demo-dot"></span>Demo: fake money</div>'
        )
        st.markdown(brand_html, unsafe_allow_html=True)

        st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)
        for item in nav_items:
            is_active = st.session_state["active_page"] == item
            if st.button(
                item,
                key=f"nav_{item}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["active_page"] = item
                st.rerun()

        st.markdown('<hr class="sidebar-divider" />', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-section-label">Simulated date</div>', unsafe_allow_html=True)
        sim_date = st.date_input(
            "Date for 7-day spend",
            value=date.today(),
            label_visibility="collapsed",
        )

    return st.session_state["active_page"], sim_date.isoformat()


# ---------------------------------------------------------------------------
# Page 1: Dashboard
# ---------------------------------------------------------------------------

def render_dashboard(sim_date: str) -> None:
    page_header(
        "Dashboard",
        "Overview of wallet balance, spending limits, blocked attempts, and open disputes.",
        chip=f"As of {sim_date}",
    )

    with st.spinner("Loading dashboard..."):
        data, error = api_get("/api/dashboard", params={"as_of_date": sim_date})

    if error or not isinstance(data, dict):
        st.error(error or "Dashboard data is unavailable.")
        return

    balance = float(data["wallet_balance"])
    spend_7d = float(data["rolling_7d_spend"])
    weekly_limit = float(data["weekly_limit"])
    blocked_count = int(data["blocked_payments"])
    blocked_samples = int(data.get("blocked_sample_transactions", 0))
    open_disputes = int(data["open_disputes"])
    filed_count = int(data.get("filed_complaints", 0))

    pct = (spend_7d / weekly_limit * 100.0) if weekly_limit > 0 else 0.0
    bar_width = min(max(pct, 0.0), 100.0)

    if spend_7d > weekly_limit:
        bar_class = "progress-fill-red"
        spend_accent = "accent-red"
        spend_foot = f'<span class="kpi-foot-warn">Over limit by {format_inr(spend_7d - weekly_limit)}</span>'
    elif pct >= 80.0:
        bar_class = "progress-fill-amber"
        spend_accent = "accent-amber"
        spend_foot = f'<span class="kpi-foot-amber">{format_inr(weekly_limit - spend_7d)} remaining</span>'
    else:
        bar_class = "progress-fill-blue"
        spend_accent = "accent-blue"
        spend_foot = f'<span class="kpi-foot-ok">{format_inr(weekly_limit - spend_7d)} remaining</span>'

    kpi_html = (
        '<div class="kpi-grid">'
        '<div class="kpi-card"><div class="kpi-accent-bar accent-blue"></div>'
        '<div><div class="kpi-top-row"><span class="kpi-label">Wallet Balance</span>'
        '<span class="kpi-tag tag-blue">INR</span></div>'
        f'<div class="kpi-value">{format_inr(balance)}</div></div>'
        '<div class="kpi-foot">Available fake funds</div>'
        '</div>'
        f'<div class="kpi-card"><div class="kpi-accent-bar {spend_accent}"></div>'
        '<div><div class="kpi-top-row"><span class="kpi-label">7-Day Spend</span>'
        f'<span class="kpi-tag tag-{spend_accent.split("-")[1]}">{pct:.0f}%</span></div>'
        f'<div class="kpi-value">{format_inr(spend_7d)}</div>'
        f'<div class="progress-track"><div class="progress-fill {bar_class}" style="width: {bar_width:.1f}%;"></div></div></div>'
        f'<div class="kpi-foot">Limit: {format_inr(weekly_limit)} &middot; {spend_foot}</div>'
        '</div>'
        '<div class="kpi-card"><div class="kpi-accent-bar accent-red"></div>'
        '<div><div class="kpi-top-row"><span class="kpi-label">Blocked Payments</span>'
        '<span class="kpi-tag tag-red">Guard</span></div>'
        f'<div class="kpi-value">{blocked_count:,}</div></div>'
        f'<div class="kpi-foot">Live guard blocks ({blocked_samples:,} seeded in sample data)</div>'
        '</div>'
        '<div class="kpi-card"><div class="kpi-accent-bar accent-amber"></div>'
        '<div><div class="kpi-top-row"><span class="kpi-label">Open Disputes</span>'
        '<span class="kpi-tag tag-amber">Queue</span></div>'
        f'<div class="kpi-value">{open_disputes:,}</div></div>'
        f'<div class="kpi-foot">{filed_count:,} complaint(s) filed so far</div>'
        '</div>'
        '</div>'
    )
    st.markdown(kpi_html, unsafe_allow_html=True)

    # Insights row: 7-day daily spend chart + transaction status breakdown
    all_txns, _t_err = api_get("/api/transactions", params={"limit": 500})
    all_txns = all_txns or []
    if all_txns:
        end_d = date.fromisoformat(sim_date[:10])
        days = [end_d - timedelta(days=offset) for offset in range(6, -1, -1)]
        daily_totals = {d.isoformat(): 0.0 for d in days}
        counting_statuses = {"completed", "pending", "failed_debited", "disputed"}
        status_counts = {"completed": 0, "failed_debited": 0, "disputed": 0, "blocked": 0}

        for t in all_txns:
            st_key = str(t.get("status", "")).lower()
            if st_key in status_counts:
                status_counts[st_key] += 1
            d_str = str(t.get("date", ""))[:10]
            if d_str in daily_totals and st_key in counting_statuses:
                daily_totals[d_str] += float(t.get("amount", 0))

        max_day = max(daily_totals.values(), default=0.0) or 1.0
        bars_html = ""
        for d in days:
            val = daily_totals[d.isoformat()]
            height_pct = max(int(round((val / max_day) * 100)), 4) if val > 0 else 0
            fill_cls = "mini-bar-fill mini-bar-fill-high" if val > 2000 else "mini-bar-fill"
            short_val = f"₹{val/1000:.1f}k" if val >= 1000 else (f"₹{val:.0f}" if val > 0 else "-")
            bars_html += (
                '<div class="mini-bar-col">'
                f'<div class="mini-bar-val">{escape_text(short_val)}</div>'
                f'<div class="mini-bar-track"><div class="{fill_cls}" style="height: {height_pct}%;"></div></div>'
                f'<div class="mini-bar-day">{escape_text(d.strftime("%d %b"))}</div>'
                '</div>'
            )

        total_sc = sum(status_counts.values()) or 1
        seg_html = (
            f'<div class="seg-green" style="width: {status_counts["completed"]/total_sc*100:.2f}%;"></div>'
            f'<div class="seg-amber" style="width: {status_counts["disputed"]/total_sc*100:.2f}%;"></div>'
            f'<div class="seg-red" style="width: {status_counts["failed_debited"]/total_sc*100:.2f}%;"></div>'
            f'<div class="seg-slate" style="width: {status_counts["blocked"]/total_sc*100:.2f}%;"></div>'
        )
        legend_html = (
            '<div class="legend-grid">'
            '<div class="legend-item"><span class="legend-left">'
            '<span class="legend-swatch" style="background:#22C55E;"></span>Completed</span>'
            f'<span class="legend-count">{status_counts["completed"]}</span></div>'
            '<div class="legend-item"><span class="legend-left">'
            '<span class="legend-swatch" style="background:#F59E0B;"></span>Disputed</span>'
            f'<span class="legend-count">{status_counts["disputed"]}</span></div>'
            '<div class="legend-item"><span class="legend-left">'
            '<span class="legend-swatch" style="background:#EF4444;"></span>Failed (debited)</span>'
            f'<span class="legend-count">{status_counts["failed_debited"]}</span></div>'
            '<div class="legend-item"><span class="legend-left">'
            '<span class="legend-swatch" style="background:#64748B;"></span>Blocked</span>'
            f'<span class="legend-count">{status_counts["blocked"]}</span></div>'
            '</div>'
        )

        insights_html = (
            '<div class="insights-grid">'
            '<div class="ui-card" style="margin-bottom:0;">'
            '<div class="card-header"><h2 class="card-title">7-Day Daily Spend</h2>'
            f'<span class="card-meta">Window ending {escape_text(sim_date)}</span></div>'
            f'<div class="mini-bars">{bars_html}</div>'
            '</div>'
            '<div class="ui-card" style="margin-bottom:0;">'
            '<div class="card-header"><h2 class="card-title">Transaction Status Mix</h2>'
            f'<span class="card-meta">{sum(status_counts.values())} records</span></div>'
            f'<div class="seg-bar">{seg_html}</div>'
            f'{legend_html}'
            '</div>'
            '</div>'
        )
        st.markdown(insights_html, unsafe_allow_html=True)

    recent = data.get("recent_transactions", [])
    if not recent:
        st.markdown(
            '<div class="ui-card"><div class="card-header">'
            '<h2 class="card-title">Recent Transactions</h2></div>'
            '<div class="empty-box">No transactions found yet.</div></div>',
            unsafe_allow_html=True,
        )
        return

    rows_html = "".join(
        '<tr>'
        f'<td class="mono-id">{escape_text(txn.get("id"))}</td>'
        f'<td class="nowrap-cell muted-cell">{escape_text(txn.get("date"))}</td>'
        f'<td>{escape_text(txn.get("payee"))}</td>'
        f'<td class="muted-cell">{escape_text(str(txn.get("category", "")).capitalize())}</td>'
        f'<td class="muted-cell nowrap-cell">{escape_text(txn.get("channel", "-"))}</td>'
        f'<td class="num-col">{format_inr(txn.get("amount", 0))}</td>'
        f'<td>{status_badge_html(txn.get("status"))}</td>'
        '</tr>'
        for txn in recent
    )
    total_txns = int(data.get("total_transactions", len(recent)))
    table_html = (
        '<div class="ui-card">'
        '<div class="card-header">'
        '<h2 class="card-title">Recent Transactions</h2>'
        f'<span class="card-meta">Showing latest {len(recent)} of {total_txns:,}</span>'
        '</div>'
        '<div class="table-wrap"><table class="data-table">'
        '<thead><tr><th>ID</th><th>Date</th><th>Payee</th><th>Category</th>'
        '<th>Channel</th><th class="num-col">Amount</th><th>Status</th></tr></thead>'
        f'<tbody>{rows_html}</tbody></table></div></div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 2: Chat (example requests, decision cards, Approve / Reject)
# ---------------------------------------------------------------------------

def _decision_border_class(status: str) -> str:
    s = status.upper()
    if s in {"PAID", "APPROVE", "APPROVED", "USER_APPROVED_PAID"}:
        return "decision-card-green"
    if s in {"ASK_USER", "ASK"}:
        return "decision-card-amber"
    if s in {"BLOCKED", "BLOCK", "REJECTED", "USER_REJECTED", "INSUFFICIENT_FUNDS"}:
        return "decision-card-red"
    return "decision-card-slate"


def _render_decision_card(item: dict[str, Any]) -> None:
    status = str(item.get("status", "UNKNOWN"))
    border = _decision_border_class(status)
    amount = float(item.get("amount", 0))
    payee = item.get("payee", "Unknown")
    category = str(item.get("category", "")).capitalize()
    txn_date = item.get("date", "")
    decision_id = item.get("decision_id", "")
    reason = item.get("reason", "")

    meta_parts = [p for p in [category, txn_date, decision_id] if p]
    card_html = (
        f'<div class="decision-card {border}">'
        '<div class="decision-top">'
        f'<div><div class="decision-amount">{format_inr(amount)}</div>'
        f'<div class="decision-payee">{escape_text(payee)}</div></div>'
        f'<div>{status_badge_html(status)}</div>'
        '</div>'
        f'<div class="decision-meta">{escape_text(" · ".join(meta_parts))}</div>'
        f'<p class="decision-reason">{escape_text(reason)}</p>'
        '</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_chat(sim_date: str) -> None:
    page_header(
        "Chat",
        "Submit a shopping request. Every payment is checked by the spending guard before any balance changes.",
        chip=f"Payment date: {sim_date}",
    )

    st.markdown('<div class="sidebar-section-label">Example requests</div>', unsafe_allow_html=True)
    examples = [
        ("Groceries — ₹500", "Buy Rs 500 of groceries from FreshBasket Groceries"),
        ("Groceries — ₹1,500", "Buy Rs 1500 of groceries from GreenLeaf Mart"),
        ("Groceries — ₹2,500", "Buy Rs 2500 of groceries from FreshBasket Groceries"),
        ("Electronics — ₹300", "Buy Rs 300 headphones from GadgetBazaar"),
    ]
    selected_prompt: str | None = None
    cols = st.columns(4)
    for col, (label, prompt) in zip(cols, examples):
        if col.button(label, key=f"ex_{label}", use_container_width=True):
            selected_prompt = prompt

    st.markdown('<div style="height: 0.75rem;"></div>', unsafe_allow_html=True)

    # Render conversation history
    history = st.session_state["chat_history"]
    if not history:
        st.markdown(
            '<div class="ui-card"><div class="empty-box">'
            'Pick an example request above or type a payment request below to see how the guard responds.'
            '</div></div>',
            unsafe_allow_html=True,
        )
    else:
        for entry in history:
            st.markdown(
                f'<div class="user-bubble">{escape_text(entry["user_message"])}</div>',
                unsafe_allow_html=True,
            )
            _render_decision_card(entry["card"])

    # Clear Approve and Reject buttons when approval is needed
    pending = st.session_state.get("pending_ask")
    if pending:
        st.markdown(
            '<div class="notice-amber">'
            f'Approval needed for <strong>{format_inr(pending["pending_request"]["amount"])}</strong> '
            f'to <strong>{escape_text(pending["pending_request"]["payee"])}</strong>. '
            'No money has been debited yet.'
            '</div>',
            unsafe_allow_html=True,
        )
        b1, b2, _spacer = st.columns([1, 1, 3])
        if b1.button("Approve", type="primary", use_container_width=True, key="chat_approve_btn"):
            with st.spinner("Recording approval..."):
                res, err = api_post(
                    "/api/chat/decision",
                    {
                        "decision_id": pending["decision_id"],
                        "pending_request": pending["pending_request"],
                        "approved": True,
                    },
                )
            if err or not isinstance(res, dict):
                st.error(err or "Could not approve payment.")
            else:
                req = pending["pending_request"]
                st.session_state["chat_history"].append(
                    {
                        "user_message": "Approved pending payment.",
                        "card": {
                            "status": res.get("status", "PAID"),
                            "amount": req.get("amount", 0),
                            "payee": req.get("payee", ""),
                            "category": req.get("category", ""),
                            "date": req.get("date", ""),
                            "decision_id": pending["decision_id"],
                            "reason": " ".join(res.get("reasons", []))
                            or f"Debited {format_inr(req.get('amount', 0))}.",
                        },
                    }
                )
                st.session_state["pending_ask"] = None
                st.rerun()

        if b2.button("Reject", use_container_width=True, key="chat_reject_btn"):
            with st.spinner("Recording rejection..."):
                res, err = api_post(
                    "/api/chat/decision",
                    {
                        "decision_id": pending["decision_id"],
                        "pending_request": pending["pending_request"],
                        "approved": False,
                    },
                )
            if err or not isinstance(res, dict):
                st.error(err or "Could not reject payment.")
            else:
                req = pending["pending_request"]
                st.session_state["chat_history"].append(
                    {
                        "user_message": "Rejected pending payment.",
                        "card": {
                            "status": "REJECTED",
                            "amount": req.get("amount", 0),
                            "payee": req.get("payee", ""),
                            "category": req.get("category", ""),
                            "date": req.get("date", ""),
                            "decision_id": pending["decision_id"],
                            "reason": "User rejected this payment. No money was debited.",
                        },
                    }
                )
                st.session_state["pending_ask"] = None
                st.rerun()

    typed_prompt = st.chat_input("Type a payment request (e.g., Buy Rs 450 groceries from FreshBasket Groceries)")
    user_message = typed_prompt or selected_prompt

    if user_message:
        with st.spinner("Checking payment against guard rules..."):
            res, err = api_post(
                "/api/chat",
                {"message": user_message, "default_date": sim_date},
            )
        if err or not isinstance(res, dict):
            st.error(err or "Could not process request.")
            return

        pay_res = res.get("payment_result") or {}
        parsed = res.get("parsed_request") or {}
        status = str(res.get("status", pay_res.get("status", "UNKNOWN")))
        reasons = pay_res.get("reasons", [])
        reason_text = " ".join(reasons) if reasons else res.get("assistant_reply", "")

        st.session_state["chat_history"].append(
            {
                "user_message": user_message,
                "card": {
                    "status": status,
                    "amount": parsed.get("amount", 0),
                    "payee": parsed.get("payee", "Unknown"),
                    "category": parsed.get("category", ""),
                    "date": parsed.get("date", sim_date),
                    "decision_id": pay_res.get("decision_id", ""),
                    "reason": reason_text,
                },
            }
        )
        if status == "ASK_USER" and pay_res.get("pending_request"):
            st.session_state["pending_ask"] = {
                "decision_id": pay_res.get("decision_id", ""),
                "pending_request": pay_res["pending_request"],
            }
        else:
            st.session_state["pending_ask"] = None
        st.rerun()


# ---------------------------------------------------------------------------
# Page 3: Disputes (searchable clickable table, details, analysis, confirm)
# ---------------------------------------------------------------------------

def _issue_label(issue_type: str) -> str:
    labels = {
        "failed_debited": "Failed payment (debited)",
        "fraud": "Suspected unauthorised / fraud",
        "duplicate": "Possible duplicate charge",
        "other": "General dispute",
    }
    return labels.get(issue_type, issue_type)


def render_disputes() -> None:
    page_header(
        "Disputes",
        "Select a transaction to review the applicable RBI rule, deadlines, citations, and draft complaint.",
    )

    if st.session_state.get("dispute_notice"):
        st.markdown(
            f'<div class="notice-green">{escape_text(st.session_state["dispute_notice"])}</div>',
            unsafe_allow_html=True,
        )

    # 3-step progress bar
    has_analysis = isinstance(st.session_state.get("dispute_result"), dict)
    confirm_open = bool(st.session_state.get("dispute_confirm_open"))
    s1_cls = "step-pill step-done" if st.session_state.get("last_selected_txn_id") else "step-pill step-active"
    s2_cls = (
        "step-pill step-done"
        if confirm_open
        else ("step-pill step-active" if (has_analysis or st.session_state.get("last_selected_txn_id")) else "step-pill")
    )
    s3_cls = "step-pill step-active" if confirm_open else "step-pill"
    stepper_html = (
        '<div class="stepper">'
        f'<div class="{s1_cls}"><span class="step-num">1</span>Select transaction</div>'
        f'<div class="{s2_cls}"><span class="step-num">2</span>Review analysis</div>'
        f'<div class="{s3_cls}"><span class="step-num">3</span>Approve complaint</div>'
        '</div>'
    )
    st.markdown(stepper_html, unsafe_allow_html=True)

    # Filter bar
    f1, f2, f3 = st.columns([2, 1, 1])
    search_text = f1.text_input("Search transactions", placeholder="ID, payee, channel, or description")
    status_filter = f2.selectbox(
        "Status",
        options=["failed_debited", "disputed", "completed", "blocked", "all"],
        format_func=lambda v: {
            "failed_debited": "Failed (debited)",
            "disputed": "Disputed",
            "completed": "Completed",
            "blocked": "Blocked",
            "all": "All statuses",
        }[v],
        index=0,
    )
    period_filter = f3.selectbox(
        "Date period",
        options=["all", "pre_2027", "post_2027"],
        format_func=lambda v: {
            "all": "All dates",
            "pre_2027": "Before 1 Jan 2027",
            "post_2027": "From 1 Jan 2027",
        }[v],
        index=0,
    )

    params: dict[str, Any] = {"search": search_text, "status": status_filter, "limit": 500}
    if period_filter == "pre_2027":
        params["date_to"] = "2026-12-31"
    elif period_filter == "post_2027":
        params["date_from"] = "2027-01-01"

    rows, err = api_get("/api/transactions", params=params)
    if err:
        st.error(err)
        return
    rows = rows or []

    if not rows:
        st.markdown(
            '<div class="ui-card"><div class="empty-box">'
            'No transactions match your search and filters. Try clearing the search or choosing "All statuses".'
            '</div></div>',
            unsafe_allow_html=True,
        )
        return

    # Searchable, clickable table (click any row to select it)
    table_df = pd.DataFrame(
        [
            {
                "ID": r["id"],
                "Date": r["date"],
                "Payee": r["payee"],
                "Channel": r.get("channel", "-"),
                "Amount": format_inr(r["amount"]),
                "Status": r["status"].replace("_", " ").capitalize(),
            }
            for r in rows
        ]
    )

    st.caption("Click a row in the table below to select a transaction.")
    selection = st.dataframe(
        table_df,
        use_container_width=True,
        hide_index=True,
        height=260,
        on_select="rerun",
        selection_mode="single-row",
        key="dispute_txn_table",
    )

    selected_indices = selection.selection.rows if selection and selection.selection else []
    selected_txn = rows[selected_indices[0]] if selected_indices else None

    if not selected_txn:
        st.markdown(
            '<div class="ui-card"><div class="empty-box">'
            'No transaction selected yet. Click any row above to view its details and run analysis.'
            '</div></div>',
            unsafe_allow_html=True,
        )
    else:
        tid = selected_txn["id"]
        # Clear previous analysis automatically when user picks a different row
        if st.session_state["last_selected_txn_id"] != tid:
            st.session_state["last_selected_txn_id"] = tid
            st.session_state["dispute_result"] = None
            st.session_state["dispute_confirm_open"] = False
            st.session_state["dispute_notice"] = None

        reported = selected_txn.get("reported_date") or "Not reported"
        cyber = "Yes" if selected_txn.get("cyber_portal_reported") else "No"
        detail_html = (
            '<div class="ui-card">'
            '<div class="card-header">'
            f'<h2 class="card-title">Selected Transaction: {escape_text(tid)}</h2>'
            f'{status_badge_html(selected_txn.get("status"))}'
            '</div>'
            '<div class="detail-grid">'
            f'<div><div class="detail-item-label">Date</div><div class="detail-item-value">{escape_text(selected_txn.get("date"))}</div></div>'
            f'<div><div class="detail-item-label">Amount</div><div class="detail-item-value">{format_inr(selected_txn.get("amount", 0))}</div></div>'
            f'<div><div class="detail-item-label">Payee</div><div class="detail-item-value">{escape_text(selected_txn.get("payee"))}</div></div>'
            f'<div><div class="detail-item-label">Channel</div><div class="detail-item-value">{escape_text(selected_txn.get("channel", "-"))}</div></div>'
            f'<div><div class="detail-item-label">Category</div><div class="detail-item-value">{escape_text(str(selected_txn.get("category", "")).capitalize())}</div></div>'
            f'<div><div class="detail-item-label">Reported Date</div><div class="detail-item-value">{escape_text(reported)}</div></div>'
            f'<div><div class="detail-item-label">Cyber Helpline 1930</div><div class="detail-item-value">{cyber}</div></div>'
            f'<div><div class="detail-item-label">Description</div><div class="detail-item-value">{escape_text(selected_txn.get("description") or "-")}</div></div>'
            '</div></div>'
        )
        st.markdown(detail_html, unsafe_allow_html=True)

        user_note = st.text_input(
            "Optional note for the analysis",
            placeholder="Example: charged twice on the same order, or unauthorised OTP debit",
            key=f"note_{tid}",
        )
        if st.button("Analyze", type="primary", key=f"analyze_btn_{tid}"):
            st.session_state["dispute_notice"] = None
            st.session_state["dispute_confirm_open"] = False
            with st.spinner("Analyzing transaction, checking guard log, and retrieving RBI rules..."):
                result, a_err = api_post(
                    "/api/disputes/analyze",
                    {"transaction_id": tid, "user_note": user_note},
                )
            if a_err or not isinstance(result, dict):
                st.error(a_err or "Analysis failed.")
            else:
                st.session_state["dispute_result"] = result
                st.rerun()

    # Render analysis result
    result = st.session_state.get("dispute_result")
    if isinstance(result, dict) and selected_txn and result.get("transaction_id") == selected_txn["id"]:
        ret = result.get("retrieval") or {}
        found = bool(ret.get("found"))
        deadlines = result.get("deadlines") or []
        chunks = ret.get("chunks") or []
        issue_type = str(result.get("issue_type", "other"))
        regime = str(ret.get("regime_used", ""))
        doc_name = ret.get("applicable_doc") or "None found"

        # Applicable rule & Deadlines (2 balanced cards)
        if found:
            rule_badge = status_badge_html("approved") if regime != "no_rule_in_docs" else status_badge_html("no_rule_in_docs")
            rule_body = (
                f'<p class="rule-card-body"><strong>Issue:</strong> {escape_text(_issue_label(issue_type))}<br/>'
                f'<strong>Document:</strong> {escape_text(doc_name)}<br/>'
                f'<strong>Regime:</strong> {escape_text(regime)}</p>'
            )
        else:
            rule_badge = status_badge_html("no_rule_in_docs")
            rule_body = f'<p class="rule-card-body">{escape_text(ret.get("message", "No relevant rule found."))}</p>'

        if deadlines:
            dl_items = "".join(
                f'<li>{escape_text(d["label"])} <span class="deadline-source">({escape_text(d["source"])})</span></li>'
                for d in deadlines
            )
            deadlines_html = f'<ul class="deadline-list">{dl_items}</ul>'
        else:
            deadlines_html = '<p class="rule-card-body">No deadline rule found in the provided RBI documents.</p>'

        two_col_html = (
            '<div class="cards-2col">'
            '<div class="rule-card">'
            f'<div class="rule-card-top"><h3 class="rule-card-title">Applicable rule</h3>{rule_badge}</div>'
            f'{rule_body}'
            '</div>'
            '<div class="rule-card">'
            '<div class="rule-card-top"><h3 class="rule-card-title">Deadlines</h3></div>'
            f'{deadlines_html}'
            '</div>'
            '</div>'
        )
        st.markdown(two_col_html, unsafe_allow_html=True)

        if not found:
            st.markdown(
                f'<div class="notice-amber">No specific rule found: {escape_text(ret.get("message", ""))}</div>',
                unsafe_allow_html=True,
            )

        for warn in result.get("citation_warnings") or []:
            st.markdown(
                f'<div class="notice-amber">Citation check warning: {escape_text(warn)}</div>',
                unsafe_allow_html=True,
            )

        # Expandable citations with file, page, and exact clause text
        if chunks:
            st.markdown('<div class="sidebar-section-label">Citations</div>', unsafe_allow_html=True)
            for idx, ch in enumerate(chunks, start=1):
                title = (
                    f"{idx}. {ch['source_file']} — Page {ch['page']} "
                    f"({ch['clause_id']}, effective {ch['effective_date']})"
                )
                with st.expander(title):
                    st.caption(
                        f"Section: {ch['section']} | Issue date: {ch['issue_date']} | "
                        f"Effective date: {ch['effective_date']}"
                    )
                    st.write(ch["text"])

        # Editable draft
        st.markdown('<div class="sidebar-section-label">Editable complaint draft</div>', unsafe_allow_html=True)
        edited_draft = st.text_area(
            "Complaint draft",
            value=result.get("draft_text", ""),
            height=260,
            label_visibility="collapsed",
            key=f"draft_editor_{result['transaction_id']}_{issue_type}",
        )

        # Two-step confirmation before filing
        if not st.session_state["dispute_confirm_open"]:
            c1, c2, _sp = st.columns([1.2, 1, 2.8])
            if c1.button("File complaint", type="primary", use_container_width=True, key="open_confirm_file"):
                st.session_state["dispute_confirm_open"] = True
                st.rerun()
            if c2.button("Discard draft", use_container_width=True, key="discard_draft_btn"):
                st.session_state["dispute_result"] = None
                st.session_state["dispute_notice"] = "Draft discarded. No complaint was filed."
                st.rerun()
        else:
            st.markdown(
                '<div class="notice-amber">'
                f'<strong>Confirm filing:</strong> Submit this mock complaint for '
                f'<strong>{escape_text(result["transaction_id"])}</strong>? '
                'It will be saved locally under Filed Mock Complaints (not sent to any real bank).'
                '</div>',
                unsafe_allow_html=True,
            )
            b1, b2, _sp = st.columns([1.4, 1, 2.6])
            if b1.button("Confirm and file", type="primary", use_container_width=True, key="confirm_file_btn"):
                with st.spinner("Filing mock complaint..."):
                    filed, f_err = api_post(
                        "/api/disputes/file",
                        {
                            "transaction_id": result["transaction_id"],
                            "issue_summary": result.get("issue_summary", ""),
                            "draft_text": edited_draft,
                            "citations": result.get("citations", []),
                            "user_approved": True,
                        },
                    )
                if f_err or not isinstance(filed, dict):
                    st.error(f_err or "Could not file complaint.")
                else:
                    st.session_state["dispute_notice"] = (
                        f"Filed mock complaint {filed.get('complaint_id')} for {result['transaction_id']}."
                    )
                    st.session_state["dispute_result"] = None
                    st.session_state["dispute_confirm_open"] = False
                    st.rerun()
            if b2.button("Cancel", use_container_width=True, key="cancel_file_btn"):
                st.session_state["dispute_confirm_open"] = False
                st.rerun()

    # Filed mock complaints table
    st.markdown('<div style="height: 0.75rem;"></div>', unsafe_allow_html=True)
    complaints, c_err = api_get("/api/complaints")
    if c_err:
        st.error(c_err)
        return
    complaints = complaints or []
    if not complaints:
        st.markdown(
            '<div class="ui-card"><div class="card-header">'
            '<h2 class="card-title">Filed Mock Complaints</h2></div>'
            '<div class="empty-box">No complaints filed yet.</div></div>',
            unsafe_allow_html=True,
        )
        return

    comp_rows = "".join(
        '<tr>'
        f'<td class="mono-id">{escape_text(c.get("complaint_id"))}</td>'
        f'<td class="nowrap-cell">{escape_text(c.get("transaction_id"))}</td>'
        f'<td class="nowrap-cell muted-cell">{escape_text(c.get("transaction_date"))}</td>'
        f'<td class="num-col">{format_inr(c.get("amount", 0))}</td>'
        f'<td class="muted-cell">{escape_text(", ".join(dict.fromkeys(f"{x.get("source_file")} p.{x.get("page")}" for x in c.get("citations", []))) or "None (no rule found)")}</td>'
        f'<td>{status_badge_html(c.get("status"))}</td>'
        '</tr>'
        for c in complaints
    )
    st.markdown(
        '<div class="ui-card"><div class="card-header">'
        '<h2 class="card-title">Filed Mock Complaints</h2>'
        f'<span class="card-meta">{len(complaints)} total</span></div>'
        '<div class="table-wrap"><table class="data-table">'
        '<thead><tr><th>Complaint ID</th><th>Txn ID</th><th>Date</th>'
        '<th class="num-col">Amount</th><th>Citations</th><th>Status</th></tr></thead>'
        f'<tbody>{comp_rows}</tbody></table></div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 4: Audit Log (filters, text+colour badges, CSV download)
# ---------------------------------------------------------------------------

def render_audit_log() -> None:
    page_header(
        "Audit Log",
        "Complete history of every spending guard decision and user follow-up.",
    )

    f1, f2, f3 = st.columns([2, 1.2, 0.9])
    search_q = f1.text_input("Search audit log", placeholder="Decision ID, payee, or reason")
    status_choice = f2.selectbox(
        "Filter by decision",
        options=[
            "all",
            "APPROVE",
            "ASK",
            "BLOCK",
            "PAID",
            "USER_APPROVED_PAID",
            "USER_REJECTED",
            "BLOCK_OVERRIDE_DENIED",
            "INSUFFICIENT_FUNDS",
        ],
        format_func=lambda v: "All decisions" if v == "all" else v.replace("_", " ").capitalize(),
    )
    csv_bytes, csv_err = api_get_bytes("/api/audit-log/export")
    with f3:
        st.markdown('<div style="height: 1.75rem;"></div>', unsafe_allow_html=True)
        if csv_bytes:
            st.download_button(
                "Download CSV",
                data=csv_bytes,
                file_name="audit_log.csv",
                mime="text/csv",
                use_container_width=True,
            )
        elif csv_err:
            st.caption(csv_err)

    entries, err = api_get(
        "/api/audit-log",
        params={"decision": status_choice, "search": search_q, "limit": 500},
    )
    if err:
        st.error(err)
        return
    entries = entries or []

    if not entries:
        st.markdown(
            '<div class="ui-card"><div class="empty-box">'
            'No audit log entries match your filters yet.'
            '</div></div>',
            unsafe_allow_html=True,
        )
        return

    rows_html = "".join(
        '<tr>'
        f'<td class="nowrap-cell muted-cell">{escape_text(str(e.get("timestamp", ""))[:19].replace("T", " "))}</td>'
        f'<td class="mono-id">{escape_text(e.get("decision_id"))}</td>'
        f'<td>{status_badge_html(e.get("decision"))}</td>'
        f'<td class="num-col">{format_inr((e.get("request") or {}).get("amount", 0)) if isinstance(e.get("request"), dict) else "-"}</td>'
        f'<td>{escape_text((e.get("request") or {}).get("payee", "-"))}</td>'
        f'<td class="muted-cell">{escape_text(" | ".join(e.get("reasons", [])))}</td>'
        '</tr>'
        for e in entries
    )
    st.markdown(
        '<div class="ui-card"><div class="card-header">'
        '<h2 class="card-title">Guard Decisions</h2>'
        f'<span class="card-meta">{len(entries)} entries</span></div>'
        '<div class="table-wrap"><table class="data-table">'
        '<thead><tr><th>Time (UTC)</th><th>Decision ID</th><th>Status</th>'
        '<th class="num-col">Amount</th><th>Payee</th><th>Reason</th></tr></thead>'
        f'<tbody>{rows_html}</tbody></table></div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 5: Spending Rules (simple white cards)
# ---------------------------------------------------------------------------

def render_spending_rules() -> None:
    page_header(
        "Spending Rules",
        "Fixed Python rules checked before every payment. Block rules always take priority.",
    )

    data, err = api_get("/api/rules")
    if err or not isinstance(data, dict):
        st.error(err or "Could not load spending rules.")
        return

    rule_cards = "".join(
        '<div class="rule-card">'
        '<div class="rule-card-top">'
        f'<h3 class="rule-card-title">{escape_text(r["title"])}</h3>'
        f'{status_badge_html(r["decision"])}'
        '</div>'
        f'<p class="rule-card-body">Priority {int(r["priority"])} &middot; {escape_text(r["detail"])}</p>'
        '</div>'
        for r in data.get("rules", [])
    )
    st.markdown(f'<div class="cards-2col">{rule_cards}</div>', unsafe_allow_html=True)

    # Trusted payees card
    pills = "".join(
        f'<span class="payee-pill">{escape_text(p)}</span>'
        for p in data.get("trusted_payees", [])
    )
    st.markdown(
        '<div class="ui-card">'
        '<div class="card-header"><h2 class="card-title">Trusted Grocery Payees</h2></div>'
        f'<div class="payee-pill-row">{pills}</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Source RBI documents card
    doc_rows = "".join(
        '<tr>'
        f'<td class="mono-id">{escape_text(d["file"])}</td>'
        f'<td>{escape_text(d["covers"])}</td>'
        f'<td class="nowrap-cell muted-cell">{escape_text(d["issued"])}</td>'
        f'<td class="nowrap-cell muted-cell">{escape_text(d["effective"])}</td>'
        '</tr>'
        for d in data.get("source_documents", [])
    )
    gaps_html = "".join(f'<li>{escape_text(g)}</li>' for g in data.get("known_gaps", []))
    st.markdown(
        '<div class="ui-card">'
        '<div class="card-header"><h2 class="card-title">Reference RBI Documents</h2></div>'
        '<div class="table-wrap"><table class="data-table">'
        '<thead><tr><th>File</th><th>What it covers</th><th>Issued</th><th>Effective</th></tr></thead>'
        f'<tbody>{doc_rows}</tbody></table></div>'
        f'<div class="kpi-foot" style="margin-top: 1rem;"><strong>Known gaps:</strong>'
        f'<ul class="deadline-list">{gaps_html}</ul></div>'
        '</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Agent Payment Guard",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session()
    load_styles()

    page, sim_date = render_sidebar()

    if page == "Dashboard":
        render_dashboard(sim_date)
    elif page == "Chat":
        render_chat(sim_date)
    elif page == "Disputes":
        render_disputes()
    elif page == "Audit Log":
        render_audit_log()
    elif page == "Spending Rules":
        render_spending_rules()


if __name__ == "__main__":
    main()
