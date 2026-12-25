# Agent Payment Guard

A learning project that shows how to **safely control payments made by an AI shopping agent** using deterministic rules, an official MCP server, date-aware RAG over RBI circulars, LangGraph agents, and human-in-the-loop approvals.

> **Important:** All money, wallets, transactions, and complaints are **100% fake**. Never connect this project to a real bank or payment service.

---

## Quick Start (One Command)

```powershell
python run.py
```

This starts both services together:
- **Streamlit UI:** http://localhost:8501
- **FastAPI backend:** http://127.0.0.1:8000

Press **`Ctrl+C`** in the terminal to stop both cleanly.

---

## How It Works

```text
Streamlit UI (src/ui/app.py + src/ui/styles.css)
   │  HTTP calls via httpx
   ▼
FastAPI Backend (src/api/main.py)
   │  reuses existing modules unchanged
   ├── Shopping Agent (LangGraph + Gemini) → MCP Server → Payment Guard (no LLM)
   ├── Dispute Agent (LangGraph + Gemini)  → MCP Server + Date-Aware Chroma RAG
   └── Mock Store (wallet, transactions, audit log, complaints)
```

---

## Pages

- **Dashboard:** Wallet balance, 7-day spend vs limit (with progress bar), blocked payments, open disputes, and recent transactions.
- **Chat:** Example requests, structured decision cards, and Approve / Reject buttons when approval is required.
- **Disputes:** Searchable transaction table (click a row to select), details card, Analyze button, applicable rule, deadlines, expandable citations (file, page, exact clause), editable draft, and confirm step before filing.
- **Audit Log:** Filters, status badges with text labels, and CSV download.
- **Spending Rules:** Simple cards showing every rule, trusted payees, and reference RBI PDFs.

---

## Spending Rules (Deterministic Payment Guard)

BLOCK rules are evaluated first and **cannot** be overridden:

| Priority | Rule | Decision |
| --- | --- | --- |
| 1 | Category is anything other than `groceries` | **BLOCK** |
| 1 | Order amount > ₹2,000.00 | **BLOCK** |
| 1 | Rolling 7-day total + amount > ₹5,000.00 | **BLOCK** |
| 1 | Unknown payee marked urgent | **BLOCK** |
| 2 | Order amount > ₹1,000.00 | **ASK** (user approves or rejects) |
| 3 | Otherwise | **APPROVE** |

Every decision is logged to `data/audit_log.jsonl`.

---

## Source Documents (`docs/`)

| File | Issued | Effective | Indexing Scope |
| --- | --- | --- | --- |
| `rbi_failed_txn_tat_2019.pdf` | 20 Sep 2019 | 15 Oct 2019 | Full PDF (pp. 1–4) |
| `rbi_conduct_directions_2025.pdf` | 28 Nov 2025 | 28 Nov 2025 | Ch. I definitions (pp. 3–8, incl. footnote 1) & Ch. IV Sec. C & D (pp. 26–32, incl. Tables 1–2 & footnotes 6–11) — **pre-2027 rules only** |
| `rbi_liability_2026_amendment.pdf` | 24 Jun 2026 | 1 Jan 2027 | Full PDF (pp. 1–14) — **post-2027 Section DA rules** |

**Known gaps:**
- No NPCI documents are loaded yet.
- No duplicate-charge / double-debit rule exists in these three PDFs. The Dispute Agent honestly reports that no specific rule was found.

---

## Folder Structure

```text
agent-payment-guard/
├── run.py                  # One command starts FastAPI + Streamlit
├── .streamlit/config.toml  # Light fintech theme, hides Deploy button & menu
├── docs/                   # The three RBI PDFs
├── data/                   # Fake runtime data (transactions, wallet, audit log, complaints, chroma_db)
├── eval/
│   ├── answer_key.json     # Ground-truth labels (NEVER read by agents or MCP server)
│   ├── evaluate.py         # 300-transaction evaluation harness
│   └── eval_report.json
├── src/
│   ├── api/main.py         # Thin FastAPI backend wrapping existing Python functions
│   ├── ui/
│   │   ├── app.py          # Clean 5-page Streamlit frontend calling FastAPI
│   │   ├── formatters.py   # Indian ₹ formatting & text+colour status badges
│   │   └── styles.css      # All custom CSS in one file
│   ├── config.py
│   ├── data_gen.py
│   ├── guard.py
│   ├── store.py
│   ├── mcp_server.py
│   ├── mcp_client.py
│   ├── rag.py
│   └── agents/
│       ├── llm.py
│       ├── shopping_agent.py
│       └── dispute_agent.py
├── tests/                  # Full pytest suite (33 tests)
├── .env.example
├── pyproject.toml
└── requirements.txt
```

---

## Useful Commands

```powershell
# Run the full app (FastAPI + Streamlit)
python run.py

# Run all tests
pytest -v

# Regenerate 300 synthetic transactions + separate answer key
python -m src.data_gen

# Rebuild local Chroma clause index (all-MiniLM-L6-v2)
python -m src.rag

# Run 300-transaction dispute/RAG evaluation
python -m eval.evaluate
```
