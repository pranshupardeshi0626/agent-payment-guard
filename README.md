<div align="center">

# Agent Payment Guard

**Deterministic guardrails, MCP isolation, and date-aware RBI regulatory RAG for AI shopping agents.**

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-1D4ED8?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agents-111827?style=flat-square)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Local%20RAG-3B82F6?style=flat-square)
![MCP](https://img.shields.io/badge/MCP-Python%20SDK%20v2-0F172A?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-42%20passed-16A34A?style=flat-square)

*Educational fintech prototype — all balances, transactions, and complaints are 100% synthetic. Never connected to any real bank or payment rail.*

</div>

---

## Dashboard Preview

![Agent Payment Guard Dashboard](assets/dashboard.png)

> **More views:**
> <details>
> <summary><b>Disputes</b> (3-step workflow, searchable table, date-aware citations)</summary>
> <br/>
>
> ![Disputes Page](assets/disputes.png)
> </details>
>
> <details>
> <summary><b>Audit Log</b> (filterable guard decisions, status badges, CSV export)</summary>
> <br/>
>
> ![Audit Log Page](assets/audit-log.png)
> </details>
>
> <details>
> <summary><b>Spending Rules</b> (deterministic priority policy, trusted payees, RBI sources)</summary>
> <br/>
>
> ![Spending Rules Page](assets/spending-rules.png)
> </details>

---

## Why This Project Matters (The Fintech Problem)

Giving an LLM direct access to a payment API creates three unacceptable risks:

1. **Non-deterministic policy enforcement** — an LLM can be tricked, hallucinate, or miscalculate a rolling weekly spend limit.
2. **Tool-level bypasses** — if an agent has access to a raw `debit()` tool, guardrails are only suggestions.
3. **Stale or hallucinated regulatory citations** — payment dispute rules change by **effective date** (e.g., RBI's 2026 Amendment replaces the 2025 Directions for electronic banking transactions from **1 January 2027**).

**Agent Payment Guard** separates *language understanding* (LLM) from *authorization & compliance* (deterministic code + MCP boundary + clause-level date-aware RAG + human-in-the-loop approval).

---

## Key Engineering Highlights

| Capability | Design Choice |
| --- | --- |
| **Zero-LLM Payment Authorization** | `PaymentGuard` (`src/guard.py`) uses exact `Decimal` paise arithmetic. Zero LLM imports — enforced by an automated unit test. |
| **No-Bypass MCP Boundary** | Official **MCP Python SDK v2** (`MCPServer` over stdio) exposes only `make_payment`. No raw debit or evaluation-file tools exist. `BLOCK` cannot be overridden even with `user_approved=True`. |
| **Date-Aware Regulatory RAG** | Clause-level chunking (not naive character splitting) storing `source_file`, `page`, `issue_date`, `effective_date`, `clause_id`, `section`, and `regime`. Queries filter strictly by issue type and transaction date **before** vector search. |
| **Anti-Hallucination Grounding** | Every rule claim cites `(source_file, page)`. When no rule exists in the corpus (e.g., **duplicate charges**), the retriever explicitly returns `found=False` and refuses to invent a regulation. |
| **Human-in-the-Loop Approvals** | Orders above `₹1,000` pause for explicit **Approve / Reject**. Every drafted dispute complaint stops at `AWAITING_APPROVAL` and requires a two-step confirmation before calling MCP `file_complaint`. |
| **Secret & Eval Isolation** | `GEMINI_API_KEY` stays strictly inside the FastAPI `api` container (never exposed to the `ui` container or browser). Ground-truth labels (`eval/answer_key.json`) are isolated outside `src/` and checked by a test. |
| **Containerized Deployment** | Slim `python:3.12-slim` image with CPU-only PyTorch, pre-cached `all-MiniLM-L6-v2` embeddings, pre-built Chroma index, service healthchecks, and mounted `./data` persistence. |

---

## Architecture

```mermaid
flowchart LR
    U["User (Browser :8501)"] --> UI["Streamlit UI<br/>src/ui/app.py + styles.css"]
    UI -->|HTTP JSON| API["FastAPI Backend (:8000)<br/>src/api/main.py"]

    API --> SA["Shopping Agent<br/>(LangGraph + Gemini)"]
    API --> DA["Dispute Agent<br/>(LangGraph + Gemini)"]

    SA --> MCP["Mock MCP Server<br/>(Official SDK v2, stdio)"]
    DA --> MCP
    DA --> RAG["Date-Aware RAG<br/>ChromaDB + all-MiniLM-L6-v2"]
    RAG --> PDFS["docs/ (3 RBI PDFs)<br/>134 clause chunks"]

    MCP --> GUARD["PaymentGuard<br/>(Deterministic Python, NO LLM)"]
    GUARD --> STORE["Mock Store<br/>wallet · txns · audit_log · complaints"]
```

---

## Deterministic Spending Policy

`BLOCK` rules are evaluated **first** and always take priority over `ASK` and `APPROVE`:

| Priority | Condition | Decision |
| :---: | --- | --- |
| **1** | Category is anything other than `groceries` | **BLOCK** |
| **1** | Single order amount `> ₹2,000.00` | **BLOCK** |
| **1** | Rolling 7-day total + order amount `> ₹5,000.00` | **BLOCK** |
| **1** | Unknown payee marked `urgent` | **BLOCK** |
| **2** | Grocery order `> ₹1,000.00` (within all limits) | **ASK** *(user approves or rejects)* |
| **3** | Otherwise | **APPROVE** |

Exact boundary tests verify `₹1,000.00` vs `₹1,000.01`, `₹2,000.00` vs `₹2,000.01`, rolling 7-day `₹5,000.00` vs `₹5,000.01`, `₹0` / negative amounts, and `BLOCK`-over-`ASK` priority. Every decision and follow-up (`PAID`, `USER_APPROVED_PAID`, `USER_REJECTED`, `BLOCK_OVERRIDE_DENIED`, `INSUFFICIENT_FUNDS`) is appended to `data/audit_log.jsonl`.

---

## Regulatory Knowledge Base (`docs/`)

| PDF Document | Issued | Effective | Indexed Scope | Chunks | Regime |
| --- | --- | --- | --- | :---: | --- |
| `rbi_failed_txn_tat_2019.pdf` | 20 Sep 2019 | 15 Oct 2019 | Full document (pp. 1–4) | 26 | `failed_txn` |
| `rbi_conduct_directions_2025.pdf` | 28 Nov 2025 | 28 Nov 2025 | Ch. I definitions (pp. 3–8, incl. footnote 1) & Ch. IV Sec. C–D (pp. 26–32, incl. Tables 1–2 & footnotes 6–11) | 53 | `pre_2027` |
| `rbi_liability_2026_amendment.pdf` | 24 Jun 2026 | 01 Jan 2027 | Full document (pp. 1–14, Section DA & Annex II) | 55 | `post_2027` |

**Total:** `134` clause-level chunks indexed locally in ChromaDB with `all-MiniLM-L6-v2` (works offline).

---

## Verification & Evaluation Results

### 1. Automated Test Suite (`pytest -v`)
- **Local Python:** `42/42 passed` (includes security regression tests for prompt-injection payee spoofing, `NaN`/`Infinity` blocking, payment idempotency, tamper-proof server-side approvals, post-generation citation verification, exact credit-card-only 5-day deadline label, unindexed-topic RAG rejection, UPI re-ranking, and Indian ₹ formatting).
- **Inside Docker (`python:3.12-slim`):** previously verified `33 passed in 16.89s`; re-verify with `docker compose build` and `docker run --rm agent-payment-guard:latest pytest -v` after starting Docker Desktop.

### 2. 300-Transaction Offline Evaluation (`python -m eval.evaluate`)
Evaluated across `300` synthetic transactions (`150` pre-2027, `150` post-2027) including `40` duplicate records, `30` failed-but-debited payments, and `40` scam/unauthorised cases against the isolated `eval/answer_key.json` (report saved to `eval/eval_report.json`):

| Metric | Result |
| --- | :---: |
| Issue classification accuracy (`300` txns) | **100.0%** (`300/300`) |
| Date-aware regime routing (`110` dispute txns) | **100.0%** (`110/110`) |
| Source PDF citation accuracy (`110` dispute txns) | **100.0%** (`110/110`) |
| Duplicate-charge honesty (no invented rule) | **40/40** (`100.0%`) |
| Substantive clause hit rate (`failed_txn` / `pre_2027` / `post_2027`) | **30/30 · 20/20 · 20/20** |
| Cross-regime leaks (2025 vs. 2026 PDF) | **0** |
| Invalid citation metadata | **0** |
| Auto-filed complaints during evaluation | **0** |

> *Note:* This offline harness scores the classifier, date router, and live Chroma retriever on clean synthetic narrations (no 300 live Gemini calls). See **Limitations** below.

---

## Quick Start

### 1. Optional: Configure Gemini API Key
```powershell
Copy-Item .env.example .env
# Add your GEMINI_API_KEY in .env (model defaults to gemini-3.5-flash-lite).
# Without a key, the app still runs using deterministic offline fallbacks.
```

### 2A. Run with Docker Compose (Recommended)
```powershell
docker compose up --build
```
- **Dashboard:** http://localhost:8501
- **FastAPI Health:** http://localhost:8000/api/health
- **Run tests inside Docker:** `docker compose exec api pytest -v`
- **Stop containers:** `docker compose down`

### 2B. Run Locally (One Command)
```powershell
python run.py
```
Starts FastAPI (`:8000`), waits for `/api/health`, launches Streamlit (`:8501`), and stops both cleanly on `Ctrl+C`.

### Useful Developer Commands
```powershell
pytest -v                 # Run all 42 tests
python -m src.data_gen    # Regenerate 300 synthetic txns + separate answer key
python -m src.rag         # Rebuild local Chroma clause index (all-MiniLM-L6-v2)
python -m eval.evaluate   # Run 300-transaction dispute & RAG evaluation
```

---

## Project Structure

```text
agent-payment-guard/
├── Dockerfile                  # Slim Python 3.12 image (CPU PyTorch + pre-built Chroma index)
├── docker-compose.yml          # Isolated `api` (with .env) + `ui` (no API keys)
├── .dockerignore
├── run.py                      # One-command local launcher (FastAPI + Streamlit)
├── .streamlit/config.toml      # Dark fintech theme, minimal toolbar
├── assets/                     # README screenshots
├── docs/                       # Three official RBI PDFs
├── data/                       # Synthetic runtime data (wallet, txns, audit log, complaints)
├── eval/
│   ├── answer_key.json         # Ground-truth labels (isolated from src/)
│   ├── evaluate.py             # 300-transaction evaluation harness
│   └── eval_report.json
├── src/
│   ├── api/main.py             # Thin FastAPI backend exposing existing modules
│   ├── agents/
│   │   ├── llm.py              # google-genai wrapper (20s HTTP timeout)
│   │   ├── shopping_agent.py   # LangGraph shopping flow -> MCP make_payment
│   │   └── dispute_agent.py    # LangGraph dispute flow -> RAG -> human approval -> MCP
│   ├── ui/
│   │   ├── app.py              # 5-page Streamlit dashboard calling FastAPI
│   │   ├── formatters.py       # Indian ₹ formatting & accessible status badges
│   │   └── styles.css          # Single custom dark fintech stylesheet
│   ├── config.py
│   ├── data_gen.py
│   ├── guard.py                # Deterministic PaymentGuard (zero LLM imports)
│   ├── store.py                # Guard-gated mock store
│   ├── mcp_server.py           # Official MCP SDK v2 server (stdio)
│   ├── mcp_client.py           # Batched stdio client with hard timeouts
│   └── rag.py                  # Clause-level chunker, Chroma index, date router
├── tests/                      # 42 pytest tests across every layer
├── .env.example
├── pyproject.toml
└── requirements.txt
```

---

## Demo Scenarios to Try

1. **Dashboard** — leave *Simulated date* on `2026-12-24` to inspect an over-limit 7-day rolling spend bar and daily breakdown; switch to `2027-07-15` for a clean ₹0 window.
2. **Chat** — click **Groceries — ₹500** (`Approved`), **Groceries — ₹1,500** (`Needs approval` with **Approve / Reject** buttons), **Groceries — ₹2,500** (`Blocked`: per-order limit), and **Electronics — ₹300** (`Blocked`: category).
3. **Disputes** — watch rules, deadlines, and citations switch automatically:
   - `TXN-0013` *(Failed, UPI)* → `rbi_failed_txn_tat_2019.pdf` (T+1 / T+5, ₹100/day)
   - `TXN-0125` *(Disputed, pre-2027)* → `rbi_conduct_directions_2025.pdf` (3 working days, Table 1)
   - `TXN-0155` *(Disputed, post-2027)* → `rbi_liability_2026_amendment.pdf` (5 calendar days, Section DA)
   - `TXN-0152` *(Duplicate debit)* → honestly reports **No rule found**
4. **Audit Log** — filter by decision status, search by ID/payee/reason, and export CSV.

---

## Limitations & Known Gaps

As an honest learning prototype, this project intentionally scopes out several production requirements:

1. **Synthetic data only (no real rails):** Balances, transactions, wallet debits, and filed complaints are fake local files. No bank API, PSP, Ombudsman portal, or Cyber Crime Helpline (1930) integration exists.
2. **No NPCI circulars loaded yet:** Only three RBI PDFs are indexed. UPI-specific NPCI procedural rules (e.g., UDIR dispute codes) are not present.
3. **No duplicate-charge rule in the corpus:** None of the three RBI PDFs contain a rule specifically covering duplicate charges / double debits. The system intentionally flags *"No rule found"* instead of hallucinating one.
4. **Single LLM model (no secondary LLM fallback):** Only `gemini-3.5-flash-lite` is configured. The Shopping Agent falls back to a regex parser **only when `GEMINI_API_KEY` is missing** (returns `PARSE_ERROR` if a live call fails). The Dispute Agent falls back to a grounded template when Gemini is missing, fails, or times out.
5. **File-based storage (no ACID DB / concurrency):** Runtime state lives in JSON/JSONL files rather than PostgreSQL with row-level locks, idempotency keys, and immutable audit tables.
6. **No authentication, RBAC, or multi-tenancy:** Designed for a single local demo user; production would require OAuth/SSO, signed approval tokens, and per-user ledgers.
7. **Clean synthetic evaluation data:** The `100%` offline eval reflects clean generated descriptions rather than noisy real-world bank narrations (typos, cryptic MCCs, partial refunds, or adversarial phrasing).
8. **PPI On-Us vs. Off-Us ambiguity:** The mock schema does not encode whether a PPI wallet transaction was *On-Us* (T+1 day) or *Off-Us* (underlying rail's TAT, e.g., T+5 for merchant UPI/card). A human reviewer checks this before approving the draft.
9. **Scoped indexing of the 2025 Directions:** Only Ch. I definitions and Ch. IV Sections C & D are indexed from the 161-page PDF to keep retrieval precise and noise-free.
10. **Operational hardening pending:** No CI/CD pipeline, OpenTelemetry tracing, API rate limiting, or automated adversarial prompt-injection test suite yet.

---

<div align="center">
<sub>Built as a hands-on fintech AI safety project — deterministic controls first, LLMs second, humans in the loop always.</sub>
</div>
