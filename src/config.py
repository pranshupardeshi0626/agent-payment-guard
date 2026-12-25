"""Central configuration for Agent Payment Guard.

All money, accounts, and transactions are synthetic (fake).
Never connect this project to a real bank or payment service.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Directories
DOCS_DIR = PROJECT_ROOT / "docs"
DATA_DIR = PROJECT_ROOT / "data"
EVAL_DIR = PROJECT_ROOT / "eval"
CHROMA_DIR = DATA_DIR / "chroma_db"

# Runtime data files (safe for MCP / agents via approved tools)
TRANSACTIONS_FILE = DATA_DIR / "transactions.json"
WALLET_FILE = DATA_DIR / "wallet.json"
AUDIT_LOG_FILE = DATA_DIR / "audit_log.jsonl"
COMPLAINTS_FILE = DATA_DIR / "complaints.jsonl"

# Ground-truth file (NEVER imported or read by agents or MCP server)
ANSWER_KEY_FILE = EVAL_DIR / "answer_key.json"

# Source PDFs
FAILED_TXN_PDF = DOCS_DIR / "rbi_failed_txn_tat_2019.pdf"
CONDUCT_2025_PDF = DOCS_DIR / "rbi_conduct_directions_2025.pdf"
AMENDMENT_2026_PDF = DOCS_DIR / "rbi_liability_2026_amendment.pdf"

# Regulatory cutover date for fraud / unauthorised EBT rules
AMENDMENT_EFFECTIVE_DATE = date(2027, 1, 1)

# Payment Guard deterministic spending rules (in INR)
ALLOWED_CATEGORIES = frozenset({"groceries"})
ASK_THRESHOLD_INR = 1000.0
ORDER_BLOCK_LIMIT_INR = 2000.0
WEEKLY_BLOCK_LIMIT_INR = 5000.0
WEEKLY_WINDOW_DAYS = 7

# Default fake wallet starting balance (INR)
INITIAL_WALLET_BALANCE_INR = 15000.0

# Known trusted grocery payees for the mock environment
KNOWN_PAYEES = frozenset(
    {
        "FreshBasket Groceries",
        "GreenLeaf Mart",
        "DailyKirana Store",
        "MetroSabzi Co",
        "LocalPantry Express",
        "OrganicHarvest Hub",
    }
)

# Gemini configuration (used only for LLM agents, never inside Payment Guard)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Local embeddings model for Chroma
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME = "rbi_payment_rules"
