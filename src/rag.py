"""Clause-level, date-aware RAG over the three provided RBI PDFs.

Indexing scope (as approved):
- rbi_failed_txn_tat_2019.pdf: FULL document (pages 1-4), regime='failed_txn'.
- rbi_conduct_directions_2025.pdf: ONLY Ch. I definitions (pages 3-8, incl. footnote 1)
  and Ch. IV Sections C & D (pages 26-32, incl. Tables 1 & 2 and footnotes 6-11),
  regime='pre_2027'.
- rbi_liability_2026_amendment.pdf: FULL document (pages 1-14), regime='post_2027'.

Every chunk stores:
  source_file, page, issue_date, effective_date, clause_id, section, regime.
Embeddings: local sentence-transformers 'all-MiniLM-L6-v2' in Chroma.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import chromadb
import pymupdf
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

from src.config import (
    AMENDMENT_2026_PDF,
    AMENDMENT_EFFECTIVE_DATE,
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    CONDUCT_2025_PDF,
    EMBEDDING_MODEL_NAME,
    FAILED_TXN_PDF,
)

# Force offline loading when cached locally so indexing/tests never hang waiting for network.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


@dataclass(frozen=True)
class RuleChunk:
    """Single clause-level chunk extracted from an RBI PDF."""

    chunk_id: str
    text: str
    source_file: str
    page: int
    issue_date: str
    effective_date: str
    clause_id: str
    section: str
    regime: str  # 'failed_txn' | 'pre_2027' | 'post_2027'

    def metadata(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "page": int(self.page),
            "issue_date": self.issue_date,
            "effective_date": self.effective_date,
            "clause_id": self.clause_id,
            "section": self.section,
            "regime": self.regime,
        }


@dataclass(frozen=True)
class RetrievalResult:
    """Result returned by RuleRetriever.retrieve()."""

    found: bool
    regime_used: str
    applicable_doc: str | None
    message: str
    chunks: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LocalMiniLMEmbeddingFunction(EmbeddingFunction[Documents]):
    """Offline-friendly Chroma embedding function wrapping all-MiniLM-L6-v2."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        from sentence_transformers import SentenceTransformer

        try:
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:
            self._model = SentenceTransformer(model_name)

    def __call__(self, input: Documents) -> Embeddings:  # noqa: A002
        vectors = self._model.encode(list(input), normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    @staticmethod
    def name() -> str:
        return "local-all-MiniLM-L6-v2"

    def get_config(self) -> dict[str, Any]:
        return {"model_name": EMBEDDING_MODEL_NAME}


# ---------------------------------------------------------------------------
# PDF extraction & cleaning helpers
# ---------------------------------------------------------------------------

def _clean_text(text: str) -> str:
    """Normalize whitespace and strip RBI web-print chrome while keeping content intact."""
    text = text.replace("\ufffd", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove trailing RBI print header/footer noise
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            cleaned_lines.append("")
            continue
        if s.startswith("https://rbi.org.in/commonperson/"):
            continue
        if s.startswith("12/24/26,") and "Reserve Bank of India" in s:
            continue
        if s.startswith("© Reserve Bank of India"):
            continue
        cleaned_lines.append(line.rstrip())
    out = "\n".join(cleaned_lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def _split_by_pattern(
    text: str,
    pattern: str,
    *,
    prefix: str,
    default_id: str,
) -> list[tuple[str, str]]:
    """Split text at regex boundaries, keeping each header with its body."""
    matches = list(re.finditer(pattern, text, flags=re.MULTILINE))
    if not matches:
        return [(default_id, text.strip())] if text.strip() else []

    pieces: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if len(preamble) >= 40:
            pieces.append((default_id, preamble))

    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if not body:
            continue
        raw_id = m.group(1) if m.groups() else str(idx + 1)
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_id).strip("_")
        pieces.append((f"{prefix}{safe_id}", body))
    return pieces


def _make_chunks_from_pieces(
    pieces: list[tuple[str, str]],
    *,
    source_file: str,
    page: int,
    issue_date: str,
    effective_date: str,
    section: str,
    regime: str,
) -> list[RuleChunk]:
    chunks: list[RuleChunk] = []
    seen_ids: dict[str, int] = {}
    for clause_id, body in pieces:
        body = body.strip()
        if len(body) < 25:
            continue
        count = seen_ids.get(clause_id, 0) + 1
        seen_ids[clause_id] = count
        unique_cid = f"{source_file}::p{page}::{clause_id}" + (f"_{count}" if count > 1 else "")
        chunks.append(
            RuleChunk(
                chunk_id=unique_cid,
                text=body,
                source_file=source_file,
                page=page,
                issue_date=issue_date,
                effective_date=effective_date,
                clause_id=clause_id,
                section=section,
                regime=regime,
            )
        )
    return chunks


# ---------------------------------------------------------------------------
# Document-specific clause chunkers
# ---------------------------------------------------------------------------

def chunk_failed_txn_pdf(pdf_path: Path = FAILED_TXN_PDF) -> list[RuleChunk]:
    """Chunk rbi_failed_txn_tat_2019.pdf FULLY (pages 1-4) by clause / Annex row."""
    src = pdf_path.name
    issue_date = "2019-09-20"
    effective_date = "2019-10-15"
    regime = "failed_txn"
    chunks: list[RuleChunk] = []

    doc = pymupdf.open(pdf_path)
    try:
        # Page 1: Circular body (paragraphs 1-7)
        p1 = _clean_text(doc[0].get_text())
        pieces_p1 = _split_by_pattern(p1, r"^(\d+)\.\s+", prefix="para_", default_id="header")
        chunks.extend(
            _make_chunks_from_pieces(
                pieces_p1,
                source_file=src,
                page=1,
                issue_date=issue_date,
                effective_date=effective_date,
                section="Circular Body",
                regime=regime,
            )
        )

        # Page 2: General instructions + Annex item 1 (ATM)
        p2 = _clean_text(doc[1].get_text())
        annex_split = re.split(r"(?=^1\s+Automated Teller Machines)", p2, maxsplit=1, flags=re.MULTILINE)
        gen_part = annex_split[0].strip()
        gen_pieces = _split_by_pattern(gen_part, r"^(\d+)\.\s+", prefix="gen_instr_", default_id="annex_header")
        chunks.extend(
            _make_chunks_from_pieces(
                gen_pieces,
                source_file=src,
                page=2,
                issue_date=issue_date,
                effective_date=effective_date,
                section="Annex - General Instructions",
                regime=regime,
            )
        )
        if len(annex_split) > 1:
            chunks.extend(
                _make_chunks_from_pieces(
                    [("annex_sl_1_atm", annex_split[1].strip())],
                    source_file=src,
                    page=2,
                    issue_date=issue_date,
                    effective_date=effective_date,
                    section="Annex - Failed Txn TAT",
                    regime=regime,
                )
            )

        # Page 3: Annex payment-system rows (Card, IMPS, UPI, AePS, APBS, NACH, PPIs)
        p3 = _clean_text(doc[2].get_text())
        p4 = _clean_text(doc[3].get_text()) if len(doc) > 3 else ""
        # Append short continuation text of item 8b from top of page 4 so PPI wallet rule stays complete
        p4_cont = re.sub(r"\bTop\b\s*$", "", p4).strip()
        row_pattern = (
            r"^(?=(?:a\s+Card to card|b\s+Point of Sale|c\s+Card Not Present|"
            r"3\s+Immediate Payment|4\s+Unified Payments|5\s+Aadhaar Enabled|"
            r"6\s+Aadhaar Payment|7\s+National Automated|8\s+Prepaid Payment))"
        )
        raw_rows = [r.strip() for r in re.split(row_pattern, p3, flags=re.MULTILINE) if r.strip()]
        row_pieces: list[tuple[str, str]] = []
        for idx, body in enumerate(raw_rows):
            low = body.lower()
            if low.startswith("a card to card"):
                cid = "annex_sl_2a_card_to_card"
            elif low.startswith("b point of sale"):
                cid = "annex_sl_2b_pos"
            elif low.startswith("c card not present"):
                cid = "annex_sl_2c_cnp_ecommerce"
            elif low.startswith("3 immediate payment"):
                cid = "annex_sl_3_imps"
            elif low.startswith("4 unified payments"):
                cid = "annex_sl_4_upi"
            elif low.startswith("5 aadhaar enabled"):
                cid = "annex_sl_5_aeps"
            elif low.startswith("6 aadhaar payment"):
                cid = "annex_sl_6_apbs"
            elif low.startswith("7 national automated"):
                cid = "annex_sl_7_nach"
            elif low.startswith("8 prepaid payment"):
                cid = "annex_sl_8_ppi_wallets"
                if p4_cont:
                    body = f"{body}\n[Continued from p.4]: {p4_cont}"
            else:
                cid = f"annex_row_{idx + 1}"
            row_pieces.append((cid, body))

        chunks.extend(
            _make_chunks_from_pieces(
                row_pieces,
                source_file=src,
                page=3,
                issue_date=issue_date,
                effective_date=effective_date,
                section="Annex - Failed Txn TAT",
                regime=regime,
            )
        )

        # Also preserve page 4 explicitly so all 4 pages are indexed
        if p4_cont:
            chunks.extend(
                _make_chunks_from_pieces(
                    [("annex_sl_8b_continuation", p4_cont)],
                    source_file=src,
                    page=4,
                    issue_date=issue_date,
                    effective_date=effective_date,
                    section="Annex - Failed Txn TAT",
                    regime=regime,
                )
            )
    finally:
        doc.close()
    return chunks


def chunk_conduct_2025_pdf(pdf_path: Path = CONDUCT_2025_PDF) -> list[RuleChunk]:
    """Chunk ONLY Ch. I Definitions (pp. 3-8) and Ch. IV Sec. C & D (pp. 26-32).

    Includes footnotes 1, 6, 7, 8, 9, 10, 11 and Tables 1 & 2 completely.
    Excludes Section B tail on p.26 and Section E (para 77+) on p.32.
    """
    src = pdf_path.name
    issue_date = "2025-11-28"
    effective_date = "2025-11-28"
    regime = "pre_2027"
    chunks: list[RuleChunk] = []

    doc = pymupdf.open(pdf_path)
    try:
        # ---- Ch. I Definitions: pages 3..8 (0-indexed 2..7) ----
        for page_num in range(3, 9):
            txt = _clean_text(doc[page_num - 1].get_text())
            if page_num == 3:
                marker = txt.find("C. Definitions")
                if marker != -1:
                    txt = txt[marker:]
            pieces = _split_by_pattern(
                txt,
                r"^\((\d+[a-z]?)\)\s+",
                prefix="def_4_",
                default_id=f"ch1_def_p{page_num}",
            )
            chunks.extend(
                _make_chunks_from_pieces(
                    pieces,
                    source_file=src,
                    page=page_num,
                    issue_date=issue_date,
                    effective_date=effective_date,
                    section="Ch. I - Definitions",
                    regime=regime,
                )
            )

        # ---- Ch. IV Section C (Erroneous Debits): page 26 ----
        p26 = _clean_text(doc[25].get_text())
        sec_c_start = p26.find("C. Erroneous debits")
        if sec_c_start != -1:
            p26 = p26[sec_c_start:]
        pieces_c = _split_by_pattern(p26, r"^(6[23])\.\s+", prefix="para_", default_id="sec_c")
        chunks.extend(
            _make_chunks_from_pieces(
                pieces_c,
                source_file=src,
                page=26,
                issue_date=issue_date,
                effective_date=effective_date,
                section="Ch. IV - Sec. C (Erroneous Debits)",
                regime=regime,
            )
        )

        # ---- Ch. IV Section D (Unauthorised EBT Liability): pages 27..32 ----
        for page_num in range(27, 33):
            txt = _clean_text(doc[page_num - 1].get_text())
            if page_num == 32:
                # Stop strictly BEFORE Section E begins (exclude para 77+ and footnote 12)
                sec_e_idx = txt.find("E. Levy of Service Charges")
                if sec_e_idx != -1:
                    before_e = txt[:sec_e_idx].strip()
                    # Keep footnote 11 belonging to paragraph 76 (exclude footnote 12 belonging to para 77)
                    fn11_match = re.search(r"11\s+Substituted.*?(?=12\s+Substituted|$)", txt, flags=re.DOTALL)
                    if fn11_match:
                        before_e = f"{before_e}\n\n{fn11_match.group(0).strip()}"
                    txt = before_e

            pieces_d = _split_by_pattern(
                txt,
                r"^(6[4-9]|7[0-6])\.\s+",
                prefix="para_",
                default_id=f"sec_d_p{page_num}",
            )
            chunks.extend(
                _make_chunks_from_pieces(
                    pieces_d,
                    source_file=src,
                    page=page_num,
                    issue_date=issue_date,
                    effective_date=effective_date,
                    section="Ch. IV - Sec. D (Unauthorised EBT Liability)",
                    regime=regime,
                )
            )
    finally:
        doc.close()
    return chunks


def chunk_amendment_2026_pdf(pdf_path: Path = AMENDMENT_2026_PDF) -> list[RuleChunk]:
    """Chunk rbi_liability_2026_amendment.pdf FULLY (pages 1-14) by clause."""
    src = pdf_path.name
    issue_date = "2026-06-24"
    effective_date = AMENDMENT_EFFECTIVE_DATE.isoformat()  # 2027-01-01
    regime = "post_2027"
    chunks: list[RuleChunk] = []

    doc = pymupdf.open(pdf_path)
    try:
        for page_num in range(1, len(doc) + 1):
            txt = _clean_text(doc[page_num - 1].get_text())
            if page_num in (1, 2, 3):
                # Definitions & commencement clauses
                section = "Definitions & Commencement"
                # Split cleanly on explicit paragraph markers
                matches = list(
                    re.finditer(
                        r"^(?:[“\"]?(4\(\d+(?:\.\d+)?[A-Z]?\))|([234])\.\s|\((\d+)\)\s+In paragraph 4)",
                        txt,
                        flags=re.MULTILINE,
                    )
                )
                if not matches:
                    pieces = [(f"amend_p{page_num}", txt)]
                else:
                    pieces = []
                    if matches[0].start() > 0:
                        head = txt[: matches[0].start()].strip()
                        if head:
                            pieces.append((f"preamble_p{page_num}", head))
                    for idx, m in enumerate(matches):
                        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(txt)
                        body = txt[m.start() : end].strip()
                        raw_id = next((g for g in m.groups() if g), str(idx + 1))
                        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_id).strip("_")
                        pieces.append((f"clause_{safe_id}", body))
            elif page_num <= 11:
                section = "Section DA (Fraudulent EBT Rules)"
                pieces = _split_by_pattern(
                    txt,
                    r"^(76[A-V]|85)\.\s+",
                    prefix="para_",
                    default_id=f"sec_da_p{page_num}",
                )
                # Further split Illustration 1/2/3 on pages 9-10 for crisp retrieval
                refined: list[tuple[str, str]] = []
                for cid, body in pieces:
                    if "Illustration 1:" in body or "Illustration 3:" in body:
                        parts = _split_by_pattern(
                            body,
                            r"^(Illustration\s+[123]):",
                            prefix="",
                            default_id=cid,
                        )
                        refined.extend(parts)
                    else:
                        refined.append((cid, body))
                pieces = refined
            else:
                section = "Annex II (Claim Forms)"
                pieces = [(f"annex_ii_p{page_num}", txt)]

            chunks.extend(
                _make_chunks_from_pieces(
                    pieces,
                    source_file=src,
                    page=page_num,
                    issue_date=issue_date,
                    effective_date=effective_date,
                    section=section,
                    regime=regime,
                )
            )
    finally:
        doc.close()
    return chunks


def build_all_chunks() -> list[RuleChunk]:
    """Extract all approved clause chunks from the three RBI PDFs."""
    return (
        chunk_failed_txn_pdf()
        + chunk_conduct_2025_pdf()
        + chunk_amendment_2026_pdf()
    )


# ---------------------------------------------------------------------------
# Chroma indexing & date-aware retrieval
# ---------------------------------------------------------------------------

def _get_chroma_client(chroma_dir: Path = CHROMA_DIR) -> chromadb.ClientAPI:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def build_index(
    *,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    rebuild: bool = True,
) -> dict[str, Any]:
    """Build (or rebuild) the local Chroma index with all-MiniLM-L6-v2 embeddings."""
    client = _get_chroma_client(chroma_dir)
    ef = LocalMiniLMEmbeddingFunction()

    if rebuild:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )

    chunks = build_all_chunks()
    # Batch upsert for clean progress and memory safety
    batch_size = 64
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[c.metadata() for c in batch],
        )

    counts: dict[str, int] = {}
    for c in chunks:
        counts[c.source_file] = counts.get(c.source_file, 0) + 1

    return {
        "total_chunks": len(chunks),
        "by_file": counts,
        "chroma_dir": str(chroma_dir),
        "collection_name": collection_name,
    }


# Known explicit gaps in the provided three PDFs
_DUPLICATE_KEYWORDS = (
    "duplicate charge",
    "duplicate debit",
    "charged twice",
    "double debit",
    "double charge",
    "debited twice",
    "billed twice",
    "duplicate transaction",
)


class RuleRetriever:
    """Date-aware RAG retriever with strict citation metadata and 'not found' honesty."""

    def __init__(
        self,
        *,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = CHROMA_COLLECTION_NAME,
        max_cosine_distance: float = 0.66,
    ) -> None:
        self.chroma_dir = chroma_dir
        self.collection_name = collection_name
        self.max_cosine_distance = max_cosine_distance
        self._client = _get_chroma_client(chroma_dir)
        self._ef = LocalMiniLMEmbeddingFunction()
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self._collection.count()

    @staticmethod
    def select_regime(txn_date: str | date, issue_type: str) -> tuple[str, str | None]:
        """Choose regulatory regime and PDF strictly by issue type and transaction date."""
        it = issue_type.strip().lower()
        if it in {"failed", "failed_debited", "debited_not_credited", "tat"}:
            return "failed_txn", FAILED_TXN_PDF.name
        if it in {"duplicate", "duplicate_charge", "double_debit"}:
            return "no_rule_in_docs", None

        d = date.fromisoformat(txn_date[:10]) if isinstance(txn_date, str) else txn_date
        if d >= AMENDMENT_EFFECTIVE_DATE:
            return "post_2027", AMENDMENT_2026_PDF.name
        return "pre_2027", CONDUCT_2025_PDF.name

    def retrieve(
        self,
        query: str,
        *,
        txn_date: str | date,
        issue_type: str = "fraud",
        top_k: int = 5,
    ) -> RetrievalResult:
        """Retrieve clause chunks filtered by regulatory regime, with strict 'not found' handling."""
        q_low = query.lower()
        regime, expected_doc = self.select_regime(txn_date, issue_type)

        # Explicit honesty check for duplicate charges (absent from all 3 PDFs)
        if regime == "no_rule_in_docs" or any(kw in q_low for kw in _DUPLICATE_KEYWORDS):
            return RetrievalResult(
                found=False,
                regime_used="no_rule_in_docs",
                applicable_doc=None,
                message=(
                    "No specific rule about duplicate charges / double debits was found "
                    "in the three provided RBI PDFs. Only failed transactions "
                    "(rbi_failed_txn_tat_2019.pdf) and unauthorised/fraudulent electronic "
                    "banking transactions (pre-2027 vs. post-2027 Directions) are covered."
                ),
                chunks=[],
            )

        if self._collection.count() == 0:
            return RetrievalResult(
                found=False,
                regime_used=regime,
                applicable_doc=expected_doc,
                message="Chroma index is empty. Run `python -m src.rag` first to build the index.",
                chunks=[],
            )

        raw = self._collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"regime": regime},
            include=["documents", "metadatas", "distances"],
        )

        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        # Light keyword re-ranking for failed payment rails so e.g. UPI ranks #1 over Card CNP.
        rail_keywords = {
            "upi": ("unified payments interface", "upi"),
            "imps": ("immediate payment system", "imps"),
            "atm": ("automated teller machines", "atm"),
            "ppi": ("prepaid payment instruments", "ppi"),
            "nach": ("national automated clearing house", "nach"),
            "aeps": ("aadhaar enabled payment system", "aeps"),
            "apbs": ("aadhaar payment bridge system", "apbs"),
            "card_cnp": ("card not present", "cnp"),
            "card_pos": ("point of sale", "pos"),
        }
        mentioned_rails = [
            terms for key, terms in rail_keywords.items() if key in q_low or any(t in q_low for t in terms)
        ]

        hits: list[dict[str, Any]] = []
        for doc_text, meta, dist in zip(docs, metas, dists):
            if dist is not None and dist <= self.max_cosine_distance:
                rank_score = float(dist)
                if regime == "failed_txn" and mentioned_rails:
                    doc_low = doc_text.lower()
                    if any(term in doc_low for terms in mentioned_rails for term in terms):
                        rank_score -= 0.08
                hits.append(
                    {
                        "text": doc_text,
                        "source_file": meta["source_file"],
                        "page": meta["page"],
                        "issue_date": meta["issue_date"],
                        "effective_date": meta["effective_date"],
                        "clause_id": meta["clause_id"],
                        "section": meta["section"],
                        "regime": meta["regime"],
                        "distance": round(float(dist), 4),
                        "_rank_score": rank_score,
                    }
                )

        hits.sort(key=lambda h: h["_rank_score"])
        for h in hits:
            h.pop("_rank_score", None)

        if not hits:
            return RetrievalResult(
                found=False,
                regime_used=regime,
                applicable_doc=expected_doc,
                message=(
                    f"No relevant rule found in {expected_doc} for this query "
                    f"(no chunk met relevance threshold <= {self.max_cosine_distance})."
                ),
                chunks=[],
            )

        return RetrievalResult(
            found=True,
            regime_used=regime,
            applicable_doc=expected_doc,
            message=f"Found {len(hits)} relevant clause(s) from {expected_doc} (regime: {regime}).",
            chunks=hits,
        )


if __name__ == "__main__":
    summary = build_index(rebuild=True)
    print(f"Indexed {summary['total_chunks']} clause chunks into {summary['chroma_dir']}:")
    for fname, cnt in summary["by_file"].items():
        print(f"  - {fname}: {cnt} chunks")
