"""Mock MCP Server built with the official MCP Python SDK (v2 MCPServer).

All money, accounts, and transactions are fake local data.
SECURITY INVARIANT: There is NO unguarded payment or raw-debit tool exposed.
`make_payment` always executes inside `MockPaymentStore.make_payment`, which
evaluates the deterministic PaymentGuard before any wallet balance change.
"""

from __future__ import annotations

import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from src.store import MockPaymentStore


def create_server(store: MockPaymentStore | None = None) -> MCPServer:
    """Create and register tools on the Agent Payment Guard MCP server."""
    active_store = store or MockPaymentStore()
    server = MCPServer(
        name="agent-payment-guard",
        instructions=(
            "Mock payment server for learning only. All funds are fake. "
            "Every payment is checked by a deterministic PaymentGuard. "
            "Blocked payments can never be bypassed. Complaints require explicit user approval."
        ),
    )

    @server.tool()
    def get_wallet_balance(as_of_date: str | None = None) -> str:
        """Get the fake wallet balance (INR) and rolling 7-day spend."""
        result = active_store.get_wallet_balance(as_of_date=as_of_date)
        return json.dumps(result)

    @server.tool()
    def make_payment(
        amount: float,
        payee: str,
        category: str,
        date: str | None = None,
        urgent: bool = False,
        known_payee: bool | None = None,
        channel: str = "UPI",
        description: str = "",
        user_approved: bool = False,
    ) -> str:
        """Attempt a fake payment through the mandatory deterministic PaymentGuard.

        Returns JSON with status in: PAID, ASK_USER, BLOCKED, INSUFFICIENT_FUNDS.
        BLOCKED decisions can never be overridden, even when user_approved=True.
        """
        result = active_store.make_payment(
            amount=amount,
            payee=payee,
            category=category,
            txn_date=date,
            urgent=urgent,
            known_payee=known_payee,
            channel=channel,
            description=description,
            user_approved=user_approved,
        )
        return json.dumps(result)

    @server.tool()
    def get_transaction_history(
        limit: int = 25,
        status: str | None = None,
        category: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        txn_id: str | None = None,
    ) -> str:
        """Read synthetic transaction history with optional filters."""
        rows = active_store.get_transaction_history(
            limit=limit,
            status=status,
            category=category,
            date_from=date_from,
            date_to=date_to,
            txn_id=txn_id,
        )
        return json.dumps(rows)

    @server.tool()
    def get_audit_log(limit: int = 50) -> str:
        """Read the append-only PaymentGuard audit log (read-only)."""
        rows = active_store.get_audit_log(limit=limit)
        return json.dumps(rows)

    @server.tool()
    def file_complaint(
        transaction_id: str,
        issue_summary: str,
        draft_text: str,
        citations: list[dict[str, Any]],
        user_approved: bool = False,
    ) -> str:
        """File a mock dispute complaint ONLY after explicit user approval."""
        result = active_store.file_complaint(
            transaction_id=transaction_id,
            issue_summary=issue_summary,
            draft_text=draft_text,
            citations=citations,
            user_approved=user_approved,
        )
        return json.dumps(result)

    return server


mcp_server = create_server()


if __name__ == "__main__":
    mcp_server.run(transport="stdio")
