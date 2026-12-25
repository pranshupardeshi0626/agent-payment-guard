"""Thin synchronous client helper for calling the Mock MCP Server over stdio."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters, stdio_client

from src.config import PROJECT_ROOT

MCP_TIMEOUT_SECONDS = 25.0


def _extract_payload(call_result: Any) -> Any:
    """Parse JSON text from an MCP CallToolResult."""
    if not getattr(call_result, "content", None):
        return None
    first = call_result.content[0]
    text = getattr(first, "text", None)
    if text is None:
        return first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


async def _call_tool_async(tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        cwd=str(PROJECT_ROOT),
    )
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        async with stdio_client(params, errlog=devnull) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments or {})
                return _extract_payload(result)


async def _list_tools_async() -> list[str]:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        cwd=str(PROJECT_ROOT),
    )
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        async with stdio_client(params, errlog=devnull) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                return [t.name for t in tools.tools]


async def _call_tools_batch_async(
    calls: list[tuple[str, dict[str, Any]]],
) -> list[Any]:
    """Run multiple MCP tool calls inside ONE stdio session (avoids repeated startup)."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server"],
        cwd=str(PROJECT_ROOT),
    )
    results: list[Any] = []
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        async with stdio_client(params, errlog=devnull) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                for tool_name, arguments in calls:
                    res = await session.call_tool(tool_name, arguments or {})
                    results.append(_extract_payload(res))
    return results


def call_mcp_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Call an MCP tool synchronously over stdio with a hard timeout."""
    return asyncio.run(
        asyncio.wait_for(_call_tool_async(tool_name, arguments), timeout=MCP_TIMEOUT_SECONDS)
    )


def call_mcp_tools_batch(calls: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    """Run several MCP tool calls in a single stdio MCP session with a hard timeout."""
    return asyncio.run(
        asyncio.wait_for(_call_tools_batch_async(calls), timeout=MCP_TIMEOUT_SECONDS)
    )


def list_mcp_tools() -> list[str]:
    """List tool names exposed by the MCP server."""
    return asyncio.run(asyncio.wait_for(_list_tools_async(), timeout=MCP_TIMEOUT_SECONDS))
