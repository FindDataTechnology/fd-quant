"""No inferred output schema on the compute tools.

2026-11-30: the deployed FastMCP (4.2.6) inferred a strict outputSchema from
the tools' `-> dict` returns and typed optional payload keys as
`"type": "null"`. Platform sessions then rejected every call with
"Structured content does not match the tool's output schema"
(summarize_information_ratio, document_regime_defaults). The tools return
free-shaped payloads, so the schema must not be advertised at all.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("fastmcp")

from fastmcp import Client  # noqa: E402

from fd_quant.compute.server import build_server as build_compute_server  # noqa: E402
from fd_quant.server import build_server as build_top_server  # noqa: E402


def _schemas(build_server) -> dict[str, object]:
    async def run():
        async with Client(build_server()) as client:
            tools = await client.list_tools()
            return {
                t.name: (getattr(t, "output_schema", None) or getattr(t, "outputSchema", None))
                for t in tools
            }

    return asyncio.run(run())


def _null_only_paths(schema, prefix=""):
    """属性 schema 恰好是 {"type":"null"} 的路径——样本没见过值，却被写成硬约束。"""
    out = []
    if isinstance(schema, dict):
        if schema.get("type") == "null":
            out.append(prefix or "<root>")
        for key, value in schema.get("properties", {}).items():
            out.extend(_null_only_paths(value, f"{prefix}.{key}" if prefix else key))
        if isinstance(schema.get("items"), dict):
            out.extend(_null_only_paths(schema["items"], prefix + "[]"))
    return out


def test_no_property_is_declared_null_only():
    # 2026-11-30：生成器按样本取并集，样本里没出现过的可选键被写成
    # {"type":"null"}，平台客户端据此拒绝合法返回。schema 仍要"有声明"，
    # 但不得把"没见过"固化成"只允许 null"。
    for builder in (build_compute_server, build_top_server):
        for name, schema in _schemas(builder).items():
            assert schema is not None, f"{builder.__module__}:{name} advertises no schema"
            bad = _null_only_paths(schema)
            assert not bad, f"{builder.__module__}:{name} declares null-only properties: {bad}"


def test_information_ratio_runs_through_the_mcp_boundary():
    async def run():
        async with Client(build_top_server()) as client:
            return await client.call_tool(
                "summarize_information_ratio",
                {
                    "dates": ["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"],
                    "values": [1.0, 1.01, 1.02, 1.015, 1.03],
                    "benchmark": [100.0, 100.5, 101.0, 100.8, 101.2],
                    "as_of": "2026-11-06",
                },
            )

    result = asyncio.run(run())
    assert result.content
