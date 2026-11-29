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


GENERIC = {"type": "object", "additionalProperties": True}


def test_tools_advertise_only_the_permissive_shell():
    # 逐键 schema 由样本推断，样本里没出现过的类型会被写成 null，平台客户端
    # 据此拒绝合法返回。广告宽松壳既保留"已声明"，又不把"没见过"当"不允许"。
    for builder in (build_compute_server, build_top_server):
        schemas = _schemas(builder)
        offenders = {name: schema for name, schema in schemas.items() if schema != GENERIC}
        assert not offenders, (
            f"{builder.__module__}: tools advertise a stricter schema than the shell: {sorted(offenders)}"
        )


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
