"""Valuation tool surface coerces numeric strings at the MCP boundary.

Same contract as `test_compute_server_coercion.py`: a live session sent
`growth_rate: "0.05"` / `n_simulations: "10000"` and the core validator
(correctly) refused strings, so the DCF/DDM/Monte-Carlo legs never ran.
Typing the MCP-facing scalar parameters as `float`/`int` lets the transport
layer normalize numeric text while direct Python callers keep the strict core
contract.
"""

from __future__ import annotations

import asyncio
import json

import pytest

fastmcp = pytest.importorskip("fastmcp")

from fastmcp import Client  # noqa: E402

from fd_quant.compute.server import build_server  # noqa: E402


def _call(name: str, arguments: dict) -> dict:
    async def run():
        async with Client(build_server()) as client:
            result = await client.call_tool(name, arguments)
            return json.loads(result.content[0].text)

    return asyncio.run(run())


def test_estimate_ddm_coerces_numeric_strings():
    out = _call(
        "estimate_ddm",
        {
            "dividend_per_share": "27.49",
            "as_of": "2026-11-27",
            "growth_rate": "0.05",
            "required_return": "0.095",
        },
    )
    assert out["growth_rate"] == pytest.approx(0.05)
    assert out["value_per_share"] > 0


def test_estimate_monte_carlo_coerces_numeric_strings():
    out = _call(
        "estimate_monte_carlo",
        {
            "base_value": "839.69",
            "as_of": "2026-11-27",
            "growth_mean": "0.05",
            "growth_std": "0.15",
            "discount_rate": "0.095",
            "n_simulations": "1000",
            "seed": "42",
            "horizon": "5",
        },
    )
    assert out["n_simulations"] == 1000
    assert out["horizon"] == 5


def test_estimate_dcf_coerces_numeric_strings():
    out = _call(
        "estimate_dcf",
        {
            "free_cash_flows": [100, 110, 120, 130, 140],
            "as_of": "2026-11-27",
            "discount_rate": "0.09",
            "terminal_growth": "0.03",
            "shares_outstanding": "1000",
            "net_debt": "500",
        },
    )
    assert out["discount_rate"] == pytest.approx(0.09)
