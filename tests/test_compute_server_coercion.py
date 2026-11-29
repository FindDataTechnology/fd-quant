"""The MCP boundary coerces numeric strings instead of rejecting them.

Measured 2026-11-30 in a live session: `check_observation_sufficiency`
received `required_observations: "120"` and the core validator refused it
("must be a non-negative integer, got '120'"). The core contract stays
strict for direct Python callers; the transport boundary is where JSON
numbers-as-strings get normalized, by typing the parameter as `int`.
"""

from __future__ import annotations

import asyncio

import pytest

fastmcp = pytest.importorskip("fastmcp")

from fastmcp import Client  # noqa: E402

from fd_quant.compute.server import build_server  # noqa: E402


def _call(arguments: dict) -> dict:
    import json

    async def run():
        async with Client(build_server()) as client:
            result = await client.call_tool("check_observation_sufficiency", arguments)
            return json.loads(result.content[0].text)

    return asyncio.run(run())


def _args(required):
    return {
        "dates": ["2026-01-01", "2026-01-02"],
        "values": [1.0, 2.0],
        "as_of": "2026-01-02",
        "required_observations": required,
    }


def test_numeric_string_is_coerced_at_the_mcp_boundary():
    out = _call(_args("2"))
    assert out["sufficient"] is True
    assert out["required_observations"] == 2


def test_core_validator_stays_strict_for_direct_callers():
    from fd_quant.compute.validation import ComputeError, check_observation_sufficiency

    with pytest.raises(ComputeError):
        check_observation_sufficiency(
            _args("2")["dates"], _args("2")["as_of"], _args("2")["values"], "2"
        )
