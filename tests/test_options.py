"""期权族的专属语义测试（跨族不变量在 test_family_conformance.py）。

覆盖：Black-Scholes 已知值、put-call parity、希腊字母恒等式、策略损益与盈亏平衡、
参数拒绝语义。
"""
from __future__ import annotations

import math

import pytest

from fd_quant.compute.base import ComputeError
from fd_quant.compute.options import (
    compute_option_greeks,
    compute_option_strategy_pnl,
    estimate_option_price,
)

A = "2026-06-30"
OPT = {"spot": 100.0, "strike": 100.0, "rate": 0.0, "vol": 0.2, "time_to_expiry": 1.0}


def test_black_scholes_known_value():
    # S=K=100, r=0, vol=0.2, T=1 → call = 100*(N(0.1)-N(-0.1)) ≈ 7.9656
    r = estimate_option_price(OPT, as_of=A)
    assert abs(r["call_price"] - 7.9656) < 1e-3
    assert abs(r["put_price"] - 7.9656) < 1e-3  # r=0 对称


def test_put_call_parity():
    r = estimate_option_price(OPT, as_of=A)
    S, K, T = 100.0, 100.0, 1.0
    lhs = r["call_price"] - r["put_price"]
    rhs = S - K * math.exp(-0.0 * T)
    assert abs(lhs - rhs) < 1e-9


def test_greeks_identities():
    g = compute_option_greeks(OPT, as_of=A)
    # r=q=0：call 与 put 的 gamma/vega 相等，delta_call - delta_put = 1
    assert abs(g["delta_call"] - g["delta_put"] - 1.0) < 1e-9
    assert g["gamma"] > 0 and g["vega"] > 0


def test_strategy_breakeven_and_extrema():
    # 牛市看涨价差：买 100 call@5，卖 110 call@2 → 净成本 3，盈亏平衡 103，最大盈利 7，最大亏损 -3
    r = compute_option_strategy_pnl(
        legs=[
            {"type": "call", "position": "long", "strike": 100.0, "premium": 5.0},
            {"type": "call", "position": "short", "strike": 110.0, "premium": 2.0},
        ],
        spot_points=[80.0, 90.0, 100.0, 103.0, 110.0, 120.0],
        as_of=A,
    )
    assert abs(r["max_loss"] - (-3.0)) < 1e-9
    assert abs(r["max_profit"] - 7.0) < 1e-9
    assert any(abs(b - 103.0) < 1e-6 for b in r["breakevens"]), r["breakevens"]


def test_exp_overflow_is_structured_compute_error_naming_field():
    """rate/yield 使 math.exp 溢出 → ComputeError 点名字段，而不是 OverflowError 崩溃。"""
    with pytest.raises(ComputeError, match="rate"):
        estimate_option_price({**OPT, "rate": -1e6, "time_to_expiry": 10.0}, as_of=A)
    with pytest.raises(ComputeError, match="rate"):
        compute_option_greeks({**OPT, "rate": -1e6, "time_to_expiry": 10.0}, as_of=A)
    with pytest.raises(ComputeError, match="yield"):
        estimate_option_price({**OPT, "yield": -1e6}, as_of=A)


def test_rejects_bad_input():
    with pytest.raises(ComputeError, match="vol"):
        estimate_option_price({**OPT, "vol": 0.0}, as_of=A)
    with pytest.raises(ComputeError, match="vol"):
        estimate_option_price({**OPT, "vol": -0.2}, as_of=A)
    with pytest.raises(ComputeError, match="spot_points"):
        compute_option_strategy_pnl(
            legs=[{"type": "call", "strike": 100.0, "premium": 5.0}],
            spot_points=[100.0, 90.0],
            as_of=A,
        )
