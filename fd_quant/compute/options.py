"""期权算子族：欧式期权定价与希腊字母（Black-Scholes）+ 策略在给定标的价格网格上的损益。

纯确定性、标量快照输入（不取数、不联网、不读库）。三个工具都接受映射/序列输入，
故是**快照型**工具：`result_envelope` 里 `series=None`，`input_start/end/length` 为 null；
`as_of` 仍必填且是第一个校验动作。

单位纪律（不做任何换算，调用方统一）：
- `spot` / `strike` / `premium` 同为"货币/股"；`contracts` 为张数（默认 1）。
- `rate` / `vol` / `time_to_expiry` 为小数或年（`vol=0.2` 即 20%，`time_to_expiry=1.0` 即 1 年）。
- 希腊字母：`vega` 按波动率 +1.00（100%）计，`theta` 按年计，`rho` 按利率 +1.00 计。

拒绝而非编造：缺键、非有限数、非正值一律抛 `ComputeError` 并点名该字段。
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from . import ToolSpec
from .base import (
    ComputeError,
    EvidenceBuilder,
    check_as_of,
    check_finite,
    result_envelope,
)

GROUP = "options_operators"
_SQRT2 = math.sqrt(2.0)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _discount(exponent: float, field: str) -> float:
    """连续复利折现因子 exp(exponent)：溢出转 ComputeError 点名字段，而非未捕获崩溃。"""
    try:
        return math.exp(exponent)
    except OverflowError:
        raise ComputeError(
            f"option[{field}] is out of range: exp({exponent:g}) overflows float64"
        ) from None


def _get_option(option: Any) -> tuple[float, float, float, float, float, float]:
    """校验并取出 (spot, strike, rate, vol, time_to_expiry, yield)。"""
    if not isinstance(option, Mapping):
        raise ComputeError(
            "option must be a mapping with keys spot/strike/rate/vol/time_to_expiry"
        )
    for k in ("spot", "strike", "rate", "vol", "time_to_expiry"):
        if k not in option:
            raise ComputeError(f"option missing required key {k!r}")
    spot = check_finite(option["spot"], name="option[spot]")
    strike = check_finite(option["strike"], name="option[strike]")
    rate = check_finite(option["rate"], name="option[rate]")
    vol = check_finite(option["vol"], name="option[vol]")
    t = check_finite(option["time_to_expiry"], name="option[time_to_expiry]")
    q = option.get("yield", 0.0)
    q = 0.0 if q is None else check_finite(q, name="option[yield]")
    if spot <= 0:
        raise ComputeError("option[spot] must be > 0")
    if strike <= 0:
        raise ComputeError("option[strike] must be > 0")
    if vol <= 0:
        raise ComputeError("option[vol] must be > 0 (e.g. 0.2 = 20%)")
    if t <= 0:
        raise ComputeError("option[time_to_expiry] must be > 0 (years)")
    return spot, strike, rate, vol, t, q


def _d1_d2(S: float, K: float, r: float, q: float, vol: float, t: float) -> tuple[float, float]:
    v = vol * math.sqrt(t)
    d1 = (math.log(S / K) + (r - q + 0.5 * vol * vol) * t) / v
    return d1, d1 - v


def estimate_option_price(option: Mapping[str, float], *, as_of: str) -> dict:
    """欧式期权 Black-Scholes 定价（含连续股息率）。

    Input: option (mapping，必含 spot / strike / rate / vol / time_to_expiry，可含 yield 默认 0；
      spot>0、strike>0、vol>0、time_to_expiry>0 年；rate/vol/yield 为小数), as_of (ISO 日期，必填，第一个被校验)。
    Returns: call_price / put_price (货币/股) + d1 / d2。无 warmup（本工具无序列轴）。
    定价为闭式解，同输入逐位一致；不取数、不联网。金额单位与 spot/strike 一致。
    """
    a = check_as_of(as_of)
    S, K, r, vol, t, q = _get_option(option)
    d1, d2 = _d1_d2(S, K, r, q, vol, t)
    disc_q = _discount(-q * t, "yield")
    disc_r = _discount(-r * t, "rate")
    call = S * disc_q * _norm_cdf(d1) - K * disc_r * _norm_cdf(d2)
    put = K * disc_r * _norm_cdf(-d2) - S * disc_q * _norm_cdf(-d1)
    b = EvidenceBuilder("estimate_option_price", a)
    b.add("call_price", call, unit="ccy_per_share")
    b.add("put_price", put, unit="ccy_per_share")
    b.add("d1", d1)
    b.add("d2", d2)
    return result_envelope("estimate_option_price", a, None, b, {
        "call_price": call, "put_price": put, "d1": d1, "d2": d2,
    })


def compute_option_greeks(option: Mapping[str, float], *, as_of: str) -> dict:
    """欧式期权希腊字母（Black-Scholes，连续股息率）。

    Input: option 同 estimate_option_price（spot / strike / rate / vol / time_to_expiry，可含 yield）。
      as_of (ISO 日期，必填，第一个被校验)。
    Returns: delta_call / delta_put (无量纲)，gamma (每单位标的)，vega (波动率 +1.00 计)，
      theta_call / theta_put (每年计)，rho_call / rho_put (利率 +1.00 计)。无 warmup。
      闭式解，同输入逐位一致；不取数、不联网。
    """
    a = check_as_of(as_of)
    S, K, r, vol, t, q = _get_option(option)
    d1, d2 = _d1_d2(S, K, r, q, vol, t)
    disc_q = _discount(-q * t, "yield")
    disc_r = _discount(-r * t, "rate")
    pdf = _norm_pdf(d1)
    delta_call = disc_q * _norm_cdf(d1)
    delta_put = -disc_q * _norm_cdf(-d1)
    gamma = disc_q * pdf / (S * vol * math.sqrt(t))
    vega = S * disc_q * pdf * math.sqrt(t)
    theta_call = (
        -S * disc_q * pdf * vol / (2.0 * math.sqrt(t))
        - r * K * disc_r * _norm_cdf(d2)
        + q * S * disc_q * _norm_cdf(d1)
    )
    theta_put = (
        -S * disc_q * pdf * vol / (2.0 * math.sqrt(t))
        + r * K * disc_r * _norm_cdf(-d2)
        - q * S * disc_q * _norm_cdf(-d1)
    )
    rho_call = K * t * disc_r * _norm_cdf(d2)
    rho_put = -K * t * disc_r * _norm_cdf(-d2)
    b = EvidenceBuilder("compute_option_greeks", a)
    for lbl, val in (("delta_call", delta_call), ("delta_put", delta_put),
                      ("gamma", gamma), ("vega", vega),
                      ("theta_call", theta_call), ("theta_put", theta_put),
                      ("rho_call", rho_call), ("rho_put", rho_put)):
        b.add(lbl, val)
    return result_envelope("compute_option_greeks", a, None, b, {
        "delta_call": delta_call, "delta_put": delta_put, "gamma": gamma, "vega": vega,
        "theta_call": theta_call, "theta_put": theta_put,
        "rho_call": rho_call, "rho_put": rho_put,
    })


def _leg(leg: Any, i: int) -> tuple[str, int, float, float, float]:
    """校验一条腿 → (type, sign, strike, premium, contracts)。"""
    if not isinstance(leg, Mapping):
        raise ComputeError(f"legs[{i}] must be a mapping")
    typ = leg.get("type")
    if typ not in ("call", "put"):
        raise ComputeError(f"legs[{i}].type must be 'call' or 'put', got {typ!r}")
    pos = leg.get("position", "long")
    if pos not in ("long", "short"):
        raise ComputeError(f"legs[{i}].position must be 'long' or 'short', got {pos!r}")
    if "strike" not in leg:
        raise ComputeError(f"legs[{i}] missing strike")
    if "premium" not in leg:
        raise ComputeError(f"legs[{i}] missing premium")
    strike = check_finite(leg["strike"], name=f"legs[{i}].strike")
    premium = check_finite(leg["premium"], name=f"legs[{i}].premium")
    contracts = leg.get("contracts", 1.0)
    contracts = check_finite(contracts, name=f"legs[{i}].contracts")
    if strike <= 0:
        raise ComputeError(f"legs[{i}].strike must be > 0")
    if premium < 0:
        raise ComputeError(f"legs[{i}].premium must be >= 0")
    if contracts <= 0:
        raise ComputeError(f"legs[{i}].contracts must be > 0")
    sign = 1 if pos == "long" else -1
    return typ, sign, strike, premium, contracts


def compute_option_strategy_pnl(
    legs: Sequence[Mapping[str, float]],
    spot_points: Sequence[float],
    *,
    as_of: str,
) -> dict:
    """期权策略在给定标的价网格上的到期损益、盈亏平衡与最大盈亏。

    Input: legs (非空序列，每条 mapping: type='call'|'put'、position='long'|'short'、
      strike、premium，可含 contracts 默认 1), spot_points (非空、严格递增的标的价格网格，
      货币/股), as_of (ISO 日期，必填，第一个被校验)。
    Returns: payoff (与 spot_points 对齐的到期损益序列，货币/股×张数)、breakevens (损益穿过 0 的
      价格，线性插值)、max_profit / max_loss (**在给定 spot_points 网格上**，非解析极值)。
      无 warmup。损益恒可 JSON 序列化；不取数、不联网。
    """
    a = check_as_of(as_of)
    if isinstance(legs, (str, bytes)) or not isinstance(legs, Sequence) or not legs:
        raise ComputeError("legs must be a non-empty sequence")
    if isinstance(spot_points, (str, bytes)) or not isinstance(spot_points, Sequence) or not spot_points:
        raise ComputeError("spot_points must be a non-empty sequence")
    parsed = [_leg(l, i) for i, l in enumerate(legs)]
    pts = [check_finite(p, name=f"spot_points[{i}]") for i, p in enumerate(spot_points)]
    if any(p <= 0 for p in pts):
        raise ComputeError("spot_points must all be > 0")
    if any(pts[i + 1] <= pts[i] for i in range(len(pts) - 1)):
        raise ComputeError("spot_points must be strictly increasing")

    def payoff(S: float) -> float:
        total = 0.0
        for typ, sign, strike, premium, contracts in parsed:
            intrinsic = max(S - strike, 0.0) if typ == "call" else max(strike - S, 0.0)
            total += sign * contracts * (intrinsic - premium)
        return total

    seq = [payoff(p) for p in pts]
    breakevens: list[float] = []
    for i in range(len(pts) - 1):
        y0, y1 = seq[i], seq[i + 1]
        if y0 == 0.0:
            breakevens.append(pts[i])
        elif y0 * y1 < 0.0:
            # 线性插值到本段内零点
            breakevens.append(pts[i] + (pts[i + 1] - pts[i]) * (y0 / (y0 - y1)))
    if seq and seq[-1] == 0.0:
        breakevens.append(pts[-1])
    max_profit = max(seq)
    max_loss = min(seq)
    b = EvidenceBuilder("compute_option_strategy_pnl", a)
    b.add("max_profit", max_profit, unit="ccy_per_share_x_contract")
    b.add("max_loss", max_loss, unit="ccy_per_share_x_contract")
    b.add("breakevens", breakevens)
    return result_envelope("compute_option_strategy_pnl", a, None, b, {
        "payoff": seq,
        "breakevens": breakevens,
        "max_profit": max_profit,
        "max_loss": max_loss,
        "spot_points": pts,
    })


#: 族内快照型工具的合法调用样例（跨族 conformance gate 用它自动覆盖）。
SAMPLES: dict[str, dict] = {
    "estimate_option_price": {
        "option": {"spot": 100.0, "strike": 100.0, "rate": 0.02, "vol": 0.2, "time_to_expiry": 1.0},
        "as_of": "2026-06-30",
    },
    "compute_option_greeks": {
        "option": {"spot": 100.0, "strike": 100.0, "rate": 0.02, "vol": 0.2, "time_to_expiry": 1.0},
        "as_of": "2026-06-30",
    },
    "compute_option_strategy_pnl": {
        "legs": [
            {"type": "call", "position": "long", "strike": 100.0, "premium": 5.0},
            {"type": "call", "position": "short", "strike": 110.0, "premium": 2.0},
        ],
        "spot_points": [80.0, 90.0, 100.0, 110.0, 120.0, 130.0],
        "as_of": "2026-06-30",
    },
}

TOOLS: list[ToolSpec] = [
    ToolSpec("estimate_option_price", GROUP, estimate_option_price),
    ToolSpec("compute_option_greeks", GROUP, compute_option_greeks),
    ToolSpec("compute_option_strategy_pnl", GROUP, compute_option_strategy_pnl),
]
