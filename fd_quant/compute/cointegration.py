"""协整/配对算子族：Engle-Granger 两步法（OLS 回归取残差 + ADF 残差平稳性检验）。

纯确定性、零外部依赖（仅 numpy；不引入 statsmodels/scipy）——ADF 回归与 t 统计量在本文件内实现。
序列型工具：dates + values_a + values_b（与 dates 等长），as_of 必填且拒绝 as_of 之后的数据点（点名首个越界日）。

临界值为**渐近 Engle-Granger**（两变量、含常数）经典值：1% -3.90 / 5% -3.34 / 10% -3.04。
判据：ADF t 统计量 < 5% 临界值 → 残差平稳 → 判协整。单侧左尾。
不接受/伪造结论：样本不足或数值不可解时返回 status=insufficient_data + 空统计，不抛未捕获异常。
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Optional

import numpy as np

from . import ToolSpec
from .base import (
    ComputeError,
    EvidenceBuilder,
    check_as_of,
    check_series,
    result_envelope,
)

GROUP = "cointegration_operators"
EG_CV = {"1%": -3.90, "5%": -3.34, "10%": -3.04}
EG_CV_5 = EG_CV["5%"]


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, resid


def _insufficient(a: str, s, b: EvidenceBuilder, n: int, reason: str) -> dict:
    b.add("n", n)
    return result_envelope("compute_cointegration", a, s, b, {
        "status": "insufficient_data", "reason": reason,
        "hedge_ratio": None, "intercept": None, "adf_stat": None,
        "critical_values": dict(EG_CV), "is_cointegrated_5pct": None,
        "n": n, "nobs_adf": None, "lags": None,
    })


def compute_cointegration(
    dates: Sequence[str],
    values_a: Sequence[Optional[float]],
    values_b: Sequence[Optional[float]],
    *,
    as_of: str,
    max_lag: int = 1,
) -> dict:
    """Engle-Granger 协整检验（两序列配对；补 stock-correlation 之外的真空白）。

    Input: dates (ISO 严格递增), values_a / values_b (与 dates 等长; null 行成对剔除),
      as_of (ISO 必填, 拒绝其后的数据点并点名首个越界日), max_lag (ADF 差分滞后数, 默认 1)。
    Returns: status(ok|insufficient_data), hedge_ratio (b: a 对 b 的 OLS 斜率), intercept,
      adf_stat (残差 ADF t 统计量; 越小越像协整), critical_values (渐近 EG 1/5/10%),
      is_cointegrated_5pct (adf_stat < -3.34), n / nobs_adf / lags, params, warmup。不取数、不联网。
    """
    a = check_as_of(as_of)
    if isinstance(max_lag, bool) or not isinstance(max_lag, int) or max_lag < 0:
        raise ComputeError(f"max_lag must be a non-negative int, got {max_lag!r}")
    sa = check_series(dates, values_a, as_of=a, name="values_a")
    sb = check_series(dates, values_b, as_of=a, name="values_b")
    ya = np.asarray(sa.values, dtype=np.float64)
    yb = np.asarray(sb.values, dtype=np.float64)
    keep = ~np.isnan(ya) & ~np.isnan(yb)
    y = ya[keep]
    x = yb[keep]
    n = int(len(y))
    b = EvidenceBuilder("compute_cointegration", a)
    if n < max_lag + 6 or n < 10:
        return _insufficient(a, sa, b, n, "too few paired observations after dropping nulls")

    # 步骤 1：y = alpha + beta*x + e（常数 + 斜率）
    Xlvl = np.column_stack([np.ones(n), x])
    beta, resid = _ols(y, Xlvl)
    intercept = float(beta[0])
    hedge = float(beta[1])

    # 步骤 2：Δe_t = gamma*e_{t-1} + sum_i delta_i*Δe_{t-i} + eps（无常数，EG 口径）
    de = np.diff(resid)
    level = resid[:-1]
    m = len(de)
    p = int(max_lag)
    start = p
    if m - start < 6:
        return _insufficient(a, sa, b, n, "too few differenced residuals for ADF")
    cols = [level[start:]]
    for i in range(1, p + 1):
        cols.append(de[start - i:m - i])
    Y = de[start:]
    Xadf = np.column_stack(cols)
    nrow, k = Xadf.shape
    dof = nrow - k
    if dof <= 0:
        return _insufficient(a, sa, b, n, "ADF design has no residual degrees of freedom")
    b2, resid2 = _ols(Y, Xadf)
    sigma2 = float(resid2 @ resid2) / dof
    try:
        xtx_inv = np.linalg.pinv(Xadf.T @ Xadf)
        se = math.sqrt(max(sigma2 * float(xtx_inv[0, 0]), 0.0))
    except Exception:
        se = 0.0
    gamma = float(b2[0])
    adf_stat = (gamma / se) if se > 0 else (math.copysign(1e9, gamma) if gamma != 0 else None)

    b.add("adf_stat", adf_stat)
    b.add("hedge_ratio", hedge)
    is_coint = None if adf_stat is None else bool(adf_stat < EG_CV_5)
    return result_envelope("compute_cointegration", a, sa, b, {
        "status": "ok",
        "hedge_ratio": hedge,
        "intercept": intercept,
        "adf_stat": adf_stat,
        "critical_values": dict(EG_CV),
        "is_cointegrated_5pct": is_coint,
        "n": n,
        "nobs_adf": int(nrow),
        "lags": p,
        "params": {"max_lag": p},
        "warmup": {"mode": "ols_adf"},
    })


TOOLS: list[ToolSpec] = [
    ToolSpec("compute_cointegration", GROUP, compute_cointegration),
]
