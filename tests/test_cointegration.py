"""协整族语义测试（跨族不变量在 test_family_conformance.py）。"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from fd_quant.compute.base import ComputeError
from fd_quant.compute.cointegration import compute_cointegration


def _dates(n):
    d0 = dt.date(2020, 1, 1)
    return [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n)]


def _series(n, seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0, 1, n))


def test_cointegrated_pair_detected():
    n = 220
    d = _dates(n)
    x = _series(n, 0)
    noise = np.random.default_rng(7).normal(0, 0.5, n)
    y = 2.0 * x + noise
    r = compute_cointegration(d, list(y), list(x), as_of=d[-1])
    assert r["status"] == "ok"
    assert abs(r["hedge_ratio"] - 2.0) < 0.15
    assert r["adf_stat"] is not None and r["adf_stat"] < -3.34
    assert r["is_cointegrated_5pct"] is True


def test_spurious_pair_not_detected():
    n = 220
    d = _dates(n)
    y = _series(n, 11)
    x = _series(n, 22)  # 独立随机游走：残差仍近似单位根
    r = compute_cointegration(d, list(y), list(x), as_of=d[-1])
    assert r["status"] == "ok"
    assert r["is_cointegrated_5pct"] is False


def test_future_data_refused_and_named():
    n = 100
    d = _dates(n)
    x = _series(n, 3)
    y = _series(n, 4)
    with pytest.raises(ComputeError) as ei:
        compute_cointegration(d, list(y), list(x), as_of=d[-3])
    assert d[-2] in str(ei.value)


def test_insufficient_returns_not_raises():
    d = _dates(8)
    x = list(range(8))
    y = [2 * v + 0.1 for v in x]
    r = compute_cointegration(d, y, x, as_of=d[-1])
    assert r["status"] == "insufficient_data" and r["adf_stat"] is None
