"""方向感知命中率 + 独立注去重（change: make-decision-hit-rate-direction-aware）。

钉住：verdict 由 (side, alpha) 决定，不是 alpha 符号；hold/无方向不判命中；
聚合命中率按方向 + 独立注去重，并带样本口径；.SS/.SH 实体归一。
"""

from __future__ import annotations

import pytest

import ledgerdata as ld
from fd_quant.ledger.store import LedgerStore

CALLER = "c1"
HD = 5
UP = [100.0] * HD + [110.0]        # +10%，对 000300 +? 见各用例
BEN_UP = [1000.0] * HD + [1020.0]  # +2% → alpha +0.08（正）


@pytest.fixture()
def store(tmp_path) -> LedgerStore:
    return LedgerStore(tmp_path / "ledger.db")


def _record(store, *, side, symbol="600519.SS", as_of="2025-01-06", pack=ld.PACK, thesis=None):
    return store.record(caller=CALLER, as_of=as_of, symbol=symbol, pack=pack, skill=ld.SKILL,
                        thesis=thesis,
                        payload=ld.rating(as_of, symbol, side=side, pack=pack, skill=ld.SKILL))


def _settle(store, did, sym_prices, bench_prices):
    d = ld.dates(HD + 1)
    return store.settle(decision_id=did, symbol_dates=d, symbol_prices=sym_prices,
                        benchmark_dates=d, benchmark_prices=bench_prices,
                        as_of=d[-1], holding_days=HD, benchmark_symbol="000300.SH")


def _stats(store):
    d = ld.dates(HD + 1)
    out = store.stats_by_pack(caller=CALLER, as_of=d[-1], packs=[ld.PACK])
    return next(r for r in out["rows"] if r["pack"] == ld.PACK and r["record_kind"] == "single")


def test_sell_with_positive_alpha_is_miss(store):
    """看空却跑赢基准 = 判断错 → miss（旧的 alpha>0 判据会误记 hit）。"""
    r = _record(store, side="sell")
    s = _settle(store, r["decision_id"], UP, BEN_UP)
    assert s["alpha"] > 0
    assert s["verdict"] == "miss"


def test_buy_with_positive_alpha_is_hit(store):
    r = _record(store, side="buy")
    s = _settle(store, r["decision_id"], UP, BEN_UP)
    assert s["verdict"] == "hit"


def test_sell_with_negative_alpha_is_hit(store):
    """看空且跑输基准 = 验证合理 → hit。"""
    r = _record(store, side="sell")
    down = [100.0] * HD + [105.0]
    ben = [1000.0] * HD + [1100.0]   # +10% → alpha 负
    s = _settle(store, r["decision_id"], down, ben)
    assert s["alpha"] < 0
    assert s["verdict"] == "hit"


def test_strong_sell_maps_to_sell(store):
    r = _record(store, side="strong_sell")
    s = _settle(store, r["decision_id"], UP, BEN_UP)
    assert s["verdict"] == "miss"


def test_hold_has_no_direction_and_is_insufficient(store):
    r = _record(store, side="hold")
    s = _settle(store, r["decision_id"], UP, BEN_UP)
    assert s["verdict"] == "insufficient_data"
    assert "no_direction" in (s.get("gap_kinds") or "")


def test_stats_hit_rate_is_direction_aware_not_alpha_ratio(store):
    """构造 alpha 全正但方向混合：方向命中率 2/3 ≠ alpha>0 比例 1.0。"""
    ids = [
        _record(store, side="buy", symbol="600519.SS"),
        _record(store, side="buy", symbol="000858.SZ"),
        _record(store, side="sell", symbol="300308.SZ"),
    ]
    for r in ids:
        _settle(store, r["decision_id"], UP, BEN_UP)   # 全部 alpha>0
    row = _stats(store)
    assert row["independent_bets"] == 3
    assert row["hit_rate"] == pytest.approx(2 / 3)     # buy,buy hit；sell miss
    assert row["win_rate"] == row["hit_rate"]           # win_rate 语义已改为方向命中率
    assert row["window"]["start"] <= row["window"]["end"]


def test_entity_normalization_dedups_ss_sh(store):
    """688256.SS 与 688256.SH 是同一实体，算独立注时只计 1。"""
    a = _record(store, side="buy", symbol="688256.SS")
    b = _record(store, side="buy", symbol="688256.SH")
    _settle(store, a["decision_id"], UP, BEN_UP)
    _settle(store, b["decision_id"], UP, BEN_UP)
    row = _stats(store)
    assert row["independent_bets"] == 1
    assert row["symbols"] == ["688256.SH"]             # 归一到同一实体


def test_thesis_clusters_cross_symbol_into_one_bet(store):
    """同一论点打在不同标的上算 1 注：5 条 sell 同 thesis → independent_theses=1。"""
    syms = ["688256.SS", "512480.SS", "000688.SS", "300308.SZ", "688256.SH"]
    for s in syms:
        r = _record(store, side="sell", symbol=s, thesis="semiconductor-chain-retreat")
        _settle(store, r["decision_id"], UP, BEN_UP)   # alpha>0 → sell 全 miss
    row = _stats(store)
    assert row["independent_theses"] == 1
    assert row["independent_bets"] == 1
    assert row["hit_rate"] == pytest.approx(0.0)        # 该论点(看空)被证伪


def test_no_thesis_falls_back_to_symbol_dedup(store):
    """无 thesis 时退回标的去重：两个不同标的(sell,+alpha) = 2 注。"""
    for s in ["600519.SS", "000858.SZ"]:
        r = _record(store, side="sell", symbol=s)
        _settle(store, r["decision_id"], UP, BEN_UP)
    row = _stats(store)
    assert row["independent_theses"] == 0
    assert row["independent_bets"] == 2


def test_record_decision_tool_accepts_thesis(tmp_path):
    """MCP 工具 record_decision 须接受 thesis 参数并成功落账（否则生产者传不进论点）。"""
    from fd_quant.ledger import tools as lt

    pl = ld.rating("2025-01-06", "600519.SS", side="buy")
    r = lt.record_decision(as_of="2025-01-06", pack=ld.PACK, skill=ld.SKILL,
                           payload=pl.to_dict(), symbol="600519.SS",
                           thesis="semis", db_path=str(tmp_path / "lg.db"))
    assert r["result"]["created"] is True
