"""修订链 tip 不变量：旧版不可结算、不可列出、不计入统计。

red-first：本文件在现状（修订只 INSERT 新行、三入口不校验 tip、聚合无 tip 过滤）下
必须红；修完后转绿。历史脏数据（旧版被绕过 settle 直接结算）也要从统计里排除。
"""
from __future__ import annotations

import sqlite3

import pytest

import ledgerdata as ld
from fd_quant.ledger.errors import LedgerError
from fd_quant.ledger.store import LedgerStore, SCHEMA_STATEMENTS

CALLER = "tip-tester"
SYMBOL = "600519.SS"
PACK = "pack-tip"
SKILL = "skill-tip"


@pytest.fixture
def store(tmp_path):
    return LedgerStore(tmp_path / "ledger.db")


def _payload(side: str):
    return ld.rating("2025-01-06", SYMBOL, side=side, pack=PACK, skill=SKILL)


def _record(store, side="buy"):
    return store.record(
        caller=CALLER, as_of="2025-01-06", symbol=SYMBOL, pack=PACK, skill=SKILL,
        payload=_payload(side),
    )


def _revise(store, old_id, side="sell"):
    return store.record(
        caller=CALLER, as_of="2025-01-06", symbol=SYMBOL, pack=PACK, skill=SKILL,
        payload=_payload(side), revises=old_id,
    )


def _price_series():
    sym = ld.flat_then_move(100.0, 110.0, 6)
    bench = ld.flat_then_move(3000.0, 3060.0, 6)
    return {
        "symbol_dates": sym["dates"], "symbol_prices": sym["prices"],
        "benchmark_dates": bench["dates"], "benchmark_prices": bench["prices"],
        "as_of": sym["dates"][-1],
    }


def _dirty_settle(store, decision_id: str) -> None:
    """模拟历史脏数据：绕过 settle 直接给旧版挂一条结算行。"""
    con = sqlite3.connect(store.db_path)
    con.execute(
        "INSERT INTO settlements (decision_id, settled_at, settlement_date, rule_id, verdict,"
        " alpha, raw_return, benchmark_symbol) VALUES (?, ?, ?, 'alpha_vs_benchmark', 'hit',"
        " 0.1, 0.1, 'BENCH')",
        (decision_id, "2025-01-12T00:00:00+00:00", "2025-01-12"),
    )
    con.execute("UPDATE decisions SET status = 'settled' WHERE decision_id = ?", (decision_id,))
    con.commit()
    con.close()


def _metric_payload(store: str, action: str):
    return {
        "schema_version": "2", "as_of": "2026-05-01", "subject": store,
        "subject_kind": "store", "action": action,
        "preconditions": [], "settlement_rule_id": "metric_threshold",
        "expected_outcome": {"metric_ref": store, "comparator": "gte", "threshold": 0.42,
                             "horizon": {"unit": "month", "count": 3},
                             "settlement_source": "caller_supplied_series"},
        "basis": "门店月均流水连续三个月高于保本线。", "evidence": [],
        "producer": {"pack": "wire-erp", "skill": "store-expansion"},
    }


def test_old_revision_not_in_list_pending(store):
    v1 = _record(store)
    v2 = _revise(store, v1["decision_id"])
    out = store.list_pending(caller=CALLER)
    ids = [i["decision_id"] for i in out["items"]]
    assert ids == [v2["decision_id"]]
    assert out["pagination"]["total"] == 1
    assert store.get(v1["decision_id"])["status"] == "superseded"


def test_old_revision_not_settleable_via_settle(store):
    v1 = _record(store)
    v2 = _revise(store, v1["decision_id"])
    with pytest.raises(LedgerError, match="superseded|修订") as ei:
        store.settle(decision_id=v1["decision_id"], **_price_series())
    assert v2["decision_id"] in str(ei.value)
    assert store.get(v1["decision_id"])["status"] != "settled"


def test_old_revision_not_settleable_via_metric_threshold(store):
    kw = dict(caller="alice", as_of="2026-05-01", symbol="store-0413",
              pack="wire-erp", skill="store-expansion")
    v1 = store.record(**kw, payload=_metric_payload("store-0413", "expand"), evidence=[])["decision_id"]
    v2 = store.record(**kw, payload=_metric_payload("store-0413", "close"),
                      revises=v1, evidence=[])["decision_id"]
    with pytest.raises(LedgerError, match="superseded|修订") as ei:
        store.settle_metric_threshold(
            decision_id=v1, dates=["2026-06-30"], values=[0.45], as_of="2026-08-01",
            comparator="gte", threshold=0.42,
        )
    assert v2 in str(ei.value)


def test_old_revision_not_settleable_via_portfolio(store):
    from fd_quant.portfolio import build_intent

    def intent(cash):
        return build_intent(
            [{"as_of": "2026-06-30", "subject": s, "side": "buy", "conviction": 0.8}
             for s in ("A", "B")],
            {"kind": "equal_weight", "cash_floor": cash},
            as_of="2026-06-30", producer={"pack": "p", "skill": "k"},
        )

    kw = dict(caller="c1", as_of="2026-06-30", portfolio_key="p-1",
              pack="p", skill="k", record_kind="portfolio")
    v1 = store.record(**kw, payload=intent(0.2))["decision_id"]
    v2 = store.record(**kw, payload=intent(0.3), revises=v1)["decision_id"]
    legs = {"A": (["2026-06-30", "2026-07-01", "2026-07-02"], [10.0, 11.0, 12.0]),
            "B": (["2026-06-30", "2026-07-01", "2026-07-02"], [20.0, 20.0, 22.0])}
    with pytest.raises(LedgerError, match="superseded|修订") as ei:
        store.settle_portfolio(
            decision_id=v1, legs=legs, benchmark_dates=["2026-06-30", "2026-07-01", "2026-07-02"],
            benchmark_prices=[100.0, 100.0, 101.0], as_of="2026-07-02",
            benchmark_symbol="000300", holding_days=2,
        )
    assert v2 in str(ei.value)


def test_old_dirty_settlement_not_counted_by_aggregation(store):
    v1 = _record(store)
    v2 = _revise(store, v1["decision_id"], side="sell")
    _dirty_settle(store, v1["decision_id"])          # 历史脏数据
    store.settle(decision_id=v2["decision_id"], **_price_series())
    with store._read() as con:
        rows = store._settled_rows(con, as_of="2025-12-31", caller=CALLER)
    assert len(rows) == 1
    stats = store.stats_by_pack(caller=CALLER, as_of="2025-12-31", packs=[PACK])
    row = [r for r in stats["rows"] if r["pack"] == PACK][0]
    assert row["samples"] == 1
    assert stats["counts"]["settled_rows_in_scope"] == 1


def test_revise_settle_tip_summary_counts_one_bet(store):
    """task 4.5：record→revise→settle(tip)→summary，样本数为 1 而非 2。"""
    v1 = _record(store, side="buy")
    v2 = _revise(store, v1["decision_id"], side="sell")
    out = store.settle(decision_id=v2["decision_id"], **_price_series())
    assert out["created"] is True
    stats = store.stats_by_pack(caller=CALLER, as_of="2025-12-31", packs=[PACK])
    row = [r for r in stats["rows"] if r["pack"] == PACK][0]
    assert (row["samples"], row["independent_bets"]) == (1, 1)


def test_normal_outcome_settles_and_counts_once(store):
    v1 = _record(store, side="buy")
    out = store.settle(decision_id=v1["decision_id"], **_price_series())
    assert out["created"] is True
    with store._read() as con:
        rows = store._settled_rows(con, as_of="2025-12-31", caller=CALLER)
    assert len(rows) == 1
    stats = store.stats_by_pack(caller=CALLER, as_of="2025-12-31", packs=[PACK])
    row = [r for r in stats["rows"] if r["pack"] == PACK][0]
    assert (row["samples"], row["independent_bets"]) == (1, 1)


def test_backfill_migration_is_idempotent(tmp_path):
    """旧库（CHECK 无 superseded）跑两次迁移：旧 pending 行回填、行数不变。"""
    db = tmp_path / "legacy.db"
    con = sqlite3.connect(db)
    for stmt in SCHEMA_STATEMENTS:
        con.execute(stmt.replace("status IN ('pending', 'settled', 'superseded')",
                                 "status IN ('pending', 'settled')"))
    cols = ("decision_id, caller, record_kind, as_of, symbol, portfolio_key, pack, skill,"
            " payload, target_weights, series_ref, evidence, status, revises, revision_seq,"
            " created_at, subject_kind, subject_key, action, preconditions, settlement_spec,"
            " thesis")
    holders = ",".join("?" for _ in range(22))
    for did, status, revises, seq, symbol in (
        ("old-pending", "pending", None, 0, "A"),
        ("old-revised", "pending", "old-pending", 1, "A"),
        ("old-settled", "settled", None, 0, "B"),
        ("old-settled-revised", "settled", "old-settled", 1, "B"),
    ):
        con.execute(f"INSERT INTO decisions ({cols}) VALUES ({holders})",
                    (did, CALLER, "single", "2025-01-06", symbol, None, PACK, SKILL,
                     "{}", None, None, "[]", status, revises, seq, "2025-01-06T00:00:00Z",
                     None, None, None, None, None, None))
    con.commit()
    con.close()

    for _ in range(2):
        store = LedgerStore(db)
        assert store.row_counts()["decisions"] == 4
        assert store.get("old-pending")["status"] == "superseded"
        assert store.get("old-revised")["status"] == "pending"
        assert store.get("old-settled")["status"] == "settled"
        assert store.get("old-settled-revised")["status"] == "settled"
