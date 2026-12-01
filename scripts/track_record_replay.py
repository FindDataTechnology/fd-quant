#!/usr/bin/env python3
"""投研方法回放台（openspec change: scale-investment-track-record）。

在**真实历史价格**上回放若干确定性方法，产出带 thesis 的决策并结算，得到一份有规模、
可复算的 track record。与客户账本**严格分账**（独立 caller=replay / 独立 DB / pack 前缀
`replay:`），不写任何客户账本。

为什么是「回放」不是「研究」：这是一份**方法有效性**证据（回测），不是 AI 研究员对当期
的判断。报告必须把它与客户真跑（forward）分开陈述，不得互相冒充。每个 signal 只用
`≤ as_of` 的数据，杜绝未来函数。

方法（全部因果、规则固定、无需 LLM）：
- `mom20`   ：20 日动量，做多前 N、做空后 N；
- `rev5`    ：5 日反转，做多跌最多、做空涨最多；
- `lowvol20`：20 日日收益波动，做多低波、做空高波。

用法：
    python scripts/track_record_replay.py --prices /tmp/prices.json --db /tmp/replay.db
    python scripts/track_record_replay.py --prices /tmp/prices.json --db /tmp/replay.db --summary
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fd_quant.contracts.models import Producer, Rating  # noqa: E402
from fd_quant.ledger import LedgerStore  # noqa: E402
from fd_quant.ledger.errors import SettlementRefused  # noqa: E402

CALLER = "replay"
BENCH = "000300"
BENCH_SYMBOL = "000300.SH"
INDEX_ETF = {"000001", "000300", "000905", "000688", "512480"}
METHODS = ("mom20", "rev5", "lowvol20")


def _rets(closes: list[float]) -> list[float]:
    return [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]


def signal(method: str, closes: list[float]) -> float | None:
    """越正 = 越该做多。只用传入的 close 序列（调用方保证只含 ≤ as_of 的点）。"""
    if method == "mom20":
        return closes[-1] / closes[-21] - 1.0 if len(closes) > 20 else None
    if method == "rev5":
        return -(closes[-1] / closes[-6] - 1.0) if len(closes) > 5 else None
    if method == "lowvol20":
        r = _rets(closes[-21:]) if len(closes) > 20 else []
        return -statistics.pstdev(r) if len(r) >= 2 else None
    raise ValueError(method)


def load_prices(path: Path) -> dict[str, list[tuple[str, float]]]:
    raw = json.loads(Path(path).read_text())
    return {code: [(d, float(p)) for d, p in rows] for code, rows in raw.items()}


def calendar(prices: dict, bench: str = BENCH) -> list[str]:
    return [d for d, _ in prices[bench]]


def closes_to(series: list[tuple[str, float]], as_of: str) -> list[float]:
    return [p for d, p in series if d <= as_of]


def forward_window(series: list[tuple[str, float]], as_of: str, n: int):
    fwd = [(d, p) for d, p in series if d >= as_of]
    if len(fwd) < n + 1:
        return None
    return fwd[: n + 1]


def rebalance_dates(cal: list[str], start: str, end: str, step: int, need_ahead: int) -> list[str]:
    idx = [i for i, d in enumerate(cal) if start <= d and i + need_ahead < len(cal)]
    # 取 step 间隔，且末点仍能留出 need_ahead 个前向点
    return [cal[i] for i in idx if cal[i] <= end][::step]


def run(prices_path: Path, db_path: Path, start: str, end: str, step: int,
        lookback_guard: int, top_n: int, holding_days: int, summary: bool) -> dict:
    prices = load_prices(prices_path)
    cal = calendar(prices)
    universe = [c for c in prices if c not in INDEX_ETF]
    dates = rebalance_dates(cal, start, end, step, holding_days)
    bench_series = prices[BENCH]

    store = LedgerStore(db_path)
    created = settled = refused = 0
    for as_of in dates:
        for method in METHODS:
            # 选股：只用 ≤ as_of 的收盘价
            scored = []
            for code in universe:
                cs = closes_to(prices[code], as_of)
                s = signal(method, cs)
                if s is not None and len(cs) > lookback_guard:
                    scored.append((s, code))
            if len(scored) < 2 * top_n:
                continue
            scored.sort()
            picks = [(c, "sell") for _, c in scored[:top_n]] + \
                    [(c, "buy") for _, c in scored[-top_n:]]
            thesis = f"{method}@{as_of}"
            pack = f"replay:{method}"
            for code, side in picks:
                symbol = f"{code}.SS"
                sym_window = forward_window(prices[code], as_of, holding_days)
                bench_window = forward_window(bench_series, as_of, holding_days)
                if not sym_window or not bench_window or sym_window[0][0] != as_of:
                    refused += 1
                    continue
                rating = Rating(
                    as_of=as_of, subject=symbol, side=side,
                    conviction=0.5 if side == "buy" else 0.5,
                    price_target=None, target_evidence_ids=[],
                    basis=f"回放 {method} @ {as_of}（仅用 ≤ as_of 数据）。",
                    evidence=[], time_horizon="5 交易日",
                    producer=Producer(pack=pack, skill=method),
                )
                rec = store.record(
                    caller=CALLER, as_of=as_of, symbol=symbol,
                    pack=pack, skill=method, payload=rating, thesis=thesis,
                )
                if rec["created"]:
                    created += 1
                try:
                    res = store.settle(
                        decision_id=rec["decision_id"],
                        symbol_dates=[d for d, _ in sym_window],
                        symbol_prices=[p for _, p in sym_window],
                        benchmark_dates=[d for d, _ in bench_window],
                        benchmark_prices=[p for _, p in bench_window],
                        as_of=sym_window[holding_days][0],
                        holding_days=holding_days,
                        benchmark_symbol=BENCH_SYMBOL,
                    )
                    if res.get("created"):
                        settled += 1
                except SettlementRefused:
                    refused += 1

    counts = store.row_counts()
    out = {"dates": len(dates), "methods": len(METHODS), "created": created,
           "settled": settled, "refused": refused, "counts": counts}
    if summary:
        print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    else:
        print(f"回放完成：{len(dates)} 个调仓日 × {len(METHODS)} 方法；"
              f"新建决策 {created}、新结算 {settled}、拒绝 {refused}")
        print(f"账本 counts={counts}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prices", required=True, help="价格 JSON（见文件头说明）")
    ap.add_argument("--db", required=True, help="回放账本 SQLite（独立于客户账本）")
    ap.add_argument("--start", default="2026-06-10")
    ap.add_argument("--end", default="2026-11-24")
    ap.add_argument("--step", type=int, default=5, help="每 N 个交易日调仓")
    ap.add_argument("--lookback-guard", type=int, default=21, help="至少多少点历史才出信号")
    ap.add_argument("--top-n", type=int, default=3, help="多头/空头各取 N 只")
    ap.add_argument("--holding-days", type=int, default=5)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args(argv)
    run(Path(args.prices), Path(args.db), args.start, args.end, args.step,
        args.lookback_guard, args.top_n, args.holding_days, args.summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
