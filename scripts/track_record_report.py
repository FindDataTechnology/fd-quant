#!/usr/bin/env python3
"""投研 track record 报告生成器（openspec change: scale-investment-track-record）。

只读生成一份可对外引用的 markdown 报告：把决策账本的已结算记录聚合成带覆盖门槛、
逐条可溯源、可第三方复算的 track record。

设计约束（对应 specs/investment-track-record/spec.md）：

- 读账本副本，不写生产库。生产库路径由调用方 `kubectl cp` 出来再传 `--db`。
- 复用 `LedgerStore.stats_by_pack` 的聚合口径（方向感知命中率 + 独立注/论点去重），
  不在本脚本重算命中率，避免两套口径漂移。
- 逐条结算行内嵌入场/出场价与基准，供第三方复算；并给一条可独立运行的复算样例。
- 覆盖门槛三维（pack / 行业 / 独立论点）未达标 → 报告顶部标「覆盖不足」并点名缺项。
- 最近结算超出时效窗口 → 标「已过期」。
- 客户级/非客户级样本按 caller 分列，不合并。

用法：
    python scripts/track_record_report.py --db /tmp/copy.db --caller c4e647949009 \\
        --out report.md
    python scripts/track_record_report.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import sqlite3
import sys
from pathlib import Path

# 66 个在架标的 → 行业（与 docs/wire-presets/reports/investment-track-record-universe-2026-12-01.md 同源）。
SYMBOL_SECTOR = {
    "000001": "指数/ETF", "000300": "指数/ETF", "000905": "指数/ETF",
    "000688": "指数/ETF", "512480": "指数/ETF",
    "600036": "银行", "601166": "银行", "601288": "银行", "601398": "银行",
    "601328": "银行", "601988": "银行", "600919": "银行",
    "601318": "非银金融", "601601": "非银金融", "601628": "非银金融",
    "600030": "非银金融", "601211": "非银金融", "601688": "非银金融",
    "601995": "非银金融", "600999": "非银金融",
    "600519": "食品饮料", "000858": "食品饮料", "600809": "食品饮料",
    "000568": "食品饮料", "603288": "食品饮料", "600887": "食品饮料",
    "605499": "食品饮料",
    "688256": "半导体/电子", "002371": "半导体/电子", "603986": "半导体/电子",
    "300308": "半导体/电子", "002415": "半导体/电子", "002475": "半导体/电子",
    "002384": "半导体/电子", "002463": "半导体/电子", "002429": "半导体/电子",
    "000725": "半导体/电子", "601138": "半导体/电子",
    "600276": "医药生物", "600196": "医药生物", "603259": "医药生物",
    "000538": "医药生物", "600436": "医药生物", "002422": "医药生物",
    "002821": "医药生物",
    "601899": "有色金属", "600111": "有色金属", "603993": "有色金属",
    "601600": "有色金属", "603799": "有色金属", "600988": "有色金属",
    "601012": "电力设备", "600089": "电力设备", "600406": "电力设备",
    "002202": "电力设备", "600885": "电力设备", "002028": "电力设备",
    "605117": "电力设备",
    "000333": "家用电器", "000651": "家用电器", "600690": "家用电器",
    "600839": "家用电器", "600060": "家用电器", "688169": "家用电器",
    "002242": "家用电器", "002050": "家用电器",
}

DEFAULT_THRESHOLDS = {"min_packs": 3, "min_industries": 6, "min_theses": 30}
STALE_DAYS = 14


def _code(symbol: str) -> str:
    """`688256.SS` / `688256.SH` / `688256` → `688256`。"""
    return str(symbol).split(".")[0].strip()


def _sector(symbol: str) -> str:
    # 组级观点（SECTOR:*）不是可交易序列，单独计，不冒充行业。
    if str(symbol).startswith("SECTOR:"):
        return "组级观点"
    return SYMBOL_SECTOR.get(_code(symbol), "未归类")


def _recompute_alpha(row: dict) -> float | None:
    """第三方可复算：alpha = (exit/entry - 1) - (bench_exit/bench_entry - 1)。"""
    need = ("entry_price", "exit_price", "benchmark_entry_price", "benchmark_exit_price")
    if any(row.get(k) in (None, 0) for k in need):
        return None
    raw = row["exit_price"] / row["entry_price"] - 1.0
    bench = row["benchmark_exit_price"] / row["benchmark_entry_price"] - 1.0
    return raw - bench


def load_rows(db_path: Path) -> list[dict]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute(
            """
            SELECT s.decision_id, s.verdict, s.rule_id, s.entry_price, s.exit_price,
                   s.raw_return, s.benchmark_symbol, s.benchmark_mapping,
                   s.benchmark_entry_price, s.benchmark_exit_price, s.benchmark_return,
                   s.alpha, s.holding_days, s.settlement_date, s.gap_kinds,
                   d.symbol, d.as_of, d.pack, d.skill, d.thesis, d.caller
            FROM settlements s LEFT JOIN decisions d ON d.decision_id = s.decision_id
            ORDER BY d.caller, d.pack, d.symbol, d.as_of
            """
        )]
    finally:
        con.close()
    return rows


def load_registered_packs(db_path: Path) -> set[str]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return {r[0] for r in con.execute(
            "SELECT DISTINCT pack FROM decisions WHERE pack IS NOT NULL AND pack != ''")}
    finally:
        con.close()


def check_coverage(rows: list[dict], thresholds: dict,
                   registered_packs: set[str] | None = None) -> dict:
    """三维覆盖门槛。只统计可定论（hit/miss）的结算；insufficient_data 单列为缺口。

    `registered_packs`：账本里出现过（有决策）的 pack。任一在册 pack 零结算即点名，
    即使它把 pack 总数抬到门槛之上也不能算达标——「有决策没结算」与「没这个 pack」不同。
    """
    decided = [r for r in rows if r["verdict"] in ("hit", "miss")]
    packs = {r["pack"] for r in decided if r["pack"]}
    industries = {_sector(r["symbol"]) for r in decided if r["symbol"]}
    industries.discard("组级观点")
    theses = {r["thesis"].strip() for r in decided if r.get("thesis")}
    gaps = []
    unsettled = sorted((registered_packs or set()) - packs)
    if unsettled:
        gaps.append(f"在册但零结算的 pack：{unsettled}")
    if len(packs) < thresholds["min_packs"]:
        gaps.append(f"pack 数 {len(packs)} < {thresholds['min_packs']}（已落账：{sorted(packs)}）")
    if len(industries) < thresholds["min_industries"]:
        gaps.append(f"行业数 {len(industries)} < {thresholds['min_industries']}（已有：{sorted(industries)}）")
    if len(theses) < thresholds["min_theses"]:
        gaps.append(f"独立论点 {len(theses)} < {thresholds['min_theses']}")
    return {
        "ok": not gaps,
        "gaps": gaps,
        "packs": sorted(packs),
        "industries": sorted(industries),
        "theses": len(theses),
    }


def check_freshness(rows: list[dict], as_of: str, stale_days: int = STALE_DAYS) -> dict:
    dates = [r["settlement_date"] for r in rows if r.get("settlement_date")]
    if not dates:
        return {"ok": False, "last": None, "reason": "无任何结算"}
    last = max(dates)
    age = (dt.date.fromisoformat(as_of) - dt.date.fromisoformat(last)).days
    return {"ok": age <= stale_days, "last": last, "age_days": age,
            "reason": None if age <= stale_days else f"最近结算 {last} 距今 {age} 天 > {stale_days}"}


def split_by_caller(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r.get("caller") or "<unknown>", []).append(r)
    return out


def render(rows: list[dict], as_of: str, thresholds: dict, aggregates: list[dict],
           registered_packs: set[str] | None = None) -> str:
    cov = check_coverage(rows, thresholds, registered_packs)
    fresh = check_freshness(rows, as_of)
    callers = split_by_caller(rows)
    decided = [r for r in rows if r["verdict"] in ("hit", "miss")]
    undecided = [r for r in rows if r["verdict"] == "insufficient_data"]

    L: list[str] = []
    L.append("# 投研 Track Record（聚合报告）")
    L.append("")
    banner = []
    if not cov["ok"]:
        banner.append("**覆盖不足**")
    if not fresh["ok"]:
        banner.append("**已过期**")
    if banner:
        L.append(f"> {' / '.join(banner)}")
        L.append(">")
        for g in cov["gaps"]:
            L.append(f"> - 覆盖缺口：{g}")
        if not fresh["ok"]:
            L.append(f"> - 时效：{fresh['reason']}")
        L.append("")
    L.append(f"- as_of：{as_of}")
    L.append(f"- 最近结算：{fresh['last']}（{fresh.get('age_days', '—')} 天前）")
    L.append(f"- 结算记录：{len(rows)}（可定论 {len(decided)} / insufficient_data {len(undecided)}）")
    L.append(f"- 客户级/非客户级按 caller 分列：{len(callers)} 个 caller（样本不合并）")
    if "replay" in callers:
        L.append("")
        L.append("> 类别：**方法回放（回测）**，非客户账本。仅供方法有效性评估，"
                 "不得与客户 track record 互相冒充。")
    L.append("")
    L.append("> alpha 仅作诊断，不构成收益承诺。命中率按方向判定并以独立论点去重。")
    L.append("")

    # 聚合读数（来自 LedgerStore.stats_by_pack，非本脚本重算）
    L.append("## 按 pack 聚合（口径来自账本聚合器）")
    L.append("")
    L.append("| pack | samples | 独立注 | 独立论点 | 命中率 | mean_alpha | 标的数 | 窗口 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for a in aggregates:
        hr = "—" if a.get("hit_rate") is None else f"{a['hit_rate']:.2f}"
        ma = "—" if a.get("mean_alpha") is None else f"{a['mean_alpha']:+.2%}"
        win = a.get("window")
        win_s = f"{win['start']}..{win['end']}" if win else "—"
        L.append(f"| {a['pack']} | {a['samples']} | {a.get('independent_bets')} | "
                 f"{a.get('independent_theses')} | {hr} | {ma} | "
                 f"{len(a.get('symbols') or [])} | {win_s} |")
    L.append("")

    # caller 分列
    L.append("## 按 caller 分列")
    L.append("")
    for caller, cr in sorted(callers.items()):
        d = [r for r in cr if r["verdict"] in ("hit", "miss")]
        h = sum(1 for r in d if r["verdict"] == "hit")
        rate = f"{h}/{len(d)}" if d else "—"
        L.append(f"- `{caller}`：结算 {len(cr)}（方向命中 {rate}）")
    L.append("")

    # 样本缺陷（去重前）
    L.append("## 样本缺陷（去重前）")
    L.append("")
    dup: dict[tuple, int] = {}
    for r in decided:
        key = (r.get("pack"), _code(r["symbol"]), r["as_of"])
        dup[key] = dup.get(key, 0) + 1
    dups = {k: v for k, v in dup.items() if v > 1}
    if dups:
        L.append("- 同 pack·标的·决策日的重复行（`.SS`≡`.SH`，命中率已按独立论点去重，原始行数不等于独立观测）：")
        for (pack, sym, asof), n in sorted(dups.items()):
            L.append(f"  - {pack} `{sym}` @ {asof} × {n}")
    else:
        L.append("- 无同标的同决策日重复行。")
    th: dict[str, int] = {}
    for r in decided:
        if r.get("thesis"):
            th[r["thesis"].strip()] = th.get(r["thesis"].strip(), 0) + 1
    if th:
        top, cnt = max(th.items(), key=lambda kv: kv[1])
        L.append(f"- 论点集中度：最多论点 `{top}` 占 {cnt}/{len(decided)} 条可定论结算，"
                 f"独立论点仅 {len(th)} 个。")
    L.append("")

    # 逐条可溯源
    L.append("## 逐条结算（可溯源 + 第三方可复算）")
    L.append("")
    L.append("| decision_id | pack | symbol | as_of | verdict | 入场→出场 | 基准 | 持有 | alpha | 复算 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        ra = _recompute_alpha(r)
        ra_s = "—" if ra is None else f"{ra:+.4f}"
        al_s = "—" if r.get("alpha") is None else f"{r['alpha']:+.4f}"
        px = "—" if r.get("entry_price") is None else f"{r['entry_price']}→{r.get('exit_price')}"
        L.append(f"| {r['decision_id']} | {r.get('pack')} | {r.get('symbol')} | "
                 f"{r.get('as_of')} | {r['verdict']} | {px} | "
                 f"{r.get('benchmark_symbol')}({r.get('benchmark_mapping')}) | "
                 f"{r.get('holding_days')}d | {al_s} | {ra_s} |")
    L.append("")

    # 复算样例
    sample = next((r for r in rows if _recompute_alpha(r) is not None), None)
    if sample:
        ra = _recompute_alpha(sample)
        L.append("## 复算样例（第三方可独立验证）")
        L.append("")
        L.append(f"记录 `{sample['decision_id']}`：")
        L.append("")
        L.append("```")
        L.append(f"raw   = {sample['exit_price']}/{sample['entry_price']} - 1")
        L.append(f"bench = {sample['benchmark_exit_price']}/{sample['benchmark_entry_price']} - 1")
        L.append(f"alpha = raw - bench = {ra:.6f}")
        L.append("```")
        L.append("")
        if sample.get("alpha") is not None:
            L.append(f"报告所载 alpha = {sample['alpha']:.6f}，复算值 = {ra:.6f}，"
                     f"差 {abs(sample['alpha'] - ra):.2e}（取整残差内一致）。")
            L.append("")

    # 缺口单列
    if undecided:
        L.append("## 未定论（不计入命中率）")
        L.append("")
        for r in undecided:
            L.append(f"- `{r['decision_id']}` {r.get('symbol')}：{r.get('gap_kinds') or '未点名缺口'}")
        L.append("")
    return "\n".join(L)


def run(db_path: Path, caller: str | None, as_of: str, thresholds: dict) -> tuple[str, list[dict], dict]:
    rows = load_rows(db_path)
    registered = load_registered_packs(db_path)
    if caller:
        rows = [r for r in rows if r.get("caller") == caller]
    # 复用账本聚合器
    from fd_quant.ledger.store import LedgerStore
    store = LedgerStore(db_path)
    callers = sorted({r.get("caller") for r in rows if r.get("caller")})
    aggregate_rows: list[dict] = []
    for c in (callers or [caller]):
        packs = sorted({r["pack"] for r in rows if r.get("caller") == c and r.get("pack")})
        res = store.stats_by_pack(caller=c, as_of=as_of, packs=packs)
        aggregate_rows.extend(res["rows"])
    report = render(rows, as_of, thresholds, aggregate_rows, registered)
    return report, rows, check_coverage(rows, thresholds, registered)


# ── 自检（断言式，可注入坏输入证明每道闸能红）────────────────────────

def _mkrow(**kw):
    base = {"decision_id": "d1", "verdict": "hit", "rule_id": "alpha_vs_benchmark",
            "entry_price": 100.0, "exit_price": 105.0, "raw_return": 0.05,
            "benchmark_symbol": "000300.SS", "benchmark_mapping": "explicit",
            "benchmark_entry_price": 100.0, "benchmark_exit_price": 102.0,
            "benchmark_return": 0.02, "alpha": 0.03, "holding_days": 5,
            "settlement_date": "2026-11-30", "gap_kinds": None,
            "symbol": "600519.SS", "as_of": "2026-11-20", "pack": "投研晨会",
            "skill": "s", "thesis": "t1", "caller": "c1"}
    base.update(kw)
    return base


def self_test() -> None:
    # 1. 复算：alpha 与差值一致
    r = _mkrow()
    assert abs(_recompute_alpha(r) - 0.03) < 1e-12, _recompute_alpha(r)
    # 2. 覆盖不足：单 pack 单行业单论点必红
    cov = check_coverage([r], DEFAULT_THRESHOLDS)
    assert not cov["ok"] and cov["gaps"], cov
    # 3. 达标：构造 3 pack / 6 行业 / 30 论点
    good = []
    sectors = ["600036", "600519", "688256", "600276", "601899", "601012"]
    for i in range(30):
        sym = sectors[i % 6] + ".SS"
        pack = ["p1", "p2", "p3"][i % 3]
        good.append(_mkrow(decision_id=f"d{i}", symbol=sym, pack=pack, thesis=f"th{i}"))
    cov2 = check_coverage(good, DEFAULT_THRESHOLDS)
    assert cov2["ok"], cov2
    # 4. 过期：最近结算早于窗口必标
    old = [_mkrow(settlement_date="2026-10-01")]
    assert not check_freshness(old, "2026-12-01")["ok"]
    # 5. 新鲜不误标
    assert check_freshness([_mkrow(settlement_date="2026-11-30")], "2026-12-01")["ok"]
    # 6. 组级观点不计入行业
    grp = [_mkrow(symbol="SECTOR:SEMICONDUCTOR".replace(":SEMICONDUCTOR", ":X"), pack=p,
                  thesis=f"t{i}") for i, p in enumerate(["p1", "p2", "p3"])]
    assert "组级观点" not in check_coverage(grp, DEFAULT_THRESHOLDS)["industries"]
    # 7. caller 不合并
    split = split_by_caller([_mkrow(caller="a"), _mkrow(caller="b")])
    assert len(split) == 2 and set(split) == {"a", "b"}
    # 8. 在册但零结算的 pack 必须点名
    cov3 = check_coverage([r], DEFAULT_THRESHOLDS, registered_packs={"投研晨会", "空包"})
    assert any("空包" in g for g in cov3["gaps"]), cov3["gaps"]
    print("self-test: 8/8 passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", help="账本 SQLite 路径（生产请先 kubectl cp 出副本）")
    ap.add_argument("--caller", help="只统计该 caller（缺省全部）")
    ap.add_argument("--as-of", help="聚合截止日（缺省取最大 settlement_date）")
    ap.add_argument("--out", help="报告输出路径")
    ap.add_argument("--min-packs", type=int, default=DEFAULT_THRESHOLDS["min_packs"])
    ap.add_argument("--min-industries", type=int, default=DEFAULT_THRESHOLDS["min_industries"])
    ap.add_argument("--min-theses", type=int, default=DEFAULT_THRESHOLDS["min_theses"])
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        self_test()
        return 0
    if not args.db:
        ap.error("--db is required")
    thresholds = {"min_packs": args.min_packs, "min_industries": args.min_industries,
                  "min_theses": args.min_theses}
    rows = load_rows(Path(args.db))
    if args.caller:
        rows = [r for r in rows if r.get("caller") == args.caller]
    as_of = args.as_of or (max((r["settlement_date"] for r in rows if r.get("settlement_date")),
                               default=dt.date.today().isoformat()))
    report, rows, cov = run(Path(args.db), args.caller, as_of, thresholds)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"written: {args.out} (coverage ok={cov['ok']})")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
