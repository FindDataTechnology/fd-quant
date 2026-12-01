#!/usr/bin/env python3
"""投研 L3 · conviction 校准（openspec change: deepen-investment-research, task 3.1/3.2）。

只读从决策账本派生「conviction 分档 × 实际 alpha」校准表：回答「高信心是否真的更准」，
不是业绩声明、不重算命中率口径（命中率沿用 LedgerStore.stats_by_pack）。

设计约束（对应 specs/research-quality-gate/spec.md）：

- 只读账本副本，不写生产库；不新增账本表、不改契约。
- conviction 取自 Rating payload（0..1；side=review 时为 null，不计入分档）。
- 只用已结算且 alpha 可算的记录；alpha 直接读 settlements.alpha，不重算。
- 输出永远带「仅诊断，不构成业绩声明」。

用法：
    python scripts/conviction_calibration.py --db /tmp/copy.db --out calib.md
    python scripts/conviction_calibration.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

# 分档边界（左闭右开）；最后一档右闭。
BUCKETS = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.0001)]
BUCKET_NAMES = ["[0.0,0.3)", "[0.3,0.5)", "[0.5,0.7)", "[0.7,1.0]"]
DISCLAIMER = "> 仅诊断，不构成业绩声明；样本少时勿据此下结论。"


def _bucket_index(conviction: float) -> int | None:
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= conviction < hi:
            return i
    return None


def _conviction(row: dict) -> float | None:
    """从 payload JSON 取 conviction；非法/缺失/非数值→None。"""
    p = row.get("payload")
    if not p:
        return None
    try:
        d = json.loads(p) if isinstance(p, str) else p
    except (json.JSONDecodeError, TypeError):
        return None
    c = d.get("conviction") if isinstance(d, dict) else None
    if isinstance(c, bool) or not isinstance(c, (int, float)):
        return None
    return float(c) if 0.0 <= c <= 1.0 else None


def load_rows(db_path: Path) -> list[dict]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute(
            """
            SELECT s.alpha, s.verdict, d.payload, d.pack, d.caller, d.symbol
            FROM settlements s LEFT JOIN decisions d ON d.decision_id = s.decision_id
            WHERE s.alpha IS NOT NULL AND s.verdict IN ('hit','miss')
            """
        )]
    finally:
        con.close()


def calibrate(rows: list[dict]) -> list[dict]:
    """按 conviction 分档聚合已结算 alpha。返回每档 {bucket,n,mean_alpha,hits}。"""
    agg: dict[int, list[tuple[float, int]]] = {}
    for r in rows:
        if r.get("alpha") is None:
            continue
        c = _conviction(r)
        if c is None:
            continue
        idx = _bucket_index(c)
        if idx is None:
            continue
        agg.setdefault(idx, []).append((float(r["alpha"]), 1 if r["verdict"] == "hit" else 0))
    out = []
    for i, name in enumerate(BUCKET_NAMES):
        pts = agg.get(i)
        if not pts:
            out.append({"bucket": name, "n": 0, "mean_alpha": None, "hits": 0})
            continue
        out.append({
            "bucket": name,
            "n": len(pts),
            "mean_alpha": sum(a for a, _ in pts) / len(pts),
            "hits": sum(h for _, h in pts),
        })
    return out


def render(rows: list[dict]) -> str:
    cal = calibrate(rows)
    L = ["# 投研 conviction 校准（L3）", "", DISCLAIMER, "",
         "| conviction 分档 | 样本 | mean_alpha | 命中 |", "|---|---|---|---|"]
    for c in cal:
        ma = "—" if c["mean_alpha"] is None else f"{c['mean_alpha']:+.2%}"
        L.append(f"| {c['bucket']} | {c['n']} | {ma} | {c['hits']}/{c['n']} |")
    total = sum(c["n"] for c in cal)
    L += ["", f"合计可校准样本：{total}（conviction=null 或 side=review 不计入）。"]
    return "\n".join(L)


def self_test() -> None:
    def row(alpha, verdict, conviction, side="buy"):
        payload = json.dumps({"conviction": conviction, "side": side})
        return {"alpha": alpha, "verdict": verdict, "payload": payload}
    rows = [
        row(0.05, "hit", 0.8), row(0.03, "hit", 0.75),   # 高档：均 +4%
        row(-0.02, "miss", 0.6), row(0.01, "hit", 0.55), # 中档
        row(-0.10, "miss", 0.2),                         # 低档
        row(0.9, "hit", None, side="review"),            # conviction null 不计
        {"alpha": None, "verdict": "hit", "payload": json.dumps({"conviction": 0.9})},  # alpha null 不计
    ]
    cal = {c["bucket"]: c for c in calibrate(rows)}
    hi = cal["[0.7,1.0]"]
    assert hi["n"] == 2 and abs(hi["mean_alpha"] - 0.04) < 1e-9, hi
    mid = cal["[0.5,0.7)"]
    assert mid["n"] == 2 and mid["hits"] == 1, mid
    lo = cal["[0.0,0.3)"]
    assert lo["n"] == 1 and lo["mean_alpha"] < 0, lo
    assert cal["[0.3,0.5)"]["n"] == 0, cal
    assert "仅诊断" in render(rows)
    print("self-test: passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, help="账本副本路径（只读）")
    ap.add_argument("--out", type=Path, help="markdown 输出路径")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        self_test()
        return 0
    if not a.db:
        ap.error("需要 --db 或 --self-test")
    md = render(load_rows(a.db))
    if a.out:
        a.out.write_text(md + "\n", encoding="utf-8")
        print(f"写入 {a.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
