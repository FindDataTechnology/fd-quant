#!/usr/bin/env python3
"""L1 本体 grounding 标注（openspec change: deepen-investment-research, 2.3/2.4）。

对报告里的「关系型断言」在本体图上求边，产出 grounding 段：
- 已证实：断言命中一条边 → 带 edge provenance（source/relation/target + as_of）。
- 未证实：本体图上求不到边 → 单列；**缺边不判错、不阻断**（只标注）。

边由调用方从实体图导出（本脚本不连库，纯函数，便于 self-test 与断网复现）。
用法：
    python scripts/grounding_annotate.py --claims c.json --edges e.json --out g.md
    python scripts/grounding_annotate.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def annotate(claims: list[dict], edges: list[dict]) -> dict:
    index = {(e["source"], e["relation"], e["target"]): e for e in edges}
    confirmed, unconfirmed = [], []
    for c in claims:
        key = (str(c["subject"]), c["relation"], str(c["object"]))
        e = index.get(key)
        if e:
            confirmed.append({"claim": c, "edge": e})
        else:
            unconfirmed.append(c)
    return {"confirmed": confirmed, "unconfirmed": unconfirmed,
            "n": len(claims), "n_confirmed": len(confirmed), "n_unconfirmed": len(unconfirmed)}


def render(claims: list[dict], edges: list[dict], as_of: str) -> str:
    r = annotate(claims, edges)
    L = [f"## grounding 标注（本体图求边，as_of {as_of}）", "",
         f"已证实 {r['n_confirmed']} / 未证实 {r['n_unconfirmed']} / 共 {r['n']}。缺边不判错、不阻断交付。", ""]
    L.append("### 已证实（带本体 id / 边类型 / 时效）")
    if r["confirmed"]:
        for x in r["confirmed"]:
            c, e = x["claim"], x["edge"]
            L.append(f"- [{c['id']}] {c['subject']} --{c['relation']}--> {c['object']}"
                     f" ｜本体: {e.get('provenance','entity_graph')} ｜as_of: {e.get('as_of', as_of)}")
    else:
        L.append("- （无）")
    L.append("")
    L.append("### 未证实（单列，非错误）")
    if r["unconfirmed"]:
        for c in r["unconfirmed"]:
            L.append(f"- [{c['id']}] {c['subject']} --{c['relation']}--> {c['object']}（本体图未求到边）")
    else:
        L.append("- （无）")
    return "\n".join(L)


def self_test() -> None:
    edges = [{"source": "600519", "relation": "belongs_to", "target": "801120",
              "provenance": "entity_graph", "as_of": "2026-12-01"}]
    claims = [{"id": "c1", "subject": "600519", "relation": "belongs_to", "target": "801120", "object": "801120"},
              {"id": "c2", "subject": "600519", "relation": "belongs_to", "target": "999999", "object": "999999"}]
    r = annotate(claims, edges)
    assert r["n_confirmed"] == 1 and r["n_unconfirmed"] == 1
    md = render(claims, edges, "2026-12-01")
    assert "已证实 1" in md and "未证实 1" in md and "不判错" in md
    print("self-test: passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--claims", type=Path)
    ap.add_argument("--edges", type=Path)
    ap.add_argument("--as-of", default="2026-12-01")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        self_test()
        return 0
    if not (a.claims and a.edges):
        ap.error("需要 --claims 与 --edges，或 --self-test")
    claims = json.loads(a.claims.read_text(encoding="utf-8"))
    edges = json.loads(a.edges.read_text(encoding="utf-8"))
    md = render(claims, edges, a.as_of)
    if a.out:
        a.out.write_text(md + "\n", encoding="utf-8")
        print(f"写入 {a.out}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
