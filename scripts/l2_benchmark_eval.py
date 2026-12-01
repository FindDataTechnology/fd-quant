#!/usr/bin/env python3
"""L2 自建中文基准评测（license-clean，openspec change: deepen-investment-research, 4.2/4.3/4.4）。

外部基准（OpenFinArena / BizFinBench）许可不明（无可见 LICENSE，见 reports/l1-coverage-and-l2-license），
故自建子集：实体—行业归属问答（可由 canonical 实体图确定性给参考答案）。
本脚本只做**批次评分**，不进入实时报告路径（4.4）。产物含题目集/参考答案/被测答案/读数，可复现。

用法：
    python scripts/l2_benchmark_eval.py --dataset d.json --answers a.json --out report.md
    python scripts/l2_benchmark_eval.py --self-test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DISCLAIMER = "> 仅诊断，衡量流程质量，不构成业绩声明；基准为自建、许可清晰，不含外部 benchmark。"


def score(dataset: dict, answers: dict) -> tuple[int, int, list[tuple[str, str, str, bool]]]:
    amap = {a.get("id"): a.get("answer") for a in (answers.get("answers") or [])}
    rows = []
    correct = 0
    for it in dataset.get("items") or []:
        got = amap.get(it["id"])
        ok = got is not None and str(got) == str(it["ref"])
        correct += int(ok)
        rows.append((it["id"], str(it["ref"]), "∅" if got is None else str(got), ok))
    return len(dataset.get("items") or []), correct, rows


def render(dataset: dict, answers: dict) -> str:
    total, correct, rows = score(dataset, answers)
    acc = correct / total if total else 0.0
    L = [f"# L2 自建中文基准 · 读数（{dataset.get('name','')} {dataset.get('version','')}）", "", DISCLAIMER, "",
         f"被测集：{answers.get('system_under_test','(未标注)')}", "",
         f"**准确率：{correct}/{total} = {acc:.1%}**", "",
         "| 题目 | 参考答案 | 被测答案 | 对 |", "|---|---|---|---|"]
    for qid, ref, got, ok in rows:
        L.append(f"| {qid} | {ref} | {got} | {'✓' if ok else '✗'} |")
    return "\n".join(L)


def self_test() -> None:
    ds = {"items": [{"id": "q1", "ref": "801780"}, {"id": "q2", "ref": "801180"}]}
    assert score(ds, {"answers": [{"id": "q1", "answer": "801780"}, {"id": "q2", "answer": "801180"}]})[:2] == (2, 2)
    assert score(ds, {"answers": [{"id": "q1", "answer": "x"}, {"id": "q2", "answer": "801180"}]})[:2] == (2, 1)
    assert score(ds, {"answers": []})[:2] == (2, 0)
    assert "仅诊断" in render(ds, {"answers": []})
    print("self-test: passed")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args(argv)
    if a.self_test:
        self_test()
        return 0
    if not (a.dataset and a.answers):
        ap.error("需要 --dataset 与 --answers，或 --self-test")
    ds = json.loads(a.dataset.read_text(encoding="utf-8"))
    ans = json.loads(a.answers.read_text(encoding="utf-8"))
    md = render(ds, ans)
    if a.out:
        a.out.write_text(md + "\n", encoding="utf-8")
        print(f"写入 {a.out}")
    else:
        print(md)
    _, correct, rows = score(ds, ans)
    return 0


if __name__ == "__main__":
    sys.exit(main())
