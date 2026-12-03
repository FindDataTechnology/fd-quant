"""evidence 集合并去重：把多次工具调用的 evidence 合成一份可解引用的证据集。

`evidence_id` 只在**单次响应内**唯一（契约层纪律）。多档流程（投委会 / 投研）要把
多份产出合并时，同一算子被连调会返回同名 id，合并后"引用可解"退化为"解得出来但
不知道是哪一条"。本模块把这个确定性的去重规则从技能文本下沉为代码。

规则（`openspec/specs/quant-compute-plane`「evidence 集合并去重工具」）：

- 同 id、四元组 `(value, unit, as_of, source)` 全等 → 折叠为一条，`kept` 计数递增；
- 同 id、值不同、**同一 source** → 调用方缺陷（同一来源给出两个矛盾的读数），
  **报错**而不是加后缀：把数据缺陷洗成命名差异会让它再也不会被发现；
- 同 id、值不同、**不同 source** → 合法多档场景，保留先出现者，其余按
  `rename_strategy` 加后缀并逐条记入 `renames`。

离线、零外部依赖；相等判定用规范化字符串，不裸比浮点（`1000` 与 `1000.0` 必须相等）。
"""
from __future__ import annotations

import json
from decimal import Decimal, InvalidOperation
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from . import ToolSpec
from .base import ComputeError, EvidenceBuilder, result_envelope

GROUP = "evidence_operators"

#: 四元组里参与相等判定的字段。`label` 不参与：它只是给人看的，不构成"同一个数"。
_KEY_FIELDS = ("value", "unit", "as_of", "source")


def _canon(v: Any) -> str:
    """规范化字面量：`1000` 与 `1000.0` 判为同一个数，`0.1+0.2` 的末位差异不算两个值。

    为什么不裸比 float：两条 evidence 的 value 来自不同工具序列化后的 JSON，
    `1000` 与 `1000.0` 是同一个数的两种写法，而 `0.1+0.2` 与 `0.3` 只差末位。
    用 Decimal 的归一化表示消掉这两种"写法差异"，把判定还给数值语义本身。
    """
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (int, float)):
        try:
            return str(Decimal(repr(v)).normalize())
        except (InvalidOperation, ValueError):
            return repr(v)
    return json.dumps(v, sort_keys=True, ensure_ascii=False, default=str)


def _quadruple(ev: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (
        _canon(ev.get("value")),
        _canon(ev.get("unit")),
        _canon(ev.get("as_of")),
        _canon(ev.get("source")),
    )


def _require_id(ev: Any, where: str) -> str:
    if not isinstance(ev, Mapping):
        raise ComputeError(f"{where}: every evidence entry must be an object, got {type(ev).__name__}")
    eid = ev.get("evidence_id")
    if not isinstance(eid, str) or not eid.strip():
        raise ComputeError(f"{where}: evidence entry has no non-empty `evidence_id`")
    return eid


def _suffixed(eid: str, strategy: str, idx: int, taken: set[str]) -> str:
    """`<id><strategy><set_index>`；二次撞名时递增 `__n` 直到不撞。

    `strategy` 是调用方给的，用 `__2`/`_s2` 都行；这里只保证**唯一**，
    不替调用方规定形状。
    """
    base = f"{eid}{strategy}{idx}"
    if base not in taken:
        return base
    n = 2
    while f"{base}__{n}" in taken:
        n += 1
    return f"{base}__{n}"


def merge_evidence_sets(
    sets: Sequence[Sequence[Mapping[str, Any]]],
    *,
    as_of: str,
    rename_strategy: str = "__set",
) -> dict:
    """把多份 evidence 数组合并成一份，id 全局唯一且有据可查。

    Input: sets —— 证据数组的序列，第 i 份的下标 i 用作后缀里的 set 编号；
      as_of —— 口径日（必填，计算面统一纪律）；
      rename_strategy —— 后缀模板，默认 `__set`，最终 id 形如 `<原 id>__set<i>`。

    Returns: 字典，含
      evidence —— 合并后的证据集（每条六字段，id 在输出内唯一）；
      renames —— 重命名清单，每条 `{original_id, renamed_to, kept, occurrences}`；
        `kept` 是同一 id 下四元组全等被折叠掉的条数，`occurrences` 是该 id
        在原输入里出现的总次数；
      counts —— `{input_sets, input_evidence, output_evidence, folded, renamed}`。

    同 id 不同值且同 source ⇒ 抛 `ComputeError` 并点名该 id（不掩盖调用方缺陷）。
    同输入逐字节同输出：无随机源、无时间依赖、排序稳定。
    """
    if not isinstance(as_of, str) or len(as_of) < 10:
        raise ComputeError("as_of 必填（ISO 日期），合并证据集需要显式口径日")
    if not isinstance(sets, Sequence) or isinstance(sets, (str, bytes)):
        raise ComputeError("sets must be a sequence of evidence arrays")
    if not isinstance(rename_strategy, str) or rename_strategy == "":
        raise ComputeError("rename_strategy must be a non-empty string")

    builder = EvidenceBuilder("merge_evidence_sets", as_of)
    out: list[dict[str, Any]] = []
    taken: set[str] = set()
    #: id → 首次出现时的四元组与来源
    first: dict[str, tuple[tuple[str, str, str, str], Mapping[str, Any]]] = {}
    kept: dict[str, int] = {}
    occurrences: dict[str, int] = {}
    renames: list[dict[str, Any]] = []

    for set_idx, one in enumerate(sets):
        if not isinstance(one, Sequence) or isinstance(one, (str, bytes)):
            raise ComputeError(f"sets[{set_idx}] must be an evidence array")
        seen_here: dict[str, tuple[str, str, str, str]] = {}
        for entry in one:
            eid = _require_id(entry, f"sets[{set_idx}]")
            quad = _quadruple(entry)
            occurrences[eid] = occurrences.get(eid, 0) + 1
            # 同一份输入内同 id 不同值：调用方缺陷，报错。同值重复折叠即可。
            if eid in seen_here:
                if seen_here[eid] != quad:
                    raise ComputeError(
                        f"duplicate evidence_id {eid!r} within sets[{set_idx}] with "
                        f"different (value, unit, as_of, source) — one response must not "
                        f"contain two contradictory readings under the same id"
                    )
                kept[eid] = kept.get(eid, 0) + 1
                continue
            seen_here[eid] = quad

            prior = first.get(eid)
            if prior is None:
                first[eid] = (quad, entry)
                taken.add(eid)
                out.append(dict(entry))
                continue

            prior_quad, prior_entry = prior
            if prior_quad == quad:
                kept[eid] = kept.get(eid, 0) + 1
                continue

            # 值不同：同 source 是缺陷，不同 source 才是这次合并要处理的场景。
            if _canon(entry.get("source")) == _canon(prior_entry.get("source")):
                raise ComputeError(
                    f"evidence_id {eid!r} has two different values from the SAME source "
                    f"{entry.get('source')!r} — that is a defect in the producing tool, not a "
                    f"naming collision; fix the source rather than merging around it"
                )
            new_id = _suffixed(eid, rename_strategy, set_idx, taken)
            taken.add(new_id)
            renamed = dict(entry)
            renamed["evidence_id"] = new_id
            out.append(renamed)
            renames.append({
                "original_id": eid,
                "renamed_to": new_id,
                "kept": kept.get(eid, 1),
                "occurrences": occurrences[eid],
            })

    for ev in out:
        builder.add(ev.get("label") or ev["evidence_id"], ev.get("value"), unit=ev.get("unit"))

    return result_envelope("merge_evidence_sets", as_of, None, builder, {
        "evidence": out,
        "renames": renames,
        "counts": {
            "input_sets": len(sets),
            "input_evidence": sum(len(s) for s in sets),
            "output_evidence": len(out),
            "folded": sum(kept.values()),
            "renamed": len(renames),
        },
    })


TOOLS: list[ToolSpec] = [
    ToolSpec("merge_evidence_sets", GROUP, merge_evidence_sets),
]

#: 跨族 conformance 门要求"快照型工具"（签名含 Mapping 输入）声明一组完整合法 kwargs。
SAMPLES: dict[str, dict] = {
    "merge_evidence_sets": {
        "as_of": "2026-11-10",
        "sets": [
            [{"evidence_id": "compute_growth.revenue", "label": "revenue growth",
              "value": 0.12, "unit": "ratio", "as_of": "2026-11-10",
              "source": "fd-quant:compute_growth"}],
            [{"evidence_id": "compute_growth.revenue", "label": "revenue growth",
              "value": 0.12, "unit": "ratio", "as_of": "2026-11-10",
              "source": "fd-quant:compute_growth"}],
        ],
    },
}
