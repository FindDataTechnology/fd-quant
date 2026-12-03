"""`merge_evidence_sets` 的四态：折叠 / 加后缀 / 二次撞名 / 同源矛盾报错。"""
from __future__ import annotations

import json

import pytest

from fd_quant.compute.base import ComputeError
from fd_quant.compute.evidence_merge import merge_evidence_sets

AS_OF = "2026-11-10"


def _ev(eid, value, source, *, unit="ratio", label=None, as_of=AS_OF):
    return {
        "evidence_id": eid,
        "label": label or eid,
        "value": value,
        "unit": unit,
        "as_of": as_of,
        "source": source,
    }


def test_same_id_same_value_folds_and_records_kept():
    out = merge_evidence_sets(
        [[_ev("a.b", 0.12, "fd-quant:compute_growth")],
         [_ev("a.b", 0.12, "fd-quant:compute_growth")]],
        as_of=AS_OF,
    )
    assert len(out["evidence"]) == 1
    assert out["renames"] == []
    assert out["counts"]["folded"] == 1
    assert out["counts"]["output_evidence"] == 1


def test_same_id_different_value_different_source_gets_suffix():
    out = merge_evidence_sets(
        [[_ev("a.b", 0.12, "fd-quant:compute_growth")],
         [_ev("a.b", 0.31, "fd-quant:compute_growth:alt")]],
        as_of=AS_OF,
    )
    ids = [e["evidence_id"] for e in out["evidence"]]
    assert ids[0] == "a.b"
    assert ids[1] != "a.b" and ids[1].startswith("a.b")
    assert len(out["renames"]) == 1
    r = out["renames"][0]
    assert r["original_id"] == "a.b"
    assert r["renamed_to"] == ids[1]
    # 值原样保留，不被折叠掉
    assert {e["value"] for e in out["evidence"]} == {0.12, 0.31}


def test_three_sets_and_second_collision_keeps_ids_unique():
    out = merge_evidence_sets(
        [[_ev("a.b", 0.12, "src-1")],
         [_ev("a.b", 0.31, "src-2")],
         [_ev("a.b", 0.77, "src-3")]],
        as_of=AS_OF,
    )
    ids = [e["evidence_id"] for e in out["evidence"]]
    assert len(ids) == 3
    assert len(set(ids)) == 3, f"ids not unique: {ids}"
    assert len(out["renames"]) == 2
    for r in out["renames"]:
        assert r["original_id"] == "a.b"


def test_same_source_contradiction_raises_and_names_the_id():
    with pytest.raises(ComputeError) as ei:
        merge_evidence_sets(
            [[_ev("a.b", 0.12, "fd-quant:compute_growth")],
             [_ev("a.b", 0.99, "fd-quant:compute_growth")]],
            as_of=AS_OF,
        )
    assert "a.b" in str(ei.value)


def test_duplicate_id_within_one_set_raises():
    with pytest.raises(ComputeError) as ei:
        merge_evidence_sets(
            [[_ev("a.b", 0.12, "src-1"), _ev("a.b", 0.31, "src-1")]],
            as_of=AS_OF,
        )
    assert "a.b" in str(ei.value)


def test_numeric_representation_is_canonical_not_raw_float():
    """`1000` 与 `1000.0` 是同一个数 ⇒ 折叠（不因字面量不同误判成两个矛盾读数）。"""
    out = merge_evidence_sets(
        [[_ev("x", 1000, "src-1")], [_ev("x", 1000.0, "src-1")]],
        as_of=AS_OF,
    )
    assert out["counts"]["output_evidence"] == 1
    assert out["counts"]["folded"] == 1



def test_output_is_byte_identical_offline():
    sets = [
        [_ev("a.b", 0.12, "src-1"), _ev("c.d", 5, "src-1")],
        [_ev("a.b", 0.31, "src-2")],
    ]
    a = json.dumps(merge_evidence_sets(sets, as_of=AS_OF), sort_keys=True, ensure_ascii=False)
    b = json.dumps(merge_evidence_sets(sets, as_of=AS_OF), sort_keys=True, ensure_ascii=False)
    assert a == b


def test_as_of_is_required():
    with pytest.raises(ComputeError, match="as_of"):
        merge_evidence_sets([], as_of=None)
