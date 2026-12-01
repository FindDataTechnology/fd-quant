"""线自描述端点 `/.well-known/line-manifest.json`——薄适配层。

实现与安全面（候选路径链、404/500 区分、缓存头、路由挂载）在
`fd_open_data_protocol.line_ops.wellknown`；本模块只把锚点钉在本仓
（`__file__`），并保留本地调用方与测试用到的模块级名字与返回形状。
"""

from __future__ import annotations

from pathlib import Path

from fd_open_data_protocol.line_ops import wellknown as _shared

WELL_KNOWN_PATH = _shared.WELL_KNOWN_PATH
ENV_MANIFEST_PATH = _shared.LINE_MANIFEST_ENV
CACHE_CONTROL = _shared.MANIFEST_CACHE_CONTROL

_ANCHOR = Path(__file__).resolve()


def manifest_candidates() -> list[Path]:
    return _shared.manifest_candidates(_ANCHOR)


def manifest_path() -> Path:
    return _shared.manifest_path(_ANCHOR)


def manifest_response() -> tuple[int, bytes, dict[str, str]]:
    """(status, body, headers)。headers 保持本地契约：不重复 content-type（由 Response 的 media_type 给）。"""
    status, body, extra = _shared.manifest_response(_ANCHOR)
    headers = {
        key.decode(): value.decode()
        for key, value in extra
        if key.lower() != b"content-type"
    }
    return status, body, headers


def register(mcp) -> None:
    _shared.register(mcp, anchor=_ANCHOR)
