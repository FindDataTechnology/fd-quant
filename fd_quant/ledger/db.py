"""账本数据库后端：共享 PostgreSQL 优先，未配置时显式回退本地 SQLite。

隔离约定（与全局迁移协调 README 一致）：同一套系统只保留一个 PG 实例，
本组件用 ``role=fd_quant`` / ``database=fd_quant`` / ``schema=public`` 做逻辑隔离，
不另起实例。

选择规则
--------
- 设了环境变量 ``FD_QUANT_PG_URI``（非空）：连接共享 PG。
- 未设：回退到 ``FD_QUANT_LEDGER_DB`` 指向的 SQLite 文件（缺省当前工作目录下的
  ``fd_quant_ledger.db``），行为与改造前完全一致。

后端暴露的最小接口对齐 `sqlite3.Connection`：`execute / executescript /
executemany / commit / rollback / close / row_factory`；游标返回的行同时支持
下标（`row[0]`）与键名（`row["decision_id"]`）以及 `keys()` / `dict(row)`。
"""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

#: PG 连接串环境变量名（缺省回退 SQLite）。
PG_URI_ENV = "FD_QUANT_PG_URI"
#: SQLite 缺省文件名（零配置时落当前工作目录）。
DEFAULT_SQLITE_FILENAME = "fd_quant_ledger.db"


def pg_uri() -> str:
    """当前 PG 连接串（已 strip 空白）；未配置返回空串。"""
    return (os.environ.get(PG_URI_ENV) or "").strip()


def backend_name() -> str:
    """``postgresql`` 或 ``sqlite``（启动日志/排障用具名声明）。"""
    return "postgresql" if pg_uri() else "sqlite"


def is_pg() -> bool:
    return bool(pg_uri())


def default_sqlite_path() -> str:
    env = (os.environ.get("FD_QUANT_LEDGER_DB") or "").strip()
    return env or str(Path.cwd() / DEFAULT_SQLITE_FILENAME)


# --------------------------------------------------------------------------- #
# PG 幂等 DDL（CREATE ... IF NOT EXISTS，可无限重放；schema=public）
# --------------------------------------------------------------------------- #

PG_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS decisions (
        decision_id     TEXT PRIMARY KEY,
        caller          TEXT NOT NULL DEFAULT 'anonymous',
        record_kind     TEXT NOT NULL DEFAULT 'single'
                        CHECK (record_kind IN ('single', 'portfolio')),
        as_of           TEXT NOT NULL,
        symbol          TEXT,
        portfolio_key   TEXT,
        pack            TEXT NOT NULL,
        skill           TEXT NOT NULL,
        payload         TEXT NOT NULL,
        target_weights  TEXT,
        series_ref      TEXT,
        evidence        TEXT NOT NULL,
        status          TEXT NOT NULL CHECK (status IN ('pending', 'settled', 'superseded')),
        revises         TEXT REFERENCES decisions(decision_id),
        revision_seq    INTEGER NOT NULL CHECK (revision_seq >= 0),
        created_at      TEXT NOT NULL,
        subject_kind    TEXT,
        subject_key     TEXT,
        action          TEXT,
        preconditions   TEXT,
        settlement_spec TEXT,
        thesis          TEXT,
        CHECK (
            (revises IS NULL AND revision_seq = 0)
            OR (revises IS NOT NULL AND revision_seq > 0)
        ),
        CHECK (revises IS NULL OR revises <> decision_id),
        CHECK (
            (record_kind = 'single' AND symbol IS NOT NULL AND portfolio_key IS NULL)
            OR
            (record_kind = 'portfolio' AND portfolio_key IS NOT NULL AND symbol IS NULL)
        ),
        CHECK (
            (subject_kind IS NULL AND subject_key IS NULL AND action IS NULL)
            OR (subject_kind IS NOT NULL AND subject_key IS NOT NULL AND action IS NOT NULL)
        )
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_decisions_initial
        ON decisions (caller, record_kind, as_of, COALESCE(symbol, portfolio_key), pack, skill)
        WHERE revises IS NULL
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_decisions_revision
        ON decisions (caller, record_kind, as_of, COALESCE(symbol, portfolio_key), pack, skill,
                      revision_seq)
        WHERE revises IS NOT NULL
    """,
    "CREATE INDEX IF NOT EXISTS ix_decisions_symbol_as_of ON decisions (caller, symbol, as_of)",
    "CREATE INDEX IF NOT EXISTS ix_decisions_pack_skill ON decisions (caller, pack, skill)",
    "CREATE INDEX IF NOT EXISTS ix_decisions_kind ON decisions (caller, record_kind, as_of)",
    """
    CREATE TABLE IF NOT EXISTS settlements (
        decision_id           TEXT PRIMARY KEY REFERENCES decisions(decision_id),
        settled_at            TEXT NOT NULL,
        settlement_date       TEXT NOT NULL,
        rule_id               TEXT NOT NULL DEFAULT 'alpha_vs_benchmark'
                              CHECK (rule_id IN ('alpha_vs_benchmark', 'metric_threshold')),
        verdict               TEXT NOT NULL DEFAULT 'miss'
                              CHECK (verdict IN ('hit', 'miss', 'insufficient_data')),
        entry_price           DOUBLE PRECISION,
        exit_price            DOUBLE PRECISION,
        raw_return            DOUBLE PRECISION,
        benchmark_symbol      TEXT,
        benchmark_mapping     TEXT,
        benchmark_entry_price DOUBLE PRECISION,
        benchmark_exit_price  DOUBLE PRECISION,
        benchmark_return      DOUBLE PRECISION,
        alpha                 DOUBLE PRECISION,
        holding_days          INTEGER,
        metric_ref            TEXT,
        observed_value        DOUBLE PRECISION,
        comparator            TEXT,
        threshold             DOUBLE PRECISION,
        series_fingerprint    TEXT,
        reflection            TEXT,
        gap_kinds             TEXT,
        CHECK (
            (rule_id = 'alpha_vs_benchmark' AND alpha IS NOT NULL AND benchmark_symbol IS NOT NULL)
            OR
            (rule_id = 'metric_threshold' AND metric_ref IS NOT NULL AND verdict IS NOT NULL)
        ),
        CHECK (
            (verdict = 'insufficient_data' AND gap_kinds IS NOT NULL AND gap_kinds <> '')
            OR
            (verdict <> 'insufficient_data' AND gap_kinds IS NULL)
        )
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_settlements_date ON settlements (settlement_date)",
    """
    CREATE TABLE IF NOT EXISTS portfolio_settlements (
        decision_id       TEXT PRIMARY KEY REFERENCES decisions(decision_id),
        settled_at        TEXT NOT NULL,
        settlement_date   TEXT NOT NULL,
        raw_return        DOUBLE PRECISION NOT NULL,
        invested_weight   DOUBLE PRECISION NOT NULL,
        cash_weight       DOUBLE PRECISION NOT NULL,
        cash_return       DOUBLE PRECISION NOT NULL,
        benchmark_symbol  TEXT NOT NULL,
        benchmark_mapping TEXT NOT NULL,
        benchmark_return  DOUBLE PRECISION NOT NULL,
        alpha             DOUBLE PRECISION NOT NULL,
        holding_days      INTEGER NOT NULL,
        legs              TEXT NOT NULL,
        reflection        TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_portfolio_settlements_date ON portfolio_settlements (settlement_date)",
    """
    CREATE TABLE IF NOT EXISTS risk_thresholds (
        id           BIGSERIAL PRIMARY KEY,
        caller       TEXT NOT NULL,
        scope        TEXT NOT NULL DEFAULT 'default',
        thresholds   TEXT NOT NULL,
        reason       TEXT NOT NULL,
        recorded_at  TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_risk_thresholds_latest ON risk_thresholds (caller, scope, id)",
)


# --------------------------------------------------------------------------- #
# SQL 方言归一（SQLite 写法 → PG 可执行子集）
# --------------------------------------------------------------------------- #

_PRAGMA_RE = re.compile(r"^\s*PRAGMA\b", re.I)
_BEGIN_RE = re.compile(r"^\s*BEGIN\s+(IMMEDIATE|EXCLUSIVE|DEFERRED)?\s*$", re.I)
_COLLATE_RE = re.compile(r"\bCOLLATE\s+(NOCASE|BINARY)\b", re.I)
_INSERT_RE = re.compile(r"^\s*INSERT\s+INTO\s+([A-Za-z_][A-Za-z0-9_]*)", re.I)


def _replace_placeholders(sql: str) -> str:
    """把语句里字符串字面量/标识符之外的 ``?`` 占位符换成 psycopg 的 ``%s``。"""
    out: list[str] = []
    i = 0
    n = len(sql)
    in_str = False
    in_ident = False
    while i < n:
        ch = sql[i]
        if in_str:
            out.append(ch)
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    out.append(sql[i + 1])
                    i += 2
                    continue
                in_str = False
            i += 1
            continue
        if in_ident:
            out.append(ch)
            if ch == '"':
                in_ident = False
            i += 1
            continue
        if ch == "'":
            in_str = True
            out.append(ch)
        elif ch == '"':
            in_ident = True
            out.append(ch)
        elif ch == "?":
            out.append("%s")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def _normalize(sql: str) -> str:
    """归一为 PG 可执行语句；PRAGMA 返回空串（调用方跳过）。"""
    if _PRAGMA_RE.match(sql):
        return ""
    s = _COLLATE_RE.sub("", sql)
    if _BEGIN_RE.match(s.strip()):
        return "BEGIN"
    return _replace_placeholders(s)


def _split_list(expr: str) -> list[str]:
    """按顶层逗号拆分列名/值列表（尊重单引号字符串与括号深度）。"""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_str = False
    for ch in expr:
        if ch == "'":
            in_str = not in_str
        if ch == "(" and not in_str:
            depth += 1
        if ch == ")" and not in_str:
            depth -= 1
        if ch == "," and depth == 0 and not in_str:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_script(sql: str) -> list[str]:
    """按分号切 DDL 脚本（仅用于 IF NOT EXISTS 幂等 DDL；不解析复杂 PL/pgSQL）。"""
    parts: list[str] = []
    buf: list[str] = []
    in_str = False
    for ch in sql:
        if ch == "'":
            in_str = not in_str
        if ch == ";" and not in_str:
            stmt = "".join(buf).strip()
            if stmt:
                parts.append(stmt)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


# --------------------------------------------------------------------------- #
# 行包装（同时支持下标与键名）
# --------------------------------------------------------------------------- #


class _Row(Mapping):
    """`sqlite3.Row` 最小替身：键名/下标访问 + `keys()` + Mapping 协议。"""

    def __init__(self, names: Sequence[str], values: Sequence[Any]) -> None:
        self._names = list(names)
        self._values = list(values)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            return self._values[self._names.index(key)]
        return self._values[key]

    def __iter__(self):
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def keys(self) -> list[str]:
        return list(self._names)


class _EmptyCursor:
    lastrowid: Optional[int] = None
    rowcount = -1

    def fetchone(self) -> None:
        return None

    def fetchall(self) -> list[Any]:
        return []


class _PgCursor:
    """PG 游标包装：暴露 lastrowid / fetchone / fetchall / keys。"""

    def __init__(self, cursor: Any, lastrowid: Optional[int]) -> None:
        self._cur = cursor
        self._names = [d[0] for d in (cursor.description or [])]
        self.lastrowid = lastrowid

    @property
    def rowcount(self) -> int:
        return int(self._cur.rowcount)

    def keys(self) -> list[str]:
        return list(self._names)

    def fetchone(self) -> Optional[_Row]:
        row = self._cur.fetchone()
        return None if row is None else _Row(self._names, row)

    def fetchall(self) -> list[_Row]:
        return [_Row(self._names, r) for r in self._cur.fetchall()]


class _PgConnection:
    """PG 连接包装，对齐本服务用到的 sqlite3.Connection 子集。"""

    backend = "postgresql"

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self._pk_cache: Optional[dict[str, str]] = None
        #: 兼容 sqlite3.Connection.row_factory 赋值（PG 行类型由包装层固定）。
        self.row_factory: Any = None

    # -- 目录缓存 ----------------------------------------------------------- #

    def _primary_keys(self) -> dict[str, str]:
        if self._pk_cache is not None:
            return self._pk_cache
        cur = self._conn.execute(
            """
            SELECT c.table_name, c.column_name
            FROM information_schema.table_constraints t
            JOIN information_schema.constraint_column_usage c
              ON c.constraint_name = t.constraint_name
             AND c.table_schema = t.table_schema
            WHERE t.constraint_type = 'PRIMARY KEY'
              AND c.table_schema = 'public'
            """
        )
        pks: dict[str, str] = {}
        for table, column in cur.fetchall():
            pks.setdefault(table, column)
        self._pk_cache = pks
        return pks

    # -- 语句执行 ----------------------------------------------------------- #

    def _rewrite_insert(self, norm: str) -> tuple[str, Optional[str]]:
        """自增主键列传 NULL 时去掉该列（PG serial 不替 NULL 取序列），并补 RETURNING。"""
        m = re.match(
            r"^(\s*INSERT\s+INTO\s+)([A-Za-z_][A-Za-z0-9_]*)\s*\((.*?)\)"
            r"\s*VALUES\s*\((.*?)\)(.*)$",
            norm, re.I | re.S,
        )
        if not m:
            return norm, None
        table = m.group(2)
        pk = self._primary_keys().get(table)
        if not pk:
            return norm, None
        cols = _split_list(m.group(3))
        vals = _split_list(m.group(4))
        rest = m.group(5)
        kept_cols: list[str] = []
        kept_vals: list[str] = []
        for col, val in zip(cols, vals):
            if col == pk and val.upper() == "NULL":
                continue  # 省略自增列 → 走序列默认值
            kept_cols.append(col)
            kept_vals.append(val)
        new_sql = (f"{m.group(1)}{table} ({', '.join(kept_cols)})"
                   f" VALUES ({', '.join(kept_vals)}){rest}")
        if not re.search(r"\bRETURNING\b", new_sql, re.I):
            new_sql = f"{new_sql.rstrip().rstrip(';')} RETURNING {pk}"
        return new_sql, pk

    def execute(self, sql: str, params: Optional[Sequence[Any]] = None) -> Any:
        norm = _normalize(sql)
        if not norm:
            return _EmptyCursor()
        if _BEGIN_RE.match(norm):
            # psycopg 非 autocommit 下首条语句已隐式开事务；重复显式 BEGIN 会报错，
            # 仅在连接空闲时发 BEGIN。
            if int(self._conn.info.transaction_status) == 0:
                self._conn.execute("BEGIN")
            return _EmptyCursor()
        pk: Optional[str] = None
        if _INSERT_RE.match(norm):
            norm, pk = self._rewrite_insert(norm)
        cur = self._conn.execute(norm, tuple(params) if params is not None else None)
        lastrowid: Any = None
        if pk is not None:
            row = cur.fetchone()
            lastrowid = row[0] if row else None
        return _PgCursor(cur, lastrowid)

    def executemany(self, sql: str, seq: Sequence[Sequence[Any]]) -> None:
        norm = _normalize(sql)
        if not norm:
            return
        self._conn.executemany(norm, [tuple(p) for p in seq])

    def executescript(self, sql: str) -> None:
        for stmt in _split_script(sql):
            norm = _normalize(stmt)
            if norm:
                self._conn.execute(norm)

    # -- 事务 / 生命周期 ---------------------------------------------------- #

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "_PgConnection":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# 连接工厂
# --------------------------------------------------------------------------- #


def connect(db_path: Optional[str] = None) -> Any:
    """打开数据库连接。

    PG 已配置时返回 PG 包装连接；否则返回原生 `sqlite3.Connection`（row_factory
    已设为 `sqlite3.Row`，与历史行为一致）。
    """
    uri = pg_uri()
    if uri:
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - 依赖缺失时响亮失败
            raise RuntimeError(
                "FD_QUANT_PG_URI 已配置但缺少 psycopg 驱动；请在服务依赖中安装 "
                "psycopg[binary]。"
            ) from exc
        conn = psycopg.connect(uri, autocommit=False)
        pg = _PgConnection(conn)
        _ensure_pg_schema(pg)
        return pg

    path = db_path or default_sqlite_path()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    return con


def _ensure_pg_schema(pg: _PgConnection) -> None:
    """幂等建表/索引（PG 路径的 schema 落点；SQLite 路径走 store 自身迁移）。"""
    for stmt in PG_SCHEMA_STATEMENTS:
        pg.execute(stmt)
    pg.commit()
