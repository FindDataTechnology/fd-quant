#!/usr/bin/env python3
"""决策闭环探针（openspec change: close-first-decision-loop, tasks 1.x）。

**它判的不是"实现是否符合规格"，而是"这条链是否真的通过电"。** 既有各道闸门
（contract e2e、settlement e2e、price_caliber_gate、allowTools 实探）检验的都是
前者；2026-11-13 在生产实测到的状态是：全部为绿，而账本 `decisions = 0`、
`settlements = 0`——一条记录都没有。没有任何一条判据会因此变红，这就是本探针存在的理由。

四条判据（缺一不可）：

1. **存在性**——账本里有 `verdict ∈ {hit, miss}` 的结算。`insufficient_data` 不计入：
   它表达"没能定论"，与"闭环跑通"是相反的结论。
2. **新鲜度**——最近 N 天有新落账。超期报「链路停摆」，不是「本期无新决策」——
   这两句对运维是相反的指令（一个要修，一个可以不管）。
3. **可归因**——每条已结算记录能解析出 pack / skill / record_kind。空则无法回答
   "这个结论是哪份方法的产出"，命中率就失去主语。
4. **水位**——账本涉及标的的价格是否足够新。这条**独立于**"多路是否指向同一来源"：
   三路一致地指向同一个 8 周前的源时，口径判据为绿而数据不可用（2026-11-13 实测
   的正是这个形态）。三态输出：`ok` / `violation` / `unavailable`——拿不到语义库时
   报 `unavailable`，**不计为通过**。

只读：只发 SELECT，不建表、不写行、不落缓存、不写报告文件。全部输出走标准输出。

退出码（四态，`--json` 里对应 `state`）：

    0 = ok            四项判据通过（水位未判定时会在输出里注明）
    1 = violation     有违规
    2 = cannot_run    跑不起来（账本不可达 / 参数非法）
    3 = not_started   **一条落账都没有**——不是失败，也不是通过，是还没有基线

`not_started` 单独成一态，是因为它不该被塞进任何一边：当成失败，闸就常年红最后没人看；
当成通过，那条线死了也没人知道。它还缺一层含义——**没有基线就没有"回归"可言**，
所以存在性/新鲜度/水位三判据在无落账时全部标"未判定"而不是"通过"（空集合上的通过是空真）。
需要把"没开始"当失败用的场合（例如本应已有真实使用的环境）加 `--strict`。

用法：

    python scripts/decision_loop_probe.py
    python scripts/decision_loop_probe.py --json
    python scripts/decision_loop_probe.py --mode drill --db /tmp/drill.db
    python scripts/decision_loop_probe.py --days 30 --max-stale-days 10
    FD_OPEN_DATA_DSN=postgresql://... python scripts/decision_loop_probe.py   # 带水位判据

演练与生产分档（design D2）：`pack` 以 `drill:` 开头的是演练记录。默认 `--mode
production` **排除**它们（演练数据进客户命中率就是污染），`--mode drill` 只看它们。
P0 验收走 drill 档；production 档在第一个真实客户落账前是 `not_started`（退出码 3，
带 `--strict` 才是 1）——那表达的是"这条线还没有真实使用"，**不是**"它坏了"。
两者对运维是相反的指令：一个要去找调用方，一个要去修已经跑起来的东西。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

#: 默认库路径与账本同源：先 `FD_QUANT_LEDGER_DB`，再工作目录下的单文件。
DEFAULT_DB_FILENAME = "fd_quant_ledger.db"

#: 演练记录的 pack 前缀（design D2）。写进契约常量，不靠调用方自觉。
DRILL_PREFIX = "drill:"

#: 语义库 DSN 的候选环境变量名（与 fd-open-data-mcp / paper-trading 部署一致）。
SEMANTIC_DSN_ENVS = ("FD_OPEN_DATA_DSN", "FD_OPEN_DATA_MCP_DATABASE_URL")

#: A 股决策的读数在通道 B（DAAS 的 scraw_<code>_daily），语义库的 price.close 族
#: 已按政策废弃且会长期陈旧。水位判据取两路中较新的一路：语义库有的用它，
#: 没有或更旧的用 DAAS。判据要问的是"价格够不够新"，不是"哪一路在供数"。
DAAS_MCP_URL_ENV = "DAAS_MCP_URL"
DAAS_MCP_DEFAULT = "http://fd-daas-mcp:8311/mcp"

#: 闭环判据认为"有结论"的 verdict 集合。
DECIDED_VERDICTS = ("hit", "miss")

#: 策略 ↔ 概念的匹配谓词。**`crawl_policies.concept_ids` 是 `jsonb`，不是数组。**
#:
#: 2026-11-15 实历：实际打库时 `concept_ids && %s::text[]` 直接报
#: `operator does not exist: jsonb && text[]` —— 也就是说 `--attribution` 这条供给归因
#: **在生产上一次都没跑通过**，而它恰恰是本 change 第 4.4 项要引用的那条判据。
#: 两个看起来更简单的写法也都不对（同一时刻在活库上实测）：
#:   * `concept_ids ?| array['378']` / `? '378'` → 对 `[378,379]` 返回 **false**
#:     （`?` 家族匹配的是**字符串**元素/键，不匹配数字）；
#:   * `concept_ids @> '[378]'::jsonb` → 能命中，但那是**包含**语义（全都要在），
#:     而这里要的是**任一命中**（`&&` 的语义）。
#: 只有把数组元素摊成文本再比才对，且**不做数值强转**——元素若是脏数据，
#: `::bigint` 会让整条归因崩掉（与 `parse_ts` 对坏时间戳返回 None 同一条纪律：
#: 巡检工具的输入坏了，要报"判不出"，不能自己崩）。
POLICY_CONCEPT_MATCH_SQL = (
    " WHERE enabled"
    "   AND jsonb_typeof(concept_ids) = 'array'"
    "   AND EXISTS ("
    "         SELECT 1 FROM jsonb_array_elements_text(concept_ids) AS elem"
    "          WHERE elem.value = ANY(%s::text[])"
    "       )"
)

#: `policy_runs.status` 里**算作派发失败**的取值。
#:
#: `stalled` 是 unblock-silent-dispatch-stalls 引入的终态：执行侧从未上报终态、行超过
#: 年龄上限后被回收器关掉。**它不是成功，也不是"没发生过"**——对供给而言它与 `failed`
#: 同一族（派发跑了，数据没来）。2026-11-15 实测：补上这个状态之前，stock 族近 5 次运行
#: 是 `[stalled, stalled, failed, failed, failed]`，"全部失败"判不出来，最后落到
#: `zero_yield` ⇒ 词表里那句「策略在跑且报成功」把一个连续失败/卡死多日的族说成了正常。
#: 这是「闭集只被断言、不被驱动就会漂移」的又一例：新状态进了库，判据词表没跟着学。
FAILED_RUN_STATUSES = ("failed", "stalled")

#: **不是运行**的状态，不进 `recent` 窗口。
#:
#: `skipped` 是单飞跳过留下的记录（unblock-silent-dispatch-stalls task 3.1/3.3）：它证明
#: "这一跳被谁挡住了"，但它既不是尝试也不是产出。让它参与判断会把「连续 5 跳被挡住」
#: 读成「最近跑了 5 次」，从而把阻塞藏进 `zero_yield`。
NON_RUN_STATUSES = ("skipped",)


def _judgeable_runs(runs: Sequence[dict]) -> list[dict]:
    """只留真正的运行（去掉 `skipped` 这类"记录"），保持库里的时间序。"""
    return [r for r in runs if r.get("status") not in NON_RUN_STATUSES]


@dataclass
class Violation:
    code: str
    judgment: str
    detail: str
    fix: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def line(self) -> str:
        return (
            f"[{self.judgment}] {self.code}: {self.detail}\n"
            f"    修法: {self.fix}"
        )


@dataclass
class Report:
    mode: str
    db_path: str
    checked: dict[str, Any] = field(default_factory=dict)
    violations: list[Violation] = field(default_factory=list)
    #: 「从未通电」：账本里一条落账都没有。它不是违规，是**还没开始**——
    #: 没有基线就没有"回归"可言。这个状态必须与"通过"和"违规"都分开表达，
    #: 否则要么永远红（没人再看），要么静默绿（死了也不知道）。
    not_started: bool = False
    not_started_reason: str = ""

    @property
    def ok(self) -> bool:
        return not self.violations

    @property
    def state(self) -> str:
        """`ok` / `violation` / `not_started`——三态，不互相冒充。"""
        if self.violations:
            return "violation"
        if self.not_started:
            return "not_started"
        return "ok"

    def add(self, v: Violation) -> None:
        self.violations.append(v)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "state": self.state,
            "not_started": self.not_started,
            "not_started_reason": self.not_started_reason or None,
            "mode": self.mode,
            "db_path": self.db_path,
            "violation_count": len(self.violations),
            "violations": [
                {
                    "code": v.code,
                    "judgment": v.judgment,
                    "detail": v.detail,
                    "fix": v.fix,
                    "evidence": v.evidence,
                }
                for v in self.violations
            ],
            "checked": self.checked,
        }


# ── 账本读取（只读、短连接）──────────────────────────────────


def resolve_db_path(explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    env = (os.environ.get("FD_QUANT_LEDGER_DB") or "").strip()
    if env:
        return Path(env).expanduser()
    return Path.cwd() / DEFAULT_DB_FILENAME


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    """只读连接：`mode=ro` 让"探针不该写"成为驱动层的事实，而不是纪律。"""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=5.0)
    con.row_factory = sqlite3.Row
    return con


def _mode_filter(mode: str) -> tuple[str, tuple[Any, ...]]:
    """把 mode 翻成 SQL 片段。演练/生产互斥，`all` 不过滤。"""
    if mode == "drill":
        return " AND d.pack LIKE ?", (f"{DRILL_PREFIX}%",)
    if mode == "production":
        return " AND d.pack NOT LIKE ?", (f"{DRILL_PREFIX}%",)
    return "", ()


def load_ledger(db_path: Path, mode: str) -> dict:
    """读一次账本，把四条判据需要的原料都取出来（一次快照，避免判据之间自相矛盾）。"""
    con = _connect_ro(db_path)
    try:
        where, params = _mode_filter(mode)
        decided = con.execute(
            "SELECT COUNT(*) AS n FROM decisions d JOIN settlements s"
            " ON s.decision_id = d.decision_id"
            f" WHERE s.verdict IN ('hit','miss'){where}",
            params,
        ).fetchone()["n"]
        insufficient = con.execute(
            "SELECT COUNT(*) AS n FROM decisions d JOIN settlements s"
            " ON s.decision_id = d.decision_id"
            f" WHERE s.verdict = 'insufficient_data'{where}",
            params,
        ).fetchone()["n"]
        totals = con.execute(
            "SELECT COUNT(*) AS decisions FROM decisions d WHERE 1=1" + where, params
        ).fetchone()
        settlements = con.execute(
            "SELECT COUNT(*) AS n FROM decisions d JOIN settlements s"
            f" ON s.decision_id = d.decision_id WHERE 1=1{where}",
            params,
        ).fetchone()["n"]
        last_created = con.execute(
            "SELECT MAX(d.created_at) AS last FROM decisions d WHERE 1=1" + where, params
        ).fetchone()["last"]
        # 可归因：已结算记录里 pack / skill / record_kind 任一为空的行。
        unattributable = con.execute(
            "SELECT d.decision_id, d.pack, d.skill, d.record_kind"
            " FROM decisions d JOIN settlements s ON s.decision_id = d.decision_id"
            f" WHERE (d.pack IS NULL OR TRIM(d.pack) = ''"
            f" OR d.skill IS NULL OR TRIM(d.skill) = ''"
            f" OR d.record_kind IS NULL OR TRIM(d.record_kind) = ''){where}",
            params,
        ).fetchall()
        # `gap_kinds` 是 close-first-decision-loop 新加的列。**探针必须能读旧账本**：
        # 它最该能跑的时刻正是"迁移还没上/刚回滚"的时候，那时这张表没有该列。
        # 缺列就跳过缺口统计并显式标注——不能因此整体退出（那会把"读不了"伪装成"跑不起来"）。
        scols = {r[1] for r in con.execute("PRAGMA table_info(settlements)")}
        has_gap_column = "gap_kinds" in scols
        gap_rows = (
            con.execute(
                "SELECT s.gap_kinds AS gap_kinds, COUNT(*) AS n FROM decisions d"
                " JOIN settlements s ON s.decision_id = d.decision_id"
                " WHERE s.verdict = 'insufficient_data'" + where
                + " GROUP BY 1 ORDER BY 2 DESC",
                params,
            ).fetchall()
            if has_gap_column
            else []
        )
        subjects = con.execute(
            "SELECT DISTINCT d.symbol AS symbol FROM decisions d"
            " WHERE d.symbol IS NOT NULL AND TRIM(d.symbol) <> ''" + where,
            params,
        ).fetchall()
        # 到期仍未结算的积压：只报数，不参与四态退出码（review/hold 无方向，
        # 长期 pending 是合法的；把它算成违规会让这条线常年红而被无视）。
        cutoff = (dt.date.today() - dt.timedelta(days=10)).isoformat()
        pending_total = con.execute(
            "SELECT COUNT(*) AS n FROM decisions d WHERE d.status = 'pending'" + where,
            params,
        ).fetchone()["n"]
        overdue_pending = con.execute(
            "SELECT COUNT(*) AS n FROM decisions d WHERE d.status = 'pending'"
            " AND d.as_of < ?" + where,
            (*params, cutoff),
        ).fetchone()["n"]
        return {
            "decided": int(decided),
            "insufficient": int(insufficient),
            "decisions": int(totals["decisions"]),
            "settlements": int(settlements),
            "last_created_at": last_created,
            "unattributable": [dict(r) for r in unattributable],
            "gap_counts": {r["gap_kinds"]: int(r["n"]) for r in gap_rows},
            "gap_column_present": has_gap_column,
            "subjects": [r["symbol"] for r in subjects],
            "pending_total": int(pending_total),
            "overdue_pending": int(overdue_pending),
            "overdue_cutoff": cutoff,
        }
    finally:
        con.close()


# ── 判据 1-3：账本自身 ───────────────────────────────────────


def judge_existence(rep: Report, snap: dict, *, strict: bool = False) -> None:
    # 「一条落账都没有」与「落了账但都没能定论」是两件事，处置方向相反：
    # 前者是入口没通电（查调度与调用方），后者是结算口径缺料（查基准/价格）。
    # 混成一个 LOOP_NEVER_CLOSED 会让值班的人分不清该修哪一头。
    if snap["decisions"] == 0 and snap["settlements"] == 0:
        rep.not_started = True
        rep.not_started_reason = (
            f"该档（mode={rep.mode}）账本一条落账都没有（decisions=0, settlements=0）"
        )
        rep.checked["existence"] = {
            "ok": False,
            "state": "not_started",
            "decided": 0,
            "decisions": 0,
            "settlements": 0,
        }
        if strict:
            # 严格档：把"没开始"也当失败。用于"本应已有真实使用"的场合。
            rep.add(
                Violation(
                    code="NOT_STARTED",
                    judgment="存在性",
                    detail=rep.not_started_reason + "；--strict 下判为失败",
                    fix=(
                        "确认落账入口（record_decision）是否被任何岗位/技能调用；"
                        "只有落账才会产生基线，此后停摆才可能被判为回归"
                    ),
                )
            )
        return
    if snap["decided"] > 0:
        rep.checked["existence"] = {"ok": True, "decided": snap["decided"]}
        return
    rep.checked["existence"] = {
        "ok": False,
        "decided": 0,
        "insufficient": snap["insufficient"],
        "decisions": snap["decisions"],
        "settlements": snap["settlements"],
    }
    detail = (
        f"账本 {snap['decisions']} 条决策 / {snap['settlements']} 条结算行，"
        f"其中 verdict∈{{hit,miss}} 为 0"
    )
    if snap["insufficient"]:
        detail += f"（{snap['insufficient']} 条为 insufficient_data，不算闭合）"
    rep.add(
        Violation(
            code="LOOP_NEVER_CLOSED",
            judgment="存在性",
            detail=detail,
            fix=(
                "先用不依赖基准序列的口径结一笔：rule_id='metric_threshold'"
                "（见 scripts/close_first_decision_drill.py 的演练形态），"
                "再查该方法为何在生产没被调用"
            ),
            evidence={"insufficient": snap["insufficient"]},
        )
    )


def judge_overdue(rep: Report, snap: dict) -> None:
    """到期未结算计数：只报可见，不参与退出码。

    review/hold 没有方向，长期 pending 是纪律要求；把它们算成违规会让探针
    常年红，最后没人看。真正该被看见的是"数量在涨"，所以每次输出都带上。
    """
    rep.checked["overdue_pending"] = {
        "pending": snap["pending_total"],
        "overdue": snap["overdue_pending"],
        "cutoff": snap["overdue_cutoff"],
        "note": "visibility only; review/hold stay pending by design",
    }


def judge_freshness(rep: Report, snap: dict, *, now: dt.datetime, days: int) -> None:
    if rep.not_started:
        # 没有基线，"停摆"无从谈起。硬要判就会把"还没开始"写成"已经坏了"。
        rep.checked["freshness"] = {
            "ok": False,
            "judged": False,
            "reason": "账本无任何落账，新鲜度无基线可比",
            "days": days,
        }
        return
    last = snap["last_created_at"]
    if not last:
        rep.checked["freshness"] = {"ok": False, "last_created_at": None, "days": days}
        rep.add(
            Violation(
                code="NO_DECISIONS_AT_ALL",
                judgment="新鲜度",
                detail=f"该档（mode={rep.mode}）下没有任何落账记录，无法判断链路是否在跑",
                fix="确认落账入口（record_decision）是否被任何岗位/技能调用",
            )
        )
        return
    try:
        last_dt = dt.datetime.fromisoformat(str(last).replace("Z", "+00:00"))
    except ValueError:
        rep.checked["freshness"] = {"ok": False, "last_created_at": last, "days": days}
        rep.add(
            Violation(
                code="UNPARSABLE_TIMESTAMP",
                judgment="新鲜度",
                detail=f"最近落账时间 {last!r} 不是可解析的 ISO 时间戳",
                fix="检查 created_at 的写入路径（应为 ISO-8601）",
            )
        )
        return
    if last_dt.tzinfo is None:
        last_dt = last_dt.replace(tzinfo=dt.timezone.utc)
    age_days = (now - last_dt).total_seconds() / 86400.0
    rep.checked["freshness"] = {
        "ok": age_days <= days,
        "last_created_at": last,
        "age_days": round(age_days, 1),
        "window_days": days,
    }
    if age_days > days:
        rep.add(
            Violation(
                code="LOOP_STALLED",
                judgment="新鲜度",
                detail=(
                    f"链路停摆：最近一次落账 {last} 距今 {age_days:.1f} 天"
                    f"（窗口 {days} 天）"
                ),
                fix="查落账入口的调度与上游取数；停摆与「本期无新决策」是两件事",
                evidence={"last_created_at": last, "age_days": round(age_days, 1)},
            )
        )


def judge_attribution(rep: Report, snap: dict) -> None:
    rows = snap["unattributable"]
    rep.checked["attribution"] = {"ok": not rows, "unattributable": len(rows)}
    if not rows:
        return
    sample = ", ".join(r["decision_id"] for r in rows[:5])
    rep.add(
        Violation(
            code="SETTLEMENT_UNATTRIBUTABLE",
            judgment="可归因",
            detail=f"{len(rows)} 条已结算记录缺 pack / skill / record_kind：{sample}",
            fix="落账时补齐 pack 与 skill（它们是命中率的分母主语），并回填既有行",
            evidence={"sample": rows[:5]},
        )
    )


# ── 判据 4：价格水位（三态）───────────────────────────────────


def normalize_symbol(symbol: str) -> str:
    """`600519.SS` / `000333.SZ` / `600519` → 语义库里的 6 位实体 code。

    语义库按裸码建实体，账本按带后缀的标的建；不归一化会让判据永远查不到人，
    而"查不到"会被读成"没有这个问题"。
    """
    s = (symbol or "").strip().upper()
    for suffix in (".SH", ".SS", ".SZ", ".BJ", ".HK"):
        if s.endswith(suffix):
            return s[: -len(suffix)]
    return s.split(".", 1)[0]


def _semantic_dsn() -> Optional[str]:
    for name in SEMANTIC_DSN_ENVS:
        v = (os.environ.get(name) or "").strip()
        if v:
            return v.replace("+psycopg2", "").replace("+asyncpg", "")
    return None



def _daas_latest_as_of(code: str, url: str) -> Optional[str]:
    """Latest `date` of scraw_<code>_daily via DAAS MCP; None on any failure."""
    import urllib.request

    def post(payload: dict, session: Optional[str] = None) -> tuple[dict, Optional[str]]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if session:
            headers["mcp-session-id"] = session
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8", "replace")
            reply = {}
            for line in body.splitlines():
                if line.startswith("data:"):
                    try:
                        reply = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    break
            return reply, resp.headers.get("mcp-session-id")

    try:
        _, session = post(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "decision-water", "version": "1"},
                },
            }
        )
        if not session:
            return None
        post({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, session)
        reply, _ = post(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "alerts_get_series_latest",
                    "arguments": {
                        "source_table": f"scraw_{code}_daily",
                        "date_column": "date",
                        "value_column": "Close",
                        "limit": 1,
                    },
                },
            },
            session,
        )
        content = ((reply or {}).get("result") or {}).get("content") or []
        text = content[0].get("text") if content and isinstance(content[0], dict) else ""
        payload = json.loads(text) if text else {}
        rows = payload.get("rows") or []
        return str(rows[0]["date"])[:10] if rows else None
    except Exception:  # noqa: BLE001 — 通道不可达时不冒充读到
        return None


def read_water_level(symbols: Sequence[str]) -> dict:
    """按标的读价格最新日期与最近抓取时间。

    返回 `{"state": "ok"|"unavailable", "symbols": {...}, "reason": str}`。
    拿不到语义库（无 DSN / 无驱动 / 连不上）一律 `unavailable`——**不当作通过**。
    """
    dsn = _semantic_dsn()
    if not dsn:
        return {
            "state": "unavailable",
            "reason": f"未配置语义库 DSN（{ ' / '.join(SEMANTIC_DSN_ENVS) }）",
            "symbols": {},
        }
    try:
        import psycopg2  # noqa: PLC0415 — 可选依赖，缺了就降级为 unavailable
    except Exception:  # noqa: BLE001
        return {"state": "unavailable", "reason": "本环境未安装 psycopg2", "symbols": {}}

    # 只判有价格序列的标的：组级标记（如 SECTOR:SEMICONDUCTOR）没有单一价格，
    # 把它算进"没观测"会让缺口语义失真——那不是缺数据，是没有这只票。
    codes = sorted(
        {
            c
            for s in symbols
            if (c := normalize_symbol(s)) and c.isdigit() and len(c) == 6
        }
    )
    if not codes:
        return {"state": "ok", "reason": "账本无标的，无需判定水位", "symbols": {}}
    try:
        con = psycopg2.connect(dsn, connect_timeout=8)
    except Exception as exc:  # noqa: BLE001
        return {"state": "unavailable", "reason": f"语义库不可达：{exc}", "symbols": {}}
    try:
        cur = con.cursor()
        cur.execute(
            "SELECT e.code, MAX(o.date) FROM entities e"
            " LEFT JOIN semantic_observations o"
            "   ON o.entity_id = e.id AND o.entity_type = e.entity_type"
            " JOIN concepts c ON c.id = o.concept_id AND c.code = 'price.close'"
            " WHERE e.entity_type = 'stock' AND e.code = ANY(%s)"
            " GROUP BY e.code",
            (codes,),
        )
        as_of = {r[0]: r[1] for r in cur.fetchall()}
        cur.execute(
            "SELECT e.code, MAX(f.timestamp) FROM entities e"
            " JOIN concepts c ON c.code = 'price.close' AND c.entity_type = 'stock'"
            " JOIN fetch_log f ON f.concept_id = c.id AND f.entity_id = e.id"
            " WHERE e.entity_type = 'stock' AND e.code = ANY(%s)"
            " GROUP BY e.code",
            (codes,),
        )
        fetched = {r[0]: r[1] for r in cur.fetchall()}
    finally:
        con.close()
    out = {}
    for code in codes:
        out[code] = {
            "price_as_of_max": as_of.get(code),
            "last_fetch_at": (
                fetched[code].isoformat() if fetched.get(code) is not None else None
            ),
            "source": "semantic" if as_of.get(code) else None,
        }
    daas_url = (os.environ.get(DAAS_MCP_URL_ENV) or DAAS_MCP_DEFAULT).strip()
    for code, info in out.items():
        daas = _daas_latest_as_of(code, daas_url) if daas_url else None
        if not daas:
            continue
        current = str(info.get("price_as_of_max") or "")[:10]
        if not current or daas > current:
            info["price_as_of_max"] = daas
            info["source"] = "channel_b_daas"
        info["last_fetch_at"] = info.get("last_fetch_at") or daas
    return {"state": "ok", "reason": "", "symbols": out}


def judge_water(rep: Report, snap: dict, *, now: dt.date, max_stale_days: int) -> None:
    if rep.not_started:
        # 没有落账就没有标的，水位判据在这里没有主语。空集合上"通过"是空真，
        # 写成通过会把"没查"读成"没问题"——那正是这条判据当初要抓的东西。
        rep.checked["water_level"] = {
            "state": "not_applicable",
            "judged": False,
            "reason": "账本无落账 → 无标的可判水位",
            "max_stale_days": max_stale_days,
            "subjects": 0,
        }
        return
    water = read_water_level(snap["subjects"])
    rep.checked["water_level"] = {
        "state": water["state"],
        "max_stale_days": max_stale_days,
        "subjects": len(snap["subjects"]),
    }
    if water["state"] == "unavailable":
        # 不计入违规（探针要能在只有账本的机器上跑），但必须出现在输出里：
        # 静默当成"通过"就是把"没查"写成"没问题"。
        rep.checked["water_level"]["reason"] = water["reason"]
        rep.checked["water_level"]["judged"] = False
        return
    rep.checked["water_level"]["judged"] = True
    if not water["symbols"]:
        rep.checked["water_level"]["ok"] = True
        return

    stale, never, no_fetch = [], [], []
    for code, info in water["symbols"].items():
        raw_date = info.get("price_as_of_max")
        if not raw_date:
            never.append(code)
        else:
            try:
                d = dt.date.fromisoformat(str(raw_date)[:10])
            except ValueError:
                never.append(code)
                continue
            age = (now - d).days
            if age > max_stale_days:
                stale.append((code, str(raw_date), age))
        if not info.get("last_fetch_at"):
            no_fetch.append(code)
    rep.checked["water_level"].update({
        "ok": not (stale or never or no_fetch),
        "stale": stale,
        "no_observation": never,
        "never_fetched": no_fetch,
    })
    if stale:
        code, d, age = stale[0]
        rep.add(
            Violation(
                code="PRICE_WATERMARK_STALE",
                judgment="水位",
                detail=(
                    f"{len(stale)} 个标的价格水位落后超过 {max_stale_days} 天；"
                    f"例 {code} 最新 {d}（落后 {age} 天）"
                ),
                fix=(
                    "口径一致不等于数据可用：检查该概念族的日更派发"
                    "（fetch_log 有无尝试），不要靠同一份旧序列继续结算"
                ),
                evidence={"stale": stale[:5]},
            )
        )
    if never:
        rep.add(
            Violation(
                code="PRICE_NEVER_OBSERVED",
                judgment="水位",
                detail=f"{len(never)} 个标的在语义库里没有任何 price.close 观测：{', '.join(never[:5])}",
                fix="确认这些标的的实体与价格概念绑定是否已登记（实体在册 ≠ 有观测）",
                evidence={"symbols": never[:5]},
            )
        )
    if no_fetch:
        rep.add(
            Violation(
                code="SUPPLY_NOT_PRODUCING",
                judgment="水位",
                detail=(
                    f"{len(no_fetch)} 个标的的价格概念从未被抓取：{', '.join(no_fetch[:5])}"
                ),
                fix=(
                    "供给未产出，不是水位过旧：查该概念族是否在日更派发范围内"
                    "（2026-11-13 实测：A 股价格 60 天仅 7 次抓取，基金 2 天 12991 次）"
                ),
                evidence={"symbols": no_fetch[:5]},
            )
        )


# ── 供给归因（design D5）────────────────────────────────────


#: 归因判据（design D5，2026-11-13 修版）。**只看 fetch_log 会得出错误结论**：
#: A 股价格走的是 `bulk_ingest_astock_daily.py` 批量路径，它不写 fetch_log，
#: 于是一个"策略存在、启用、每天在跑、但每次失败"的族会被误判成"从未纳入派发"。
#: 所以必须先看 `crawl_policies` / `policy_runs`，再看 fetch_log。
ATTRIBUTION_READINGS = {
    "producing": "近端有新观测 → 供给正常",
    "dispatch_blocked": "有启用策略，但存在超期的 open run（卡死）→ 后续派发被单飞锁全部挡掉",
    "dispatch_failing": "有启用策略且在派发，但近期 run 全部失败 → 看 policy_runs.detail 的失败原因",
    "zero_yield": "策略在跑且报成功，但没有新观测 → 抓到了却写不进来（口径/映射）或上游确实无新数据",
    "fetch_failing": "有抓取尝试但零观测 → 抓取失败（看 fetch_log.classification 分 transient/ban）",
    "no_policy": "无启用策略且无抓取尝试 → 该概念族确实从未纳入派发",
}

#: 派发侧执行器自身的运行上限（与 `fd-open-data-mcp` 的 `SCRAW_JOB_ACTIVE_DEADLINE_SECONDS`
#: 同一个键），加一个 reconciler 跳间容差。**从同一个键派生，不另写数字**：
#: 两份阈值一旦漂移，要么"Job 还活着、行被判卡死"（双跑），要么"Job 早死了、行永不关"。
JOB_DEADLINE_ENV = "SCRAW_JOB_ACTIVE_DEADLINE_SECONDS"
DEFAULT_JOB_DEADLINE_SECONDS = 10800          # = 3h；执行侧注释写明约 1.9x 最长正常跑批
RECONCILER_TICK_SECONDS = 15 * 60


def open_run_stuck_seconds() -> int:
    """open run 超过这个时长即视为卡死：执行侧上限 + 一跳。

    症状不是宕机而是停更：Job 被 activeDeadlineSeconds 杀掉、随后被 ttl 回收，
    `poll()` 从此只会返回 "unknown"，行永远不关，而派发是单飞的——
    一条悬着的行等于这条策略永久停更（2026-11-13 实历，run id=2383 卡 3.6h）。
    """
    raw = (os.environ.get(JOB_DEADLINE_ENV) or "").strip()
    try:
        deadline = int(raw) if raw else DEFAULT_JOB_DEADLINE_SECONDS
    except ValueError:
        deadline = DEFAULT_JOB_DEADLINE_SECONDS
    if deadline <= 0:
        deadline = DEFAULT_JOB_DEADLINE_SECONDS
    return deadline + RECONCILER_TICK_SECONDS


#: 兼容旧引用（测试与调用方按常量读）。真正的判定走 `open_run_stuck_seconds()`。
OPEN_RUN_STUCK_SECONDS = DEFAULT_JOB_DEADLINE_SECONDS + RECONCILER_TICK_SECONDS


def classify_supply(
    *,
    attempts: int,
    observations: int,
    latest_observation: Optional[str],
    policies: Sequence[dict],
    runs: Sequence[dict],
    open_run_age_seconds: Optional[int],
    now: dt.date,
    max_stale_days: int,
) -> str:
    """纯函数：把一次供给快照判归因。IO 在 `attribute_supply`，判定在这里。

    顺序即优先级，且**先看策略层**：策略存在但没在跑，和"根本没有策略"是两种病，
    修法完全不同（一个是清卡死的 run，一个是加派发）。
    """
    enabled = [p for p in policies if p.get("enabled")]
    if not enabled:
        if attempts > 0:
            return "fetch_failing" if observations == 0 else "producing"
        return "no_policy"

    if open_run_age_seconds is not None and open_run_age_seconds > open_run_stuck_seconds():
        return "dispatch_blocked"

    recent = _judgeable_runs(runs)[:5]
    if recent and all(r.get("status") in FAILED_RUN_STATUSES for r in recent):
        return "dispatch_failing"

    fresh = False
    if latest_observation:
        try:
            d = dt.date.fromisoformat(str(latest_observation)[:10])
            fresh = (now - d).days <= max_stale_days
        except ValueError:
            fresh = False
    if fresh:
        return "producing"
    if recent and any(r.get("status") in ("success", "zero_yield") for r in recent):
        return "zero_yield"
    return "zero_yield" if observations else "fetch_failing"


def attribute_supply(
    *, days: int = 60, dsn: Optional[str] = None,
    max_stale_days: int = 7, now: Optional[dt.date] = None,
) -> dict:
    """按「策略层 + 抓取层 + 产出层」三层给价格供给定性（只读）。

    **为什么不能只看 `schedules`**：那张表在生产里**全表 0 行**（2026-11-13 实测），
    任何"某概念没有 schedule 行"的推论对每个概念都成立，等于什么都没说。
    **为什么也不能只看 `fetch_log`**：A 股价格走批量脚本路径，不写 fetch_log；
    策略在跑但每次失败时，fetch_log 是 0 尝试——据此会误判成"从未纳入派发"
    （2026-11-13 我在本轮探索中就这么错过一次，已有回归用例钉住）。
    三层都要看：`crawl_policies`（有没有派发）→ `policy_runs`（派发跑成什么样）
    → `fetch_log` / `semantic_observations`（有没有真的抓与写）。
    """
    now = now or dt.date.today()
    dsn = dsn or _semantic_dsn()
    if not dsn:
        return {
            "state": "unavailable",
            "reason": f"未配置语义库 DSN（{ ' / '.join(SEMANTIC_DSN_ENVS) }）",
            "families": [],
        }
    try:
        import psycopg2  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return {"state": "unavailable", "reason": "本环境未安装 psycopg2", "families": []}
    try:
        con = psycopg2.connect(dsn, connect_timeout=8)
    except Exception as exc:  # noqa: BLE001
        return {"state": "unavailable", "reason": f"语义库不可达：{exc}", "families": []}

    out: list[dict] = []
    try:
        cur = con.cursor()
        for entity_type in ("stock", "fund", "index"):
            cur.execute(
                "SELECT id FROM concepts WHERE code = 'price.close' AND entity_type = %s",
                (entity_type,),
            )
            concept_ids = [r[0] for r in cur.fetchall()]
            cur.execute(
                "SELECT COUNT(*) FROM fetch_log f"
                " JOIN concepts c ON c.id = f.concept_id"
                " WHERE c.code = 'price.close' AND c.entity_type = %s"
                "   AND f.timestamp > now() - (%s || ' days')::interval",
                (entity_type, str(days)),
            )
            attempts = int(cur.fetchone()[0])
            cur.execute(
                "SELECT COUNT(*), MAX(o.date) FROM semantic_observations o"
                " JOIN concepts c ON c.id = o.concept_id"
                " JOIN entities e ON e.id = o.entity_id AND e.entity_type = o.entity_type"
                " WHERE c.code = 'price.close' AND c.entity_type = %s"
                "   AND e.entity_type = %s",
                (entity_type, entity_type),
            )
            produced, latest = cur.fetchone()

            policies: list[dict] = []
            runs: list[dict] = []
            open_age: Optional[int] = None
            if concept_ids:
                cur.execute(
                    "SELECT id, name, cron_expr, enabled, concept_ids FROM crawl_policies"
                    + POLICY_CONCEPT_MATCH_SQL,
                    ([str(c) for c in concept_ids],),
                )
                policies = [
                    {"id": r[0], "name": r[1], "cron": r[2], "enabled": r[3]}
                    for r in cur.fetchall()
                ]
                if policies:
                    pids = [p["id"] for p in policies]
                    cur.execute(
                        "SELECT policy_id, status, started_at, finished_at, detail"
                        " FROM policy_runs WHERE policy_id = ANY(%s)"
                        " ORDER BY started_at DESC LIMIT 10",
                        (pids,),
                    )
                    runs = [
                        {
                            "policy_id": r[0], "status": r[1],
                            "started_at": str(r[2]), "finished_at": str(r[3]) if r[3] else None,
                            "detail": (r[4] or "")[:160],
                        }
                        for r in cur.fetchall()
                    ]
                    cur.execute(
                        "SELECT EXTRACT(EPOCH FROM (now() - MIN(started_at)))"
                        " FROM policy_runs WHERE policy_id = ANY(%s)"
                        "   AND status IN ('running','queued')",
                        (pids,),
                    )
                    age = cur.fetchone()[0]
                    open_age = int(age) if age is not None else None

            kind = classify_supply(
                attempts=attempts, observations=int(produced),
                latest_observation=str(latest) if latest else None,
                policies=policies, runs=runs, open_run_age_seconds=open_age,
                now=now, max_stale_days=max_stale_days,
            )
            out.append({
                "entity_type": entity_type,
                "attempts": attempts,
                "observations": int(produced),
                "latest_observation": str(latest) if latest else None,
                "policies": policies,
                "recent_runs": runs[:3],
                "open_run_age_seconds": open_age,
                "attribution": kind,
                "reading": ATTRIBUTION_READINGS.get(kind, ""),
            })
    finally:
        con.close()
    return {"state": "ok", "reason": "", "days": days, "families": out}


def print_attribution(result: dict) -> None:
    if result["state"] == "unavailable":
        print(f"  供给归因未判定（{result['reason']}）")
        return
    print(f"  供给归因（近 {result['days']} 天，price.close）：")
    for f in result["families"]:
        print(
            f"    {f['entity_type']:6} 抓取 {f['attempts']:>6} 次 / 观测 {f['observations']:>7} 行"
            f" / 最新 {f['latest_observation'] or '—'} → {f['attribution']}"
        )
        print(f"           策略 {len(f['policies'])} 条启用"
              + (f"，open run {f['open_run_age_seconds']}s" if f["open_run_age_seconds"] else ""))
        if f["recent_runs"]:
            last = f["recent_runs"][0]
            print(f"           最近 run: {last['status']} @ {last['started_at'][:19]}"
                  + (f" — {last['detail']}" if last["detail"] else ""))
        print(f"           {f['reading']}")


# ── 入口 ─────────────────────────────────────────────────────


def run(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="决策闭环探针（只读）")
    ap.add_argument("--db", help="账本 SQLite 路径（默认 FD_QUANT_LEDGER_DB 或工作目录单文件）")
    ap.add_argument("--mode", choices=("production", "drill", "all"), default="production",
                    help="production 排除 drill: 前缀的演练记录（默认）；drill 只看演练")
    ap.add_argument("--days", type=int, default=14, help="新鲜度窗口（自然日，默认 14）")
    ap.add_argument("--max-stale-days", type=int, default=7, help="价格水位容忍天数（默认 7）")
    ap.add_argument("--as-of", help="判定用的当天日期（默认今天，便于可复现测试）")
    ap.add_argument("--json", action="store_true", help="机读输出")
    ap.add_argument("--attribution", action="store_true",
                    help="额外输出供给归因（按抓取次数 vs 产出观测数定性；需语义库）")
    ap.add_argument("--attribution-days", type=int, default=60,
                    help="供给归因窗口（天，默认 60）")
    ap.add_argument("--strict", action="store_true",
                    help="把「从未通电」（一条落账都没有）也判为失败。"
                         "默认三态：ok=0 / violation=1 / cannot_run=2 / not_started=3")
    args = ap.parse_args(argv)

    db_path = resolve_db_path(args.db)
    if not db_path.exists():
        msg = f"账本不存在：{db_path}（先跑一次落账，或用 --db 指定库）"
        if args.json:
            print(json.dumps({"ok": False, "fatal": msg}, ensure_ascii=False))
        else:
            print(f"[fatal] {msg}")
        return 2
    if args.days <= 0 or args.max_stale_days < 0:
        print("[fatal] --days 必须 > 0，--max-stale-days 必须 ≥ 0")
        return 2

    now_date = dt.date.fromisoformat(args.as_of) if args.as_of else dt.date.today()
    now_dt = dt.datetime.combine(now_date, dt.time(0, 0), tzinfo=dt.timezone.utc)

    rep = Report(mode=args.mode, db_path=str(db_path))
    try:
        snap = load_ledger(db_path, args.mode)
    except sqlite3.Error as exc:
        msg = f"账本不可读：{exc}"
        if args.json:
            print(json.dumps({"ok": False, "fatal": msg}, ensure_ascii=False))
        else:
            print(f"[fatal] {msg}")
        return 2
    rep.checked["ledger_schema"] = {
        "gap_column_present": bool(snap.get("gap_column_present", True))
    }

    judge_existence(rep, snap, strict=args.strict)
    judge_overdue(rep, snap)
    judge_freshness(rep, snap, now=now_dt, days=args.days)
    judge_attribution(rep, snap)
    judge_water(rep, snap, now=now_date, max_stale_days=args.max_stale_days)

    attribution = (
        attribute_supply(days=args.attribution_days,
                         max_stale_days=args.max_stale_days,
                         now=now_date)
        if args.attribution else None
    )

    if args.json:
        payload = rep.to_dict()
        if attribution is not None:
            payload["supply_attribution"] = attribution
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    else:
        print(f"决策闭环探针 · mode={args.mode} · {db_path}")
        wl = rep.checked.get("water_level", {})
        if wl.get("judged") is False:
            print(f"  [水位] 未判定（{wl.get('reason')}）")
        if snap["gap_counts"]:
            gaps = ", ".join(f"{k}={v}" for k, v in snap["gap_counts"].items())
            print(f"  未定论缺口：{gaps}")
        if not snap.get("gap_column_present", True):
            print("  [说明] 该账本还没有 gap_kinds 列（早于本 change），缺口统计已跳过")
        if attribution is not None:
            print_attribution(attribution)
        if rep.not_started:
            # 「没开始」既不是通过也不是违规：三种结论各有各的下一步动作，
            # 混进任何一边都会让值班的人做错事（该修的没修 / 修了不该修的）。
            print(f"  ○ 尚未通电：{rep.not_started_reason}")
            print("    这不是失败，也不是通过——是还没有基线。判据（存在性/新鲜度/水位）"
                  "在无落账时无从判定。")
            print("    下一步：确认 record_decision 是否被任何岗位或技能调用；"
                  "落账一笔之后本探针才开始能判「停摆」与「未闭合」。")
            print("    机读：state=not_started（退出码 3）；--strict 可当失败处理。")
        elif rep.ok:
            # 判据全绿也不许夸大：水位未判定时明说，否则"没查"会被读成"查过没问题"。
            tail = (
                "（水位未判定，见上）"
                if wl.get("judged") is False
                else "（四项均通过，含水位可判定）"
            )
            print(f"  ✓ 闭环成立：账本已有可结算的结论 {tail}")
        else:
            for v in rep.violations:
                print("  ✗ " + v.line())
    if rep.violations:
        return 1
    if rep.not_started:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(run())
