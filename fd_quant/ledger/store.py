"""决策账本存储层：SQLite 单文件、追加式两表、幂等键唯一约束。

**为什么是 stdlib `sqlite3` + 单文件**：见 design.md D1（蓝本 TradingAgents 的
ChromaDB→BM25→全删演进史证明账本的查询是关系型过滤，不是相似度检索）。零新增依赖：
本模块只用标准库 `sqlite3`，不引入 SQLAlchemy/aiosqlite。

表与键
------
`decisions`：`decision_id` 主键 + `caller / as_of / symbol / pack / skill / payload /
target_weights / evidence / status / revises / revision_seq / created_at`。
**幂等键**是 `(caller, as_of, symbol, pack, skill)`——**含调用者**。

`caller` 是调用者标识（账本按它隔离，见 `fd_quant.caller`）。它由调用上下文解析，
**不接受入参声明**：能由入参声明的"隔离"不是隔离，只是请调用方自觉遵守。隔离前
的旧行在迁移中一律标为 `legacy`（归属未知），且不被任何具名调用者看到——归属未知
的记录若对所有人可见，就是把无主样本灌进每个调用者的胜率与平均 alpha。

`settlements`：`decision_id` 主键（一决策最多一条结算）+ 结算窗的价格、原始收益、
基准（符号 + 映射来源 + 基准收益）、alpha、持有天数、反思。

**"唯一键"与"修订产生新行"的张力怎么解**（本层唯一的非平凡设计决定）：spec 同时要求
"幂等键唯一 → 重复提交被拒"与"修订产生**新记录**且 `revises` 指向被修订记录"。
若把唯一性直接做成 `(as_of, symbol, pack, skill)` 的全表唯一约束，任何修订都必然撞键。
解法是**两条部分唯一索引**：

- `ux_decisions_initial`：`(caller, as_of, symbol, pack, skill) WHERE revises IS NULL`
  ——初始记录在同一调用者内唯一。重复提交由**数据库**拒绝，而不是靠应用层"先查后插"。
- `ux_decisions_revision`：`(caller, as_of, symbol, pack, skill, revision_seq)
  WHERE revises IS NOT NULL`
  ——修订按同键的递增序号唯一，链是线性的（v1→v2→v3），且并发安全。
- `CHECK` 约束把两者绑死：`revises IS NULL ⇔ revision_seq = 0`（不可能出现
  "无指针的 v2"或"指针存在却是 v0"的半态），且禁止自指。

于是"同键两条初始记录"在库层不可能出现，而修订是新行、原行逐字节不动（追加语义的
可证伪形式，由 tests 断言 `payload` 与 `created_at` 不变）。

原子性与中断模型
----------------
写路径一律显式事务并用 `BEGIN IMMEDIATE`：它立刻取写锁，使"先查既有键 → 再插入"成为
**原子**判断。若用默认的 deferred 事务，两个并发写者都会读到"键不存在"，第二个在
COMMIT 时才以 `SQLITE_BUSY`/`IntegrityError` 收场——冲突被拖到提交期才暴露。写锁前置
+ 部分唯一索引 = 应用层与数据库层两道屏障。

**"进程中途中断不产生半行"的模型是"未提交的事务"**：SQLite 的原子性单位是事务，写在
COMMIT 之前对任何读者都不可见；进程在 COMMIT 前死掉（`os._exit`），WAL 里未提交的帧在
下次打开时被丢弃，表里不存在该行。这就是"半行不可能出现"的机械保证，也是我们选事务
而不是"临时文件 + 替换"的原因：SQLite 已经提供了它，替换法在 SQLite 上只是把这份保证
自己重写一遍，且并发下更容易写错。`tests/test_ledger_store.py` 用子进程在 `record()`
的**真实路径**上于 INSERT 之后、COMMIT 之前 `os._exit(1)` 把这条钉住（不是读代码相信它）。

无推送
------
本模块（与整个 `fd_quant.ledger`）没有任何 push / notify / broadcast / subscribe 类接口：
反思只存、只能被检索带出；注入决策是消费侧（P5/P4）的行为（design.md D6）。
`tests/test_ledger_retrieval.py` 对公开 API 面做结构性断言钉住这一点。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date as _date
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

from ..contracts.models import ContractError, validate
from ..caller import LEGACY
from . import db
from .errors import LedgerError, RevisionConflict, SettlementRefused, UnknownDecision
from .settlement import (
    DEFAULT_BENCHMARK_MAP,
    DEFAULT_HOLDING_DAYS,
    build_series,
    check_holding_days,
    check_iso_date,
    portfolio_settlement_window,
    resolve_benchmark,
    settlement_window,
)

#: 默认库文件名（零配置时落当前工作目录；`FD_QUANT_LEDGER_DB` 可覆盖）。
DEFAULT_DB_FILENAME = "fd_quant_ledger.db"

#: 写锁等待上限（毫秒）：并发写者排队，而不是立刻 SQLITE_BUSY 失败。
BUSY_TIMEOUT_MS = 5000

#: 被修订的旧版状态：退出 pending 清单、结算与统计口径（tip-only 不变量）。
STATUS_SUPERSEDED = "superseded"

#: DDL 逐条列出（不拼成一个字符串再按 ";" 切——切分是不可靠的 SQL 解析）。
SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS decisions (
        decision_id     TEXT PRIMARY KEY,
        -- caller：调用者标识（账本按此隔离）。由调用上下文解析，不接受入参声明。
        caller          TEXT NOT NULL DEFAULT 'anonymous',
        -- record_kind：单体判定 or 组合一期（add-portfolio-intent-contract）。
        -- 两类记录共存于一张表，但主体字段互斥，且聚合时不得混算。
        record_kind     TEXT NOT NULL DEFAULT 'single'
                        CHECK (record_kind IN ('single', 'portfolio')),
        as_of           TEXT NOT NULL,
        -- 单体记录的标；组合记录为 NULL（主体改由 portfolio_key 承担）。
        symbol          TEXT,
        -- 组合记录的稳定键；单体记录为 NULL。
        portfolio_key   TEXT,
        pack            TEXT NOT NULL,
        skill           TEXT NOT NULL,
        payload         TEXT NOT NULL,
        target_weights  TEXT,
        -- 取价路径的序列引用（add-price-supply-and-caliber 4.5）：落账时由调用方传入，
        -- 结算时与本次传入的 ref 比对——口径不一致在 warn 下标记不可比、refuse 下拒绝。
        series_ref      TEXT,
        evidence        TEXT NOT NULL,
        status          TEXT NOT NULL CHECK (status IN ('pending', 'settled', 'superseded')),
        revises         TEXT REFERENCES decisions(decision_id),
        revision_seq    INTEGER NOT NULL CHECK (revision_seq >= 0),
        created_at      TEXT NOT NULL,
        -- v2 决策（generalize-decision-contract）：NULL 表示 v1 记录（Rating/TargetWeights）。
        -- 刻意不加 NOT NULL：v1 记录没有主体种类与动作，portfolio 记录也没有单一主体；
        -- 强行回填会把一个错误的语义固化进历史数据。
        subject_kind    TEXT,
        subject_key     TEXT,
        action          TEXT,
        preconditions   TEXT,   -- JSON array
        settlement_spec TEXT,   -- JSON object
        -- thesis：可选论点/主张标识（measure-hit-rate-by-thesis）。同一论点可跨多标的，
        -- 聚合据此把"一句判断打在多标的上"算作 1 注；不进幂等键。
        thesis          TEXT,
        CHECK (
            (revises IS NULL AND revision_seq = 0)
            OR (revises IS NOT NULL AND revision_seq > 0)
        ),
        CHECK (revises IS NULL OR revises <> decision_id),
        -- 主体字段与记录种类必须一致：同时给出或同时缺失都是错误，不是"取其一"。
        CHECK (
            (record_kind = 'single' AND symbol IS NOT NULL AND portfolio_key IS NULL)
            OR
            (record_kind = 'portfolio' AND portfolio_key IS NOT NULL AND symbol IS NULL)
        ),
        -- v2 记录必须给齐 subject_kind；v1 记录三列全空。不许"半套"。
        CHECK (
            (subject_kind IS NULL AND subject_key IS NULL AND action IS NULL)
            OR (subject_kind IS NOT NULL AND subject_key IS NOT NULL AND action IS NOT NULL)
        )
    )
    """,
    # 初始记录：幂等键全表唯一（重复提交的最终屏障）。
    # subject_key 由 COALESCE(symbol, portfolio_key) 表达——不为它另立一列，
    # 因为那是把同一个事实写两遍，而两份迟早分叉。
    """
    CREATE UNIQUE INDEX IF NOT EXISTS ux_decisions_initial
        ON decisions (caller, record_kind, as_of, COALESCE(symbol, portfolio_key), pack, skill)
        WHERE revises IS NULL
    """,
    # 修订：同键按递增序号唯一，线性链不可能出现兄弟分叉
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
        -- rule_id / verdict（generalize-decision-contract）：一个口径位 + 一个三态结论。
        -- 历史行按 rule_id='alpha_vs_benchmark' 回填，verdict 由 alpha>0 推导——那次推导是
        -- **新增判断**，不是"恢复原值"；迁移与复盘输出都必须注明这一点。
        rule_id               TEXT NOT NULL DEFAULT 'alpha_vs_benchmark'
                              CHECK (rule_id IN ('alpha_vs_benchmark', 'metric_threshold')),
        verdict               TEXT NOT NULL DEFAULT 'miss'
                              CHECK (verdict IN ('hit', 'miss', 'insufficient_data')),
        -- 价格口径（rule_id='alpha_vs_benchmark' 时非空）
        entry_price           REAL,
        exit_price            REAL,
        raw_return            REAL,
        benchmark_symbol      TEXT,
        benchmark_mapping     TEXT,
        benchmark_entry_price REAL,
        benchmark_exit_price  REAL,
        benchmark_return      REAL,
        alpha                 REAL,
        holding_days          INTEGER,
        -- 阈值口径（rule_id='metric_threshold' 时非空）
        metric_ref            TEXT,
        observed_value        REAL,
        comparator            TEXT,
        threshold             REAL,
        series_fingerprint    TEXT,
        reflection            TEXT,
        -- 缺口点名（close-first-decision-loop）：`insufficient_data` 必须说清缺的是哪一路，
        -- 否则复盘只看到"结不出来"，看不到"该去补什么"。封闭枚举、逗号分隔：
        -- benchmark_series（基准序列零观测）/ price_watermark（价格水位过旧）/
        -- metric_observation（指标观测缺失）。
        gap_kinds             TEXT,
        -- 两种口径各自要求的字段必须齐；不许"都没有"。
        CHECK (
            (rule_id = 'alpha_vs_benchmark' AND alpha IS NOT NULL AND benchmark_symbol IS NOT NULL)
            OR
            (rule_id = 'metric_threshold' AND metric_ref IS NOT NULL AND verdict IS NOT NULL)
        ),
        -- 缺口与结论互斥：没定论才点名缺什么，定了论就不许留缺口。
        -- 这条把「有缺口却记了 hit」变成库层不可能出现的半态。
        CHECK (
            (verdict = 'insufficient_data' AND gap_kinds IS NOT NULL AND gap_kinds <> '')
            OR
            (verdict <> 'insufficient_data' AND gap_kinds IS NULL)
        )
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_settlements_date ON settlements (settlement_date)",
    # 组合结算是**另一张表**：单票结算的 entry/exit 是"两笔成交价"，组合的是
    # "加权收益 + 现金部分"，硬塞进同一张表会让两类语义共用一个形状。
    # 分开也顺带把"不得以单票结果拼装组合收益"变成结构事实——没有那样的拼装路径。
    """
    CREATE TABLE IF NOT EXISTS portfolio_settlements (
        decision_id       TEXT PRIMARY KEY REFERENCES decisions(decision_id),
        settled_at        TEXT NOT NULL,
        settlement_date   TEXT NOT NULL,
        raw_return        REAL NOT NULL,
        invested_weight   REAL NOT NULL,
        cash_weight       REAL NOT NULL,
        cash_return       REAL NOT NULL,
        benchmark_symbol  TEXT NOT NULL,
        benchmark_mapping TEXT NOT NULL,
        benchmark_return  REAL NOT NULL,
        alpha             REAL NOT NULL,
        holding_days      INTEGER NOT NULL,
        legs              TEXT NOT NULL,
        reflection        TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_portfolio_settlements_date"
    " ON portfolio_settlements (settlement_date)",
    # 风控阈值变更留痕（change3 task 3.5）：**追加式**，最新一行即当前生效值。
    # 为什么不就地改写：改了阈值就改了策略，而"当时用的是哪套阈值"必须能查回来——
    # 否则历史轮次的产出会看起来像用新阈值跑出来的。
    """
    CREATE TABLE IF NOT EXISTS risk_thresholds (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        caller       TEXT NOT NULL,
        scope        TEXT NOT NULL DEFAULT 'default',
        thresholds   TEXT NOT NULL,
        reason       TEXT NOT NULL,
        recorded_at  TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS ix_risk_thresholds_latest"
    " ON risk_thresholds (caller, scope, id)",
)


def default_db_path() -> Path:
    """零配置默认库路径：`FD_QUANT_LEDGER_DB` → 否则当前工作目录下的单文件。

    **自本变更（seal-ledger-path-and-caller-isolation）起，这个函数只服务回退链与
    迁移提示**：真正落盘的位置由 `caller_db_path()` 按调用者派生，调用方无法指定。
    """
    env = os.environ.get("FD_QUANT_LEDGER_DB")
    if env:
        return Path(env).expanduser()
    return Path.cwd() / DEFAULT_DB_FILENAME


#: 分库里那个文件永远叫这个名字——调用方看到的 `db_path` 是 `<slug>/ledger.db`。
LEDGER_DB_FILENAME = "ledger.db"

#: 子目录名的字符上限。截断只影响**可读性**，唯一性由 sha256 后缀保证。
SLUG_MAX_LEN = 48

#: `safe_segment()` 对空/全非法输入的回退片段。
_EMPTY_SEGMENT = "anon"


def ledger_root(env: Optional[Mapping[str, str]] = None) -> Path:
    """账本根目录（**服务端**决定，调用方不可指定）。

    回退链刻意与 `default_db_path()` 兼容：`FD_QUANT_LEDGER_ROOT` 没配的老部署，
    取旧变量 `FD_QUANT_LEDGER_DB` 的父目录 ⇒ 库文件从 `/data/fd_quant_ledger.db`
    变成 `/data/<caller>/ledger.db`，**不用改清单也能跑**（旧库不会自动搬，见
    `migration_hint()`）。
    """
    e = os.environ if env is None else env
    root = (e.get("FD_QUANT_LEDGER_ROOT") or "").strip()
    if root:
        return Path(root).expanduser()
    legacy = (e.get("FD_QUANT_LEDGER_DB") or "").strip()
    if legacy:
        return Path(legacy).expanduser().parent
    return Path.cwd()


def safe_segment(caller: str) -> str:
    """caller → 目录名片段：小写后只保留 `[a-z0-9_-]`，其余一律换成 `-`。

    `..`、`/`、盘符、控制字符因此**不可能**出现在结果里——这不是"过滤得比较全"，
    是白名单：只要不在白名单里就变成 `-`。截断到 `SLUG_MAX_LEN`，**空串**回落
    `anon`；全非法字符（`!!!` → `---`）不回落——替换后仍非空，白名单里没有的字符
    变成 `-` 本身就是安全结果。两者仍不撞库：目录名带原文摘要。
    """
    raw = (caller or "").lower()
    out = re.sub(r"[^a-z0-9_-]", "-", raw)[:SLUG_MAX_LEN]
    return out or _EMPTY_SEGMENT


def caller_digest(caller: str) -> str:
    """caller 的 8 位十六进制摘要。

    **必须对原始 caller 取值、不能对 slug 取**：`A/B` 与 `A-B` 经 slug 后同形，
    只有哈希原文才能把它们分开（任务 1.2 的判据）。
    """
    return hashlib.sha256((caller or "").encode("utf-8")).hexdigest()[:8]


def caller_db_path(caller: str, env: Optional[Mapping[str, str]] = None) -> Path:
    """一个 caller 一个库文件：`<root>/<safe_segment>-<sha256[:8]>/ledger.db`。

    目录名带摘要的代价是不可读（`zhang-san-1a2b3c4d` 而不是邮箱）。可读性不是契约，
    隔离与安全是：slug 同形的两条 caller 绝不落到同一个库。
    """
    return ledger_root(env) / f"{safe_segment(caller)}-{caller_digest(caller)}" / LEDGER_DB_FILENAME


def migration_hint(root: Optional[os.PathLike | str] = None) -> Optional[str]:
    """根目录里有孤立旧库时返回一条迁移提示；否则 `None`。

    **不自动搬**：自动搬会在"根目录恰好有个同名但内容不同"的机器上做一次不可逆的
    覆盖，而那台机器上没有人在看。提示只描述两条路径与迁移命令，决定权留给人。

    提示以 `LEGACY` 为子目录名——与行内 `caller='legacy'`（归属未知）是同一语义的
    存储层表达，两层同时生效，零数据改写。
    """
    base = Path(root) if root is not None else ledger_root()
    stray = base / DEFAULT_DB_FILENAME
    target_dir = base / LEGACY
    try:
        if not stray.is_file() or target_dir.exists():
            return None
    except OSError:  # 读不到就当没有——提示不是判据，不该让启动失败
        return None
    target = target_dir / LEDGER_DB_FILENAME
    return (
        f"[ledger] 根目录存在旧单文件账本 {stray}，但没有 {target_dir} 目录。"
        f"账本已按 caller 分库，旧库不会被任何具名 caller 读到。"
        f"迁移（不自动执行）：mv {stray} {target}"
    )


def migrate_stray_ledger(root: Optional[os.PathLike | str] = None, *, dry_run: bool = False) -> str:
    """把根目录的孤立旧库搬到 `<root>/legacy/ledger.db`。**幂等、不覆盖、不合并。**

    返回一句人类可读的结局，**永不抛**（三种结局各一句话）：搬了 / 目标已存在跳过 /
    没有可搬的东西。迁移是部署动作，一台"没什么可搬"的机器不该让脚本非零退出。

    **WAL 边车一起搬**：只搬主文件会把已提交但未 checkpoint 的帧（`-wal`）留在原地，
    等于搬了一份**旧数据**过去，而源文件被删后那些帧永久丢失。顺序是先边车后主文件
    ——中途崩溃时留下的是「主文件在、无 wal」（无害），而不是「wal 在、主文件没了」。

    调用前提：**先把服务停掉**。运行中搬库会让在写的连接指向一个被移走的 inode。
    """
    base = Path(root) if root is not None else ledger_root()
    stray = base / DEFAULT_DB_FILENAME
    target_dir = base / LEGACY
    target = target_dir / LEDGER_DB_FILENAME

    if not stray.is_file():
        return f"没有可搬的旧库：{stray} 不存在"
    if target.exists():
        return f"目标已存在，跳过（不覆盖、不合并）：{target}"
    if dry_run:
        return f"[dry-run] 将把 {stray} 搬到 {target}（连同 -wal/-shm 边车）"

    target_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("-wal", "-shm", ""):
        src = base / f"{DEFAULT_DB_FILENAME}{suffix}"
        if src.exists():
            os.replace(src, target_dir / f"{LEDGER_DB_FILENAME}{suffix}")
    return f"已把 {stray} 搬到 {target}"



def _json_dumps(value: Any) -> str:
    """存库前统一序列化：`allow_nan=False` 让 NaN/Inf 在**写入期**就炸，
    而不是静默存成 JSON 非法字面量、出库时才污染调用方。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _json_loads(text: Optional[str]) -> Any:
    return None if text is None else json.loads(text)


def _clean_float(value: Any, *, name: str) -> float:
    """出库浮点的 JSON 安全检查（库被外部工具写入 NaN 也不外泄）。"""
    f = float(value)
    if not math.isfinite(f):
        raise LedgerError(f"{name} in the ledger is not finite ({value!r}); refusing to return it")
    return f


def _clean_float_or_none(value: Any, *, name: str):
    """结算读数：阈值口径下价格类列**本来就空**，空是合法值而非脏数据。

    与 `_clean_float` 的分工：那个表达"这一列必须有限，否则说明库被写坏了"；
    这个表达"这一列可能为空（另一种口径不用它），有值时仍必须是有限数"。
    不把两者合并——合并会让真正的脏数据被静默当成"空"。
    """
    return None if value is None else _clean_float(value, name=name)


def _mean(values: Sequence[float]) -> float:
    """算术均值：显式从左到右 + Kahan 补偿（不用 `np.mean` 的成对归约——那是
    唯一随数组长度/线程数变化的路径）。"""
    total = 0.0
    c = 0.0
    for x in values:
        y = float(x) - c
        t = total + y
        c = (t - total) - y
        total = t
    return total / len(values)


#: 方向 → verdict（make-decision-hit-rate-direction-aware）。返回 (verdict, gap_kinds)。
#: buy 在 alpha>0 算 hit、sell 在 alpha<0 算 hit；alpha==0 一律 miss；
#: hold/缺失/未知方向无从判定 → insufficient_data + gap_kinds=no_direction（复用三态，不猜方向）。
def _verdict_from_direction(side: Any, alpha: float) -> tuple[str, Optional[str]]:
    s = side.strip().lower() if isinstance(side, str) else None
    if s in ("buy", "strong_buy"):
        return ("hit" if alpha > 0 else "miss"), None
    if s in ("sell", "strong_sell"):
        return ("hit" if alpha < 0 else "miss"), None
    return "insufficient_data", "no_direction"


#: 实体归一的交易所大类：仅把同一交易所的等价后缀并一（.SS≡.SH 上海），
#: MUST NOT 跨交易所合并——`000001.SS`(上证综指) 与 `000001.SZ`(平安银行) 是两只。
_SYMBOL_EXCHANGE = {"SS": "SH", "SH": "SH", "SZ": "SZ", "HK": "HK", "BJ": "BJ"}


def _normalize_symbol(symbol: Any) -> str:
    """把市场后缀归一到交易所大类（`.SS`/`.SH`→`.SH`），其余保持原样（大写）。"""
    if not isinstance(symbol, str):
        return str(symbol)
    s = symbol.strip()
    if "." in s:
        code, suf = s.rsplit(".", 1)
        return f"{code}.{_SYMBOL_EXCHANGE.get(suf.upper(), suf.upper())}"
    return s.upper()


def _new_decision_id() -> str:
    return f"dec-{uuid.uuid4().hex[:16]}"


def _utc_now() -> str:
    """ISO-8601 UTC 时间戳。仅作审计记录：测试不得断言其跨运行相等
    （需要确定性时调用方传 `now=`）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _Merged:
    """`sqlite3.Row` 的最小替身（只需 `__getitem__` / `keys()`），
    用于把 separately-fetched 的结算行合并进记录行的读取路径。"""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._d = dict(data)

    def __getitem__(self, key: str) -> Any:
        return self._d[key]

    def keys(self) -> list[str]:
        return list(self._d)


def _merge_settlement(decision_row: Any, settlement_row: Any) -> _Merged:
    merged = {k: decision_row[k] for k in decision_row.keys()}
    for key in ("settled_at", "settlement_date", "rule_id", "verdict", "entry_price",
                "exit_price", "raw_return", "benchmark_symbol", "benchmark_mapping",
                "benchmark_return", "alpha", "holding_days", "metric_ref",
                "observed_value", "comparator", "threshold", "series_fingerprint",
                "reflection", "gap_kinds"):
        merged[f"s_{key}"] = settlement_row[key]
    return _Merged(merged)


def build_premise_invalidated_event(
    *, decision_id: str, precondition_index: int, metric_ref: str,
    observed_value: Optional[float], comparator: str, threshold: float,
    evaluated_at: str, series_fingerprint: str,
) -> dict:
    """构造 `premise_invalidated` 事件（add-decision-consistency-and-premise-watch 3.3）。

    纯函数：不评测、不落库、不通知。六个字段是"三十秒内可回答"的最小事实——
    缺任何一个，看事件的人就得去翻账本才能知道该重新看哪个判断。

    注意 `observed_value` 允许为 None（指标点缺失也是一种失效形态），但
    `series_fingerprint` 不允许——没有指纹，"当时凭什么判失效"就无法复核。
    """
    if not series_fingerprint:
        raise ValueError("series_fingerprint 必填：没有指纹的失效判定无法复核")
    return {
        "event": "premise_invalidated",
        "decision_id": decision_id,
        "precondition_index": precondition_index,
        "metric_ref": metric_ref,
        "observed_value": observed_value,
        "comparator": comparator,
        "threshold": threshold,
        "evaluated_at": evaluated_at,
        "series_fingerprint": series_fingerprint,
    }


def _has_usable_prices(values: Sequence[Any]) -> bool:
    """序列里是否至少有一个可用价格（非 None 且为正）。

    只用于**缺口归类**：拒绝结算时判断"缺的是基准那一路"还是"标的价格那一路"，
    两者要补的数据完全不同。不参与结算算术——结算的严格校验在 `settlement_window`。
    """
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f) and f > 0:
            return True
    return False


def _compare(observed: float, comparator: str, threshold: float) -> bool:
    """阈值比较。`eq`/`neq` 用容差判等——浮点严格相等几乎总是错的。"""
    tol = 1e-9
    if comparator == "lt":
        return observed < threshold
    if comparator == "lte":
        return observed <= threshold
    if comparator == "gt":
        return observed > threshold
    if comparator == "gte":
        return observed >= threshold
    if comparator == "eq":
        return abs(observed - threshold) <= tol
    if comparator == "neq":
        return abs(observed - threshold) > tol
    raise LedgerError(f"comparator 非法：{comparator!r}")


def _series_fingerprint(series: Sequence[tuple[str, Optional[float]]]) -> str:
    """序列指纹：让"当时凭什么判 hit/miss"可复核，同时不留客户原始数据。

    只对 (日期, 值) 做摘要——值本身是客户数据，指纹不是。复核方拿同一序列重算
    指纹即可确认判定依据没被改动。
    """
    import hashlib

    h = hashlib.sha256()
    for d, v in series:
        h.update(f"{d}|{'' if v is None else v!r};".encode("utf-8"))
    return h.hexdigest()[:32]


def _migrate_to_caller(con: sqlite3.Connection) -> None:
    """把 caller 维度加进既有库（幂等：可重复执行）。

    **为什么要重建表而不是 ALTER TABLE ADD COLUMN**：`caller` 要进唯一索引，而
    SQLite 无法把列加进一个已存在的索引——只能按新 schema 建表再搬行。故这里显式
    rename → 建新表 → INSERT ... SELECT（旧行的 caller 一律为 `LEGACY`）→ drop 旧表。

    幂等的落点：`PRAGMA table_info` 里已经有 `caller` 就直接返回。第二次运行因此是
    空操作，不会产生第二份数据，也不会因为"新表已存在"而报错。
    """
    cols = {r[1] for r in con.execute("PRAGMA table_info(decisions)")}
    if not cols or "caller" in cols:
        return  # 新库（建表已带 caller）或已迁移

    con.execute("ALTER TABLE decisions RENAME TO decisions_old")
    for stmt in SCHEMA_STATEMENTS:
        if "CREATE TABLE IF NOT EXISTS decisions" in stmt or " ON decisions" in stmt:
            con.execute(stmt)
    # LEGACY：这些行产生于"账本还没有调用者维度"的时期。显式标注而非猜——运维据此
    # 知道这批记录不属于任何已知调用者，也不会被任何调用者的检索看到。
    con.execute(
        "INSERT INTO decisions (decision_id, caller, as_of, symbol, pack, skill,"
        " payload, target_weights, evidence, status, revises, revision_seq, created_at)"
        " SELECT decision_id, ?, as_of, symbol, pack, skill, payload, target_weights,"
        " evidence, status, revises, revision_seq, created_at FROM decisions_old",
        (LEGACY,),
    )
    con.execute("DROP TABLE decisions_old")


def _migrate_to_portfolio(con: sqlite3.Connection) -> None:
    """把 record_kind / portfolio_key 加进既有库（幂等：可重复执行）。

    **为什么要重建表而不是 ALTER TABLE**：`symbol` 原先 `NOT NULL`，而组合记录的 symbol
    必须为 NULL。SQLite 无法放宽列约束，只能按新 schema 建表再搬行——与
    `_migrate_to_caller` 同一手法。既有行一律 `record_kind='single'`、`portfolio_key=NULL`，
    故旧幂等键在新索引下逐条等价（`COALESCE(symbol, NULL)` 就是 symbol）。
    """
    cols = {r[1] for r in con.execute("PRAGMA table_info(decisions)")}
    if not cols or "record_kind" in cols:
        return  # 新库（建表已带）或已迁移

    con.execute("ALTER TABLE decisions RENAME TO decisions_old")
    for stmt in SCHEMA_STATEMENTS:
        if "CREATE TABLE IF NOT EXISTS decisions" in stmt or " ON decisions" in stmt:
            con.execute(stmt)
    con.execute(
        "INSERT INTO decisions (decision_id, caller, record_kind, as_of, symbol, portfolio_key,"
        " pack, skill, payload, target_weights, evidence, status, revises, revision_seq,"
        " created_at)"
        " SELECT decision_id, caller, 'single', as_of, symbol, NULL, pack, skill, payload,"
        " target_weights, evidence, status, revises, revision_seq, created_at"
        " FROM decisions_old"
    )
    con.execute("DROP TABLE decisions_old")


def _migrate_to_decision_v2(con: sqlite3.Connection) -> None:
    """把 v2 决策所需的列与阈值口径结算加进既有库（幂等：可重复执行）。

    两处改动都要**重建表**：
    * `decisions` 加 5 列——单靠 ALTER 加列无法同时加"三列全空或全齐"的 CHECK，
      而那条 CHECK 正是防止出现"半个 v2 记录"的唯一屏障。
    * `settlements` 要放宽 `entry_price` / `benchmark_*` / `alpha` 的 NOT NULL——SQLite
      不支持 `ALTER COLUMN ... DROP NOT NULL`，只能按新 schema 建表再搬行。

    历史结算行按 `rule_id='alpha_vs_benchmark'` 回填、`verdict` 由 `alpha > 0` 推导。
    **那次推导是新增判断，不是恢复原值**：老行本来没有 verdict 概念。迁移日志与任何
    基于历史数据的复盘输出都必须带这句，否则三个月后会有人把回填值当成当时就有的结论。
    **注意（2026-11-30 起）**：运行时的 `settle()` 已是**方向感知**（按 side 判 hit/miss），
    而本迁移里这条 `CASE WHEN alpha > 0` 是**仅用于极老库（pre-v2）的历史近似**——老行不带
    side，只能按 alpha 符号粗推；现网已是 v2+，不会走到这条路径。不要把此近似当成运行时口径。
    """
    dcols = {r[1] for r in con.execute("PRAGMA table_info(decisions)")}
    if dcols and "subject_kind" not in dcols:
        con.execute("ALTER TABLE decisions RENAME TO decisions_old_v2")
        for stmt in SCHEMA_STATEMENTS:
            if "CREATE TABLE IF NOT EXISTS decisions" in stmt or " ON decisions" in stmt:
                con.execute(stmt)
        con.execute(
            # series_ref 由 add-price-supply-and-caliber 4.5 引入；本迁移重建表时若不搬它，
            # 已落过 ref 的行会静默变 NULL（实测复现过）。两条迁移链叠在同一条 _init_schema 上，
            # 谁都没错，但缺口会丢数据——所以这里必须显式列出。
            "INSERT INTO decisions (decision_id, caller, record_kind, as_of, symbol,"
            " portfolio_key, pack, skill, payload, target_weights, series_ref, evidence,"
            " status, revises, revision_seq, created_at, subject_kind, subject_key, action,"
            " preconditions, settlement_spec)"
            " SELECT decision_id, caller, record_kind, as_of, symbol, portfolio_key,"
            " pack, skill, payload, target_weights, series_ref, evidence, status, revises,"
            " revision_seq, created_at, NULL, NULL, NULL, NULL, NULL"
            " FROM decisions_old_v2"
        )
        con.execute("DROP TABLE decisions_old_v2")

    scols = {r[1] for r in con.execute("PRAGMA table_info(settlements)")}
    if scols and "rule_id" not in scols:
        con.execute("ALTER TABLE settlements RENAME TO settlements_old_v2")
        for stmt in SCHEMA_STATEMENTS:
            if "CREATE TABLE IF NOT EXISTS settlements" in stmt or " ON settlements" in stmt:
                con.execute(stmt)
        con.execute(
            "INSERT INTO settlements (decision_id, settled_at, settlement_date, rule_id,"
            " verdict, entry_price, exit_price, raw_return, benchmark_symbol,"
            " benchmark_mapping, benchmark_entry_price, benchmark_exit_price,"
            " benchmark_return, alpha, holding_days, metric_ref, observed_value,"
            " comparator, threshold, series_fingerprint, reflection)"
            " SELECT decision_id, settled_at, settlement_date, 'alpha_vs_benchmark',"
            " CASE WHEN alpha > 0 THEN 'hit' ELSE 'miss' END,"
            " entry_price, exit_price, raw_return, benchmark_symbol, benchmark_mapping,"
            " benchmark_entry_price, benchmark_exit_price, benchmark_return, alpha,"
            " holding_days, NULL, NULL, NULL, NULL, NULL, reflection"
            " FROM settlements_old_v2"
        )
        con.execute("DROP TABLE settlements_old_v2")


def _migrate_to_series_ref(con: sqlite3.Connection) -> None:
    """给既有库补 `series_ref` 列（add-price-supply-and-caliber task 4.5）。

    列可空、无索引 → `ALTER TABLE ADD COLUMN` 即可，不必重建表。幂等：列已在就返回。
    新库由建表语句直接带该列，故这一步对新库是空操作。
    """
    cols = {r[1] for r in con.execute("PRAGMA table_info(decisions)")}
    if not cols or "series_ref" in cols:
        return
    con.execute("ALTER TABLE decisions ADD COLUMN series_ref TEXT")


def _migrate_to_thesis(con: sqlite3.Connection) -> None:
    """给既有库补 `thesis` 列（measure-hit-rate-by-thesis）。

    列可空、无索引、不进幂等键 → `ALTER TABLE ADD COLUMN` 即可，不必重建表。
    幂等：列已在就返回。新库由建表语句直接带该列，故对新库是空操作。
    """
    cols = {r[1] for r in con.execute("PRAGMA table_info(decisions)")}
    if not cols or "thesis" in cols:
        return
    con.execute("ALTER TABLE decisions ADD COLUMN thesis TEXT")


def _migrate_to_gap_kinds(con: sqlite3.Connection) -> None:
    """给既有库补 `gap_kinds` 列及其互斥约束（close-first-decision-loop）。

    **为什么这里必须重建表、不能 `ALTER TABLE ADD COLUMN`**：新列不是"随便加一列"，
    它带着一条表级 CHECK（`verdict='insufficient_data'` ⇔ `gap_kinds` 非空）。
    SQLite 无法给已存在的表追加 CHECK，只能按新 schema 建表再搬行——与
    `_migrate_to_decision_v2` 同一手法。若只 ALTER 加列而丢掉 CHECK，"有缺口却记了
    hit"这种半态就重新变成可写入的，而那正是本列存在的理由。

    既有行一律 `gap_kinds = NULL`：它们产生于"缺口还没有名字"的时期，且按上面的
    CHECK，非 insufficient_data 的结论本来就该留空。真实库当前 0 行，回填成本为零；
    即便有历史行，语义也不变（那时的 insufficient_data 行没有缺口信息，NULL 是事实）。

    幂等：列已在就返回；新库由建表语句直接带该列，此步为空操作。
    """
    scols = {r[1] for r in con.execute("PRAGMA table_info(settlements)")}
    if not scols or "gap_kinds" in scols:
        return
    con.execute("ALTER TABLE settlements RENAME TO settlements_old_gap")
    for stmt in SCHEMA_STATEMENTS:
        if "CREATE TABLE IF NOT EXISTS settlements" in stmt or " ON settlements" in stmt:
            con.execute(stmt)
    con.execute(
        "INSERT INTO settlements (decision_id, settled_at, settlement_date, rule_id,"
        " verdict, entry_price, exit_price, raw_return, benchmark_symbol,"
        " benchmark_mapping, benchmark_entry_price, benchmark_exit_price,"
        " benchmark_return, alpha, holding_days, metric_ref, observed_value,"
        " comparator, threshold, series_fingerprint, reflection, gap_kinds)"
        " SELECT decision_id, settled_at, settlement_date, rule_id, verdict, entry_price,"
        " exit_price, raw_return, benchmark_symbol, benchmark_mapping,"
        " benchmark_entry_price, benchmark_exit_price, benchmark_return, alpha,"
        " holding_days, metric_ref, observed_value, comparator, threshold,"
        " series_fingerprint, reflection, NULL"
        " FROM settlements_old_gap"
    )
    con.execute("DROP TABLE settlements_old_gap")


def _migrate_to_superseded(con: sqlite3.Connection) -> None:
    """给 `status` 加 superseded 并把既有「被修订的 pending 旧版」回填（幂等）。

    SQLite 不能给已有表追加 CHECK，只能按新 schema 重建 decisions——与
    `_migrate_to_gap_kinds` 同一手法。已 settled 的旧版保留结算事实（design D1），
    由聚合的 tip 过滤排除，不被回填改写。回填是纯 UPDATE，重复执行结果不变。
    """
    check = "status IN ('pending', 'settled', 'superseded')"
    row = con.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'decisions'"
    ).fetchone()
    if row is None:
        return  # 新库：表还没建，SCHEMA_STATEMENTS 直接带 superseded
    if check not in row["sql"]:
        con.execute("ALTER TABLE decisions RENAME TO decisions_old_superseded")
        for stmt in SCHEMA_STATEMENTS:
            if "CREATE TABLE IF NOT EXISTS decisions" in stmt or " ON decisions" in stmt:
                con.execute(stmt)
        con.execute(
            "INSERT INTO decisions (decision_id, caller, record_kind, as_of, symbol,"
            " portfolio_key, pack, skill, payload, target_weights, series_ref, evidence,"
            " status, revises, revision_seq, created_at, subject_kind, subject_key, action,"
            " preconditions, settlement_spec, thesis)"
            " SELECT decision_id, caller, record_kind, as_of, symbol, portfolio_key, pack,"
            " skill, payload, target_weights, series_ref, evidence, status, revises,"
            " revision_seq, created_at, subject_kind, subject_key, action, preconditions,"
            " settlement_spec, thesis FROM decisions_old_superseded"
        )
        # RENAME 会把子表外键改指向旧表名；重建两张子表把引用拨回 decisions，
        # 否则 DROP 旧表违反外键、或之后所有结算写入都指向已删的表。
        for table in ("settlements", "portfolio_settlements"):
            if con.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
            ).fetchone() is None:
                continue
            old = f"{table}_old_sup"
            con.execute(f"ALTER TABLE {table} RENAME TO {old}")
            for stmt in SCHEMA_STATEMENTS:
                if f"CREATE TABLE IF NOT EXISTS {table} " in stmt:
                    con.execute(stmt)
            cols = ", ".join(r[1] for r in con.execute(f"PRAGMA table_info({old})"))
            con.execute(f"INSERT INTO {table} ({cols}) SELECT {cols} FROM {old}")
            con.execute(f"DROP TABLE {old}")
        con.execute("DROP TABLE decisions_old_superseded")
    con.execute(
        "UPDATE decisions SET status = 'superseded' WHERE status = 'pending' "
        "AND EXISTS (SELECT 1 FROM decisions r WHERE r.revises = decisions.decision_id)"
    )


class LedgerStore:
    """决策账本：追加式记录（幂等 + 修订）+ 到期结算 + 点内检索 + 聚合。

    每次操作开一条短连接（WAL + `foreign_keys=ON` + `busy_timeout`），用完即关：
    SQLite 连接不可跨线程共享，短连接让线程/进程并发落到同一套锁语义上，
    也让"进程中断"测试里的连接天然干净（没有跨调用的残留状态）。
    """

    def __init__(
        self,
        db_path: Optional[os.PathLike | str] = None,
        *,
        benchmark_map: Optional[Mapping[str, str]] = None,
        holding_days: int = DEFAULT_HOLDING_DAYS,
        timeout: float = BUSY_TIMEOUT_MS / 1000.0,
        id_factory: Optional[Callable[[], str]] = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self.benchmark_map: dict[str, str] = dict(
            DEFAULT_BENCHMARK_MAP if benchmark_map is None else benchmark_map
        )
        self.holding_days = check_holding_days(holding_days)
        self.timeout = float(timeout)
        #: `decision_id` 生成器。缺省是 uuid4 派生（无需协调、并发下天然不撞）。
        #: 需要**逐位可复现**的调用方（端到端演练 / 报告比对）传一个确定性生成器——
        #: 与"注入时钟"同一个手法：把不确定性收到一个可替换的接缝上，而不是让
        #: 随机 id 渗进被比较的结果里。
        self.id_factory: Callable[[], str] = id_factory or _new_decision_id
        self._init_schema()

    # ── 连接与事务 ────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if db.is_pg():
            return db.connect(self.db_path)
        con = sqlite3.connect(
            str(self.db_path), timeout=self.timeout,
            isolation_level=None,  # 显式事务：BEGIN 由本层发，不靠驱动隐式开
        )
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        con.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        return con

    def _init_schema(self) -> None:
        if db.is_pg():
            # PG schema 由 db._ensure_pg_schema 幂等建好；SQLite 旧库迁移只在 SQLite 路径跑。
            con = self._connect()
            try:
                con.commit()
            finally:
                con.close()
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            # 两个迁移都在建表之前跑：它们各自幂等，旧库走"rename → 按新 schema 建表
            # → 搬行"，新库直接返回。索引必须等迁移完成后再建，否则旧表上会缺列。
            _migrate_to_caller(con)
            _migrate_to_portfolio(con)
            _migrate_to_series_ref(con)
            _migrate_to_thesis(con)
            _migrate_to_decision_v2(con)
            # 必须在 decision_v2 之后：那条迁移在旧库上会按新 schema 重建 settlements，
            # 而新 schema 已含 gap_kinds；先跑本步会让重建把刚加的列再搬一遍。
            _migrate_to_gap_kinds(con)
            _migrate_to_superseded(con)
            for stmt in SCHEMA_STATEMENTS:
                con.execute(stmt)
            con.execute("COMMIT")
        except BaseException:
            try:
                con.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            con.close()

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """写事务：`BEGIN IMMEDIATE`（立刻取写锁，见模块文档）→ COMMIT / ROLLBACK。

        任何异常（含 `SettlementRefused`）都回滚：被拒的写入不留下任何痕迹
        （"半窗 alpha 不入账"与"半行不可能出现"是同一个机制）。
        """
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            yield con
            con.execute("COMMIT")
        except BaseException:
            try:
                con.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            con.close()

    @contextmanager
    def _read(self) -> Iterator[sqlite3.Connection]:
        con = self._connect()
        try:
            yield con
        finally:
            con.close()

    # ── 追加（含幂等与修订）────────────────────────────────────

    def record(
        self,
        *,
        caller: str,
        as_of: str,
        symbol: Optional[str] = None,
        pack: str,
        skill: str,
        payload: Any,
        record_kind: str = "single",
        portfolio_key: Optional[str] = None,
        target_weights: Any = None,
        evidence: Optional[Sequence[str]] = None,
        series_ref: Optional[Any] = None,
        thesis: Optional[str] = None,
        revises: Optional[str] = None,
        now: Optional[str] = None,
    ) -> dict:
        """追加一条决策：`payload` 是契约实例（`Rating`，可选关联 `TargetWeights`）。

        - 幂等键 = `(caller, as_of, symbol, pack, skill)`。同键重复提交**不抛异常**：
          返回既有 `decision_id` 且 `created=False`（spec 要求"被拒"与"给出既有 id"
          同时可见，抛异常会让后者无法表达），库行数逐字不变（结果带 `counts`）。
        - `revises=<decision_id>`：提交修订 → 新行、`revises` 指向被修订记录、
          `revision_seq` 递增。被修订的必须是**当前 tip**（链是线性的，账本不裁决分叉）；
          内容与 tip 逐字相同 → 幂等返回 tip（`reason="revision_duplicate"`）。
        - `payload` 必须是合法 `Rating`；其 `as_of/subject/producer.pack/skill`
          必须与记录的键逐项一致（不一致即拒绝并点名两边，不静默取信其中一边）。
          同一判定要挂组合权重时传 `target_weights`（`TargetWeights`）。
        """
        a = check_iso_date(as_of, name="as_of")
        kind = (record_kind or "single").strip()
        if kind not in ("single", "portfolio"):
            raise LedgerError(
                f"record_kind={record_kind!r} must be 'single' or 'portfolio'"
            )
        pk = self._require_text(pack, name="pack")
        sk = self._require_text(skill, name="skill")
        created_at = now if now is not None else _utc_now()
        # 可选论点标识：不参与幂等键，只作为聚合分组线索存储。
        th = self._require_text(thesis, name="thesis") if thesis is not None else None

        # 主体字段与种类必须一致：同时给出或同时缺失都是错误。这里显式判而不是靠
        # CHECK 约束兜底，因为要给出"哪两个字段冲突"的可读错误（约束只报 constraint failed）。
        has_sym = symbol is not None and str(symbol).strip() != ""
        has_pkey = portfolio_key is not None and str(portfolio_key).strip() != ""
        if kind == "single":
            if not has_sym:
                raise LedgerError("record_kind='single' requires symbol")
            if has_pkey:
                raise LedgerError(
                    "record_kind='single' must not carry portfolio_key "
                    f"(got {portfolio_key!r})"
                )
        else:
            if not has_pkey:
                raise LedgerError("record_kind='portfolio' requires portfolio_key")
            if has_sym:
                raise LedgerError(
                    "record_kind='portfolio' must not carry symbol "
                    f"(got {symbol!r}); the subject of a portfolio record is portfolio_key"
                )

        subject = self._require_text(symbol if kind == "single" else portfolio_key, name="subject")
        sym = symbol if kind == "single" else None

        checked = self._check_payload(
            payload, as_of=a, symbol=subject, pack=pk, skill=sk, record_kind=kind
        )
        ref_json = self._check_series_ref(series_ref)
        tw_json = self._check_target_weights(target_weights)
        refs = self._check_evidence(evidence, payload=checked)
        payload_json = _json_dumps(checked)
        evidence_json = _json_dumps(refs)

        key = {
            "caller": caller, "record_kind": kind, "as_of": a, "subject": subject,
            "symbol": sym, "portfolio_key": (subject if kind == "portfolio" else None),
            "pack": pk, "skill": sk,
            "series_ref_json": ref_json,
        }
        if revises is not None:
            return self._append_revision(
                key, payload_json=payload_json, target_weights_json=tw_json,
                evidence_json=evidence_json, revises=self._require_text(revises, name="revises"),
                created_at=created_at, thesis=th,
            )
        return self._append_initial(
            key, payload_json=payload_json, target_weights_json=tw_json,
            evidence_json=evidence_json, created_at=created_at, thesis=th,
        )

    def _append_initial(self, key: dict, *, payload_json: str, target_weights_json: Optional[str],
                        evidence_json: str, created_at: str,
                        thesis: Optional[str] = None) -> dict:
        with self._write_tx() as con:
            existing = self._initial_row(con, **key)
            if existing is not None:
                return self._result(con, existing["decision_id"], created=False,
                                    reason="duplicate_key")
            decision_id = self.id_factory()
            con.execute(
                "INSERT INTO decisions (decision_id, caller, record_kind, as_of, symbol,"
                " portfolio_key, pack, skill, payload, target_weights, series_ref, evidence,"
                " status, revises, revision_seq, created_at, thesis) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL, 0, ?, ?)",
                (decision_id, key["caller"], key["record_kind"], key["as_of"], key["symbol"],
                 key["portfolio_key"], key["pack"], key["skill"], payload_json,
                 target_weights_json, key.get("series_ref_json"), evidence_json, created_at,
                 thesis),
            )
            return self._result(con, decision_id, created=True, reason="created")

    def _append_revision(self, key: dict, *, payload_json: str, target_weights_json: Optional[str],
                         evidence_json: str, created_at: str, revises: str,
                         thesis: Optional[str] = None) -> dict:
        with self._write_tx() as con:
            target = con.execute(
                "SELECT * FROM decisions WHERE decision_id = ?", (revises,)
            ).fetchone()
            if target is None:
                raise UnknownDecision(
                    f"revises={revises!r}: no such decision in the ledger; a revision must "
                    f"point at an existing decision_id"
                )
            for field in ("record_kind", "as_of", "symbol", "portfolio_key", "pack", "skill"):
                if target[field] != key[field]:
                    raise RevisionConflict(
                        f"revises={revises!r} has {field}={target[field]!r} but the revision was "
                        f"submitted with {field}={key[field]!r}; a revision keeps the idempotency "
                        f"key of the record it revises"
                    )
            tip = self._tip_row(con, **key)
            same_content = (
                tip["payload"] == payload_json
                and tip["target_weights"] == target_weights_json
                and tip["evidence"] == evidence_json
            )
            if tip["decision_id"] != revises and not same_content:
                raise RevisionConflict(
                    f"revises={revises!r} is not the current revision tip "
                    f"({tip['decision_id']!r}, revision_seq={tip['revision_seq']}); a revision "
                    f"must target the tip so the chain stays linear"
                )
            if same_content:
                # 内容逐字相同：这是重复提交（不是一次真修订），幂等返回 tip。
                return self._result(con, tip["decision_id"], created=False,
                                    reason="revision_duplicate")
            decision_id = self.id_factory()
            # 修订默认继承被修订记录的 thesis，除非显式给了新值。
            rev_thesis = thesis if thesis is not None else target["thesis"]
            con.execute(
                "INSERT INTO decisions (decision_id, caller, record_kind, as_of, symbol,"
                " portfolio_key, pack, skill, payload, target_weights, series_ref, evidence,"
                " status, revises, revision_seq, created_at, thesis) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)",
                (decision_id, key["caller"], key["record_kind"], key["as_of"], key["symbol"],
                 key["portfolio_key"], key["pack"], key["skill"], payload_json,
                 target_weights_json, key.get("series_ref_json"), evidence_json,
                 tip["decision_id"], int(tip["revision_seq"]) + 1, created_at, rev_thesis),
            )
            # 旧版退出结算/统计口径：同一事务内置 superseded，已 settled 的旧版
            # 保留结算事实（tip 过滤在聚合里），故只改 pending。
            con.execute(
                "UPDATE decisions SET status = 'superseded' "
                "WHERE decision_id = ? AND status = 'pending'",
                (tip["decision_id"],),
            )
            return self._result(con, decision_id, created=True, reason="revision_created",
                                revises_override=tip["decision_id"])

    # ── 结算 ─────────────────────────────────────────────────

    def settle(
        self,
        *,
        decision_id: str,
        symbol_dates: Sequence[Any],
        symbol_prices: Sequence[Any],
        benchmark_dates: Sequence[Any],
        benchmark_prices: Sequence[Any],
        as_of: str,
        reflection: Optional[str] = None,
        benchmark_symbol: Optional[str] = None,
        holding_days: Optional[int] = None,
        series_ref: Optional[Any] = None,
        now: Optional[str] = None,
    ) -> dict:
        """到期结算一条决策：价格序列由**调用方传入**，账本不取数、不联网。

        - 幂等：已有结算行 → 返回既有结果、不插入第二行（`created=False`）。
          若本次传了与既有**不同**的反思，既有行不被改写，结果里
          `reflection_ignored=True` 提示未生效（追加语义：已落记录不就地改写）。
        - 持有期未满 → `SettlementRefused`（带 `missing_trading_days`），**不落任何行**、
          状态保持 `pending`——"半窗 alpha"比"没有 alpha"更坏（design.md D4）。
        - 基准：显式 `benchmark_symbol` 永远优先；否则按市场后缀映射（可配置），
          结果与库行都标注基准是怎么定的（`benchmark_mapping`）。
        - 持有期按**交易日**计，交易日历由传入序列的日期集合隐式给出。
        """
        a = check_iso_date(as_of, name="as_of")
        did = self._require_text(decision_id, name="decision_id")
        hd = check_holding_days(self.holding_days if holding_days is None else holding_days)
        settled_at = now if now is not None else _utc_now()

        with self._write_tx() as con:
            row = con.execute(
                "SELECT * FROM decisions WHERE decision_id = ?", (did,)
            ).fetchone()
            if row is None:
                raise UnknownDecision(
                    f"no decision {did!r} in the ledger; settle() works on a recorded decision"
                )
            self._require_settle_tip(con, row)
            if row["record_kind"] != "single":
                raise LedgerError(
                    f"decision {did!r} has record_kind={row['record_kind']!r}; "
                    "settle() only settles single-symbol records "
                    "(use settle_portfolio() for a portfolio record)"
                )
            existing = self._settlement_row(con, did)
            if existing is not None:
                ignored = reflection is not None and reflection != existing["reflection"]
                return self._settlement_result(con, existing, created=False,
                                               reason="duplicate_settlement",
                                               reflection_ignored=ignored)

            # 结算侧口径断言（add-price-supply-and-caliber 4.5）：
            # 落账时记了 ref、本次结算也带了 ref → 比对；不一致按开关处置。
            caliber = self._assert_caliber(row, series_ref)

            bench = resolve_benchmark(
                row["symbol"], explicit=benchmark_symbol, mapping=self.benchmark_map
            )
            try:
                window = settlement_window(
                    entry_date=row["as_of"],
                    symbol_dates=symbol_dates,
                    symbol_values=symbol_prices,
                    benchmark_dates=benchmark_dates,
                    benchmark_values=benchmark_prices,
                    as_of=a,
                    holding_days=hd,
                    benchmark_symbol=bench["benchmark_symbol"],
                )
            except SettlementRefused as exc:
                # 拒绝落行是对的（半窗 alpha 比没有 alpha 更坏），但"拒绝"必须说清
                # **该去补哪一路**——否则调用方只知道"结不了"，会原地重试。
                # 缺口归类只在这一刻做：基准整条序列没有可用价 ⇒ 缺基准；否则 ⇒ 缺标的价。
                gap = ("benchmark_series" if not _has_usable_prices(benchmark_prices)
                       else "price_watermark")
                raise SettlementRefused(
                    f"{exc}；缺口={gap}",
                    missing_trading_days=getattr(exc, "missing_trading_days", None),
                    gap_kinds=gap,
                ) from exc
            # verdict 方向感知（make-decision-hit-rate-direction-aware）：由决策的 side
            # 与 alpha 共同决定，MUST NOT 只凭 alpha 符号。看空(sell)在标的跑输(alpha<0)
            # 时才算 hit；看多(buy)在跑赢(alpha>0)时算 hit；alpha==0 一律 miss；
            # hold/缺方向 无从判定 → insufficient_data 且 gap_kinds=no_direction（复用三态）。
            _payload = _json_loads(row["payload"]) or {}
            _side = _payload.get("side") if isinstance(_payload, dict) else None
            verdict, verdict_gap = _verdict_from_direction(_side, window["alpha"])
            con.execute(
                "INSERT INTO settlements (decision_id, settled_at, settlement_date, rule_id, "
                "verdict, entry_price, exit_price, raw_return, benchmark_symbol, "
                "benchmark_mapping, benchmark_entry_price, benchmark_exit_price, "
                "benchmark_return, alpha, holding_days, gap_kinds, reflection)"
                " VALUES (?, ?, ?, 'alpha_vs_benchmark', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (did, settled_at, window["exit_date"], verdict, window["entry_price"],
                 window["exit_price"], window["raw_return"], window["benchmark_symbol"],
                 bench["mapping"], window["benchmark_entry_price"],
                 window["benchmark_exit_price"], window["benchmark_return"], window["alpha"],
                 window["holding_days"], verdict_gap, reflection),
            )
            con.execute("UPDATE decisions SET status = 'settled' WHERE decision_id = ?", (did,))
            stored = self._settlement_row(con, did)
            out = self._settlement_result(con, stored, created=True, reason="settled",
                                          reflection_ignored=False)
            out["caliber"] = caliber
            return out

    def settle_metric_threshold(
        self,
        *,
        decision_id: str,
        dates: Sequence[Any],
        values: Sequence[Any],
        as_of: str,
        comparator: Optional[str] = None,
        threshold: Optional[float] = None,
        reflection: Optional[str] = None,
        window_end: Optional[str] = None,
        now: Optional[str] = None,
    ) -> dict:
        """按指标阈值结算一条决策（`metric_threshold` 口径）。

        与价格口径的分工：那个问"跑赢基准多少"，这个问"指标有没有达到阈值"。
        经营决策没有基准、没有成交价，只有这一种问法。

        **四条不可退让**：

        1. 序列由**调用方传入**，账本不取数、不联网。经营指标住在客户 cell 里，
           账本只留 `metric_ref`、观测值、阈值与序列指纹——客户数据一行不出 cell。
        2. 数据不足记 `insufficient_data`，**MUST NOT** 记 `miss`。把"不知道"当成
           "判断错了"，会让复盘系统性地低估一个模式的准确率，而且再也查不出来。
        3. 数据不足时**照样落一行结算**（`verdict='insufficient_data'`），不让记录停在
           `pending` 而不给原因——那会让复盘误以为"还没到期"，一直等一个永不到来的结算。
        4. **判定依据是记录，不是调用方**：`comparator`/`threshold` 取自决策
           `payload.expected_outcome`；调用方传值只作一致性校验，不一致即拒绝。
           否则结算的是"调用方此刻的口径"，复盘看到的审计行会与决策页永久矛盾。

        与价格口径不同，这里**没有"持有期未满就拒结算"**：阈值结算的观察窗由
        `window_end`（或 `as_of`）界定，窗未走完就如实记 `insufficient_data`。
        拒绝落行的语义只适用于"价格口径不能用半窗算 alpha"那种情形。
        """
        a = check_iso_date(as_of, name="as_of")
        did = self._require_text(decision_id, name="decision_id")
        settled_at = now if now is not None else _utc_now()
        if comparator is not None and comparator not in ("lt", "lte", "gt", "gte", "eq", "neq"):
            raise LedgerError(
                f"comparator 非法：{comparator!r}；合法集合 "
                "['lt', 'lte', 'gt', 'gte', 'eq', 'neq']"
            )
        arg_threshold = (_clean_float(threshold, name="threshold")
                         if threshold is not None else None)
        end = check_iso_date(window_end or a, name="window_end")
        if end > a:
            raise LedgerError(f"window_end ({end}) 晚于 as_of ({a})：不得用未来窗口结算")

        series = build_series(dates, values, name="metric")
        # 未来点拒绝：与价格口径同一姿态——结算只能用 as_of 当时已知的数据。
        # 静默截断会让"用了未来数据"看起来像"窗口就这么长"，两种情形在结果里同形。
        future = [d for d, _v in series if d > a]
        if future:
            raise LedgerError(
                f"序列含晚于 as_of={a} 的数据点：{', '.join(future[:5])}"
                + (" 等" if len(future) > 5 else "")
                + "；结算不得使用未来数据"
            )
        fingerprint = _series_fingerprint(series)

        with self._write_tx() as con:
            row = con.execute(
                "SELECT * FROM decisions WHERE decision_id = ?", (did,)
            ).fetchone()
            if row is None:
                raise UnknownDecision(
                    f"no decision {did!r} in the ledger; settle() works on a recorded decision"
                )
            self._require_settle_tip(con, row)
            if row["record_kind"] != "single":
                raise LedgerError(
                    f"decision {did!r} has record_kind={row['record_kind']!r}; "
                    "settle_metric_threshold() only settles single-symbol records "
                    "(use settle_portfolio() for a portfolio record)"
                )
            payload = _json_loads(row["payload"]) or {}
            rule_id = (payload.get("settlement_rule_id")
                       if isinstance(payload, dict) else None)
            if rule_id != "metric_threshold":
                raise LedgerError(
                    f"决策 {did} 的 payload.settlement_rule_id={rule_id!r}；"
                    "阈值结算只接受 settlement_rule_id='metric_threshold' 的记录"
                )
            expected = (payload.get("expected_outcome")
                        if isinstance(payload, dict) else None)
            if not isinstance(expected, dict):
                raise LedgerError(
                    f"决策 {did} 的 payload 缺少 expected_outcome 对象；"
                    "阈值结算必须按记录口径判定"
                )
            rec_comparator = expected.get("comparator")
            if rec_comparator not in ("lt", "lte", "gt", "gte", "eq", "neq"):
                raise LedgerError(
                    f"决策 {did} 的 expected_outcome.comparator={rec_comparator!r} 缺失或非法；"
                    "合法集合 ['lt', 'lte', 'gt', 'gte', 'eq', 'neq']"
                )
            rec_threshold_raw = expected.get("threshold")
            if (not isinstance(rec_threshold_raw, (int, float))
                    or isinstance(rec_threshold_raw, bool)):
                raise LedgerError(
                    f"决策 {did} 的 expected_outcome.threshold={rec_threshold_raw!r} "
                    "缺失或不是有限数值"
                )
            rec_threshold = _clean_float(rec_threshold_raw,
                                         name="expected_outcome.threshold")
            metric_ref = expected.get("metric_ref")
            if not isinstance(metric_ref, str) or not metric_ref.strip():
                raise LedgerError(
                    f"决策 {did} 的 payload 缺少 expected_outcome.metric_ref；"
                    "阈值结算必须知道依据哪个指标"
                )
            # 调用方传值只作一致性校验：宁可拒绝，也不静默改用另一套口径。
            if comparator is not None and comparator != rec_comparator:
                raise LedgerError(
                    f"比较口径不一致：调用方传 comparator={comparator!r}，"
                    f"决策记录 expected_outcome.comparator={rec_comparator!r}"
                )
            if arg_threshold is not None and arg_threshold != rec_threshold:
                raise LedgerError(
                    f"阈值不一致：调用方传 threshold={arg_threshold!r}，"
                    f"决策记录 expected_outcome.threshold={rec_threshold!r}"
                )
            existing = self._settlement_row(con, did)
            if existing is not None:
                ignored = reflection is not None and reflection != existing["reflection"]
                return self._settlement_result(con, existing, created=False,
                                               reason="duplicate_settlement",
                                               reflection_ignored=ignored)

            in_window = [p for p in series if p[0] <= end]
            if not in_window:
                verdict = "insufficient_data"
                observed = None
                reason = "insufficient_data"
                gap_kinds = "metric_observation"
            else:
                observed = in_window[-1][1] if in_window[-1][1] is not None else None
                if observed is None:
                    verdict = "insufficient_data"
                    reason = "insufficient_data"
                    gap_kinds = "metric_observation"
                else:
                    verdict = "hit" if _compare(observed, rec_comparator, rec_threshold) else "miss"
                    reason = "settled"
                    gap_kinds = None

            con.execute(
                "INSERT INTO settlements (decision_id, settled_at, settlement_date, rule_id, "
                "verdict, metric_ref, observed_value, comparator, threshold, "
                "series_fingerprint, reflection, gap_kinds)"
                " VALUES (?, ?, ?, 'metric_threshold', ?, ?, ?, ?, ?, ?, ?, ?)",
                (did, settled_at, end, verdict,
                 metric_ref, observed, rec_comparator, rec_threshold,
                 fingerprint, reflection, gap_kinds),
            )
            con.execute("UPDATE decisions SET status = 'settled' WHERE decision_id = ?", (did,))
            stored = self._settlement_row(con, did)
            return self._settlement_result(con, stored, created=True, reason=reason,
                                           reflection_ignored=False)

    def settle_portfolio(
        self,
        *,
        decision_id: str,
        legs: Mapping[str, tuple[Sequence[Any], Sequence[Any]]],
        benchmark_dates: Sequence[Any],
        benchmark_prices: Sequence[Any],
        as_of: str,
        benchmark_symbol: str,
        reflection: Optional[str] = None,
        holding_days: Optional[int] = None,
        now: Optional[str] = None,
    ) -> dict:
        """到期结算一条**组合**记录：整期权重 + 全部标的价格序列 + 基准序列。

        - 权重取自记录的 `payload`（`PortfolioIntent`），**不接受调用方另传一份**：
          否则"这笔单依据哪份权重"会有两个答案，而两份迟早不一致。
        - 整期原子：任一腿不覆盖持有期 → 整次拒绝，记录保持 `pending`（不落半行）。
        - 幂等：已有组合结算行 → 返回既有结果，不插第二行。
        - 现金部分收益记零并单独报出，不摊进标的收益。
        - 基准必须显式给出：组合没有单一标的可做后缀映射。
        """
        a = check_iso_date(as_of, name="as_of")
        did = self._require_text(decision_id, name="decision_id")
        hd = check_holding_days(self.holding_days if holding_days is None else holding_days)
        settled_at = now if now is not None else _utc_now()

        with self._write_tx() as con:
            row = con.execute(
                "SELECT * FROM decisions WHERE decision_id = ?", (did,)
            ).fetchone()
            if row is None:
                raise UnknownDecision(
                    f"no decision {did!r} in the ledger; settle_portfolio() works on a "
                    "recorded decision"
                )
            self._require_settle_tip(con, row)
            if row["record_kind"] != "portfolio":
                raise LedgerError(
                    f"decision {did!r} has record_kind={row['record_kind']!r}; "
                    "settle_portfolio() only settles portfolio records "
                    "(use settle() for a single-symbol record)"
                )

            existing = con.execute(
                "SELECT * FROM portfolio_settlements WHERE decision_id = ?", (did,)
            ).fetchone()
            if existing is not None:
                ignored = reflection is not None and reflection != existing["reflection"]
                return self._portfolio_settlement_result(
                    existing, created=False, reason="duplicate_settlement",
                    reflection_ignored=ignored,
                )

            payload = _json_loads(row["payload"]) or {}
            weights = payload.get("weights") or {}
            if not weights:
                raise SettlementRefused(
                    f"decision {did!r} carries no weights; an empty portfolio cannot be settled"
                )

            window = portfolio_settlement_window(
                entry_date=row["as_of"],
                legs=legs,
                weights=weights,
                benchmark_dates=benchmark_dates,
                benchmark_values=benchmark_prices,
                as_of=a,
                holding_days=hd,
                benchmark_symbol=benchmark_symbol,
            )
            con.execute(
                "INSERT INTO portfolio_settlements (decision_id, settled_at, settlement_date,"
                " raw_return, invested_weight, cash_weight, cash_return, benchmark_symbol,"
                " benchmark_mapping, benchmark_return, alpha, holding_days, legs, reflection)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (did, settled_at, window["exit_date"], window["raw_return"],
                 window["invested_weight"], window["cash_weight"], window["cash_return"],
                 window["benchmark_symbol"], "explicit", window["benchmark_return"],
                 window["alpha"], window["holding_days"],
                 _json_dumps(window["leg_returns"]), reflection),
            )
            con.execute("UPDATE decisions SET status = 'settled' WHERE decision_id = ?", (did,))
            stored = con.execute(
                "SELECT * FROM portfolio_settlements WHERE decision_id = ?", (did,)
            ).fetchone()
            return self._portfolio_settlement_result(
                stored, created=True, reason="settled", reflection_ignored=False
            )

    @staticmethod
    def _portfolio_settlement_result(row: sqlite3.Row, *, created: bool, reason: str,
                                     reflection_ignored: bool) -> dict:
        return {
            "decision_id": row["decision_id"],
            "created": created,
            "reason": reason,
            "reflection_ignored": reflection_ignored,
            "settlement": {
                "settled_at": row["settled_at"],
                "settlement_date": row["settlement_date"],
                "raw_return": _clean_float_or_none(row["raw_return"], name="raw_return"),
                "invested_weight": _clean_float(row["invested_weight"], name="invested_weight"),
                "cash_weight": _clean_float(row["cash_weight"], name="cash_weight"),
                "cash_return": _clean_float(row["cash_return"], name="cash_return"),
                "benchmark_symbol": row["benchmark_symbol"],
                "benchmark_mapping": row["benchmark_mapping"],
                "benchmark_return": _clean_float_or_none(row["benchmark_return"], name="benchmark_return"),
                "alpha": _clean_float_or_none(row["alpha"], name="alpha"),
                "holding_days": int(row["holding_days"]),
                "leg_returns": _json_loads(row["legs"]) or {},
                "reflection": row["reflection"],
            },
        }

    # ── 查询 ─────────────────────────────────────────────────

    def existing_decision_ids(self, *, caller: str, ids: Sequence[str]) -> set[str]:
        """在**本人**范围内解析这些标识：返回确实存在的那些。

        为什么要按 `caller` 圈定：组合意图的 `derived_from` 必须"可解析"（spec
        `portfolio-intent-contract`「出处必填且可解析」），而"存在"只可能是**调用者自己
        账本里的存在**——别人的判定对他不可见，拿别人的 id 来当自己的出处属于越界。
        """
        wanted = [str(i) for i in (ids or []) if str(i)]
        if not wanted:
            return set()
        marks = ",".join("?" for _ in wanted)
        with self._read() as con:
            rows = con.execute(
                f"SELECT decision_id FROM decisions WHERE caller = ? "
                f"AND decision_id IN ({marks})",
                (str(caller), *wanted),
            ).fetchall()
        return {str(r[0]) for r in rows}

    def get(self, decision_id: str) -> Optional[dict]:
        """单条快照：判定快照 + 结算结果（`pending` 记录的 `settlement` 为 null）。"""
        with self._read() as con:
            row = con.execute(
                "SELECT * FROM decisions WHERE decision_id = ?", (str(decision_id),)
            ).fetchone()
            if row is None:
                return None
            return self._decision_item(con, row)

    def retrieve(
        self,
        *,
        caller: str,
        symbol: str,
        as_of: str,
        n_same: int = 5,
        m_cross: int = 3,
        pack: Optional[str] = None,
    ) -> dict:
        """点内检索：只回**结算日 ≤ `as_of`** 的记录，按结算日倒序。

        只回**本人（`caller`）**的记录——账本按调用者隔离，一个调用者的判定对另一个
        调用者不可见（隔离落在 SQL 的 WHERE 里，不是应用层过滤）。
        同标的最多 `n_same` 条、跨标的教训最多 `m_cross` 条（默认 5 / 3，可配）。
        `as_of` 之后才结算的记录不出现在结果里——点内过滤落在 SQL 层，不依赖调用方
        自觉（design.md D5：这正是蓝本到 v0.6.0 才修的 #1251 号 bug）。
        空账本 / 无匹配 → 两个空数组，不报错。
        """
        a = check_iso_date(as_of, name="as_of")
        sym = self._require_text(symbol, name="symbol")
        n = self._require_limit(n_same, name="n_same")
        m = self._require_limit(m_cross, name="m_cross")
        pack_f = None if pack is None else self._require_text(pack, name="pack")

        where = ["s.settlement_date <= ?", "d.caller = ?"]
        args: list[Any] = [a, caller]
        if pack_f is not None:
            where.append("d.pack = ?")
            args.append(pack_f)
        sql = (
            "SELECT d.*, s.settled_at AS s_settled_at, s.settlement_date AS s_settlement_date, "
            "s.entry_price AS s_entry_price, s.exit_price AS s_exit_price, "
            "s.raw_return AS s_raw_return, s.benchmark_symbol AS s_benchmark_symbol, "
            "s.benchmark_mapping AS s_benchmark_mapping, s.benchmark_return AS s_benchmark_return, "
            "s.alpha AS s_alpha, s.holding_days AS s_holding_days, s.reflection AS s_reflection, "
            "s.rule_id AS s_rule_id, s.verdict AS s_verdict, s.metric_ref AS s_metric_ref, "
            "s.observed_value AS s_observed_value, s.comparator AS s_comparator, "
            "s.threshold AS s_threshold, s.series_fingerprint AS s_series_fingerprint, "
            "s.gap_kinds AS s_gap_kinds "
            "FROM decisions d JOIN settlements s ON s.decision_id = d.decision_id "
            f"WHERE {' AND '.join(where)} "
        )
        order = "ORDER BY s.settlement_date DESC, d.created_at DESC, d.decision_id DESC LIMIT ?"
        with self._read() as con:
            same_rows = con.execute(
                sql + f"AND d.symbol = ? {order}", (*args, sym, n)
            ).fetchall()
            cross_rows = con.execute(
                sql + f"AND d.symbol <> ? {order}", (*args, sym, m)
            ).fetchall()
            same = [self._decision_item(con, r) for r in same_rows]
            cross = [self._decision_item(con, r) for r in cross_rows]
        return {
            "as_of": a,
            "symbol": sym,
            "n_same": n,
            "m_cross": m,
            "pack": pack_f,
            "same_symbol": same,
            "cross_symbol": cross,
            "counts": {"same_symbol": len(same), "cross_symbol": len(cross),
                       "total": len(same) + len(cross)},
        }

    def stats_by_pack(
        self,
        *,
        caller: str,
        as_of: str,
        packs: Optional[Sequence[str]] = None,
        group_by_skill: bool = False,
        group_by_holding: bool = False,
        holding_days: Optional[Sequence[int]] = None,
    ) -> dict:
        """按 pack 的结算统计：样本数 / 平均 alpha / 胜率 / 原始收益均值。

        - **只统计 `settled` 且结算日 ≤ `as_of`** 的记录；未结算的决策只贡献"组存在"。
        - 组集合 = 已注册 pack（decisions 表里出现过的）∪ 显式请求的 `packs`；
          **零样本的组显式返回 0 行**（`samples=0`，比值为 null），不省略——
          "这个 pack 还没结算"与"这个 pack 不存在"含义完全不同（design.md D7）。
        - `group_by_skill=True`：组细化为 (pack, skill)，skill 取自已落记录的 producer。
        - `group_by_holding=True`：再按持有期分档，档位取 `holding_days`
          （默认只有本库配置的持有期），故 3/5/10 日可并列比较。
        """
        a = check_iso_date(as_of, name="as_of")
        requested = None if packs is None else [
            self._require_text(p, name="packs[]") for p in packs
        ]
        hd_list: Optional[list[int]] = None
        if group_by_holding:
            hd_list = [check_holding_days(h) for h in (
                [self.holding_days] if holding_days is None else list(holding_days)
            )]

        with self._read() as con:
            keys = self._group_keys(con, requested=requested, group_by_skill=group_by_skill,
                                     caller=caller)
            rows = self._settled_rows(con, as_of=a, caller=caller)

        groups: list[dict] = []
        for pack_name, skill_name, kind in keys:
            base = {"pack": pack_name, "skill": skill_name, "record_kind": kind}
            if hd_list is None:
                groups.append(self._stats_row(base, rows, holding=None))
            else:
                for h in hd_list:
                    groups.append(self._stats_row(base, rows, holding=h))

        return {
            "as_of": a,
            "only_settled": True,
            # record_kind 恒在分组维度里：组合 alpha 与单票 alpha 混入同一个胜率，
            # 那个胜率就没有主语了（spec: 聚合不得混两类）。
            "group_by": (["pack", "skill"] if group_by_skill else ["pack"])
            + ["record_kind"]
            + (["holding_days"] if group_by_holding else []),
            "holding_days": hd_list,
            "registered_packs": sorted({k[0] for k in keys}),
            "rows": groups,
            "counts": {"rows": len(groups), "settled_rows_in_scope": len(rows)},
        }

    def list_pending(
        self,
        *,
        caller: str,
        pack: Optional[str] = None,
        record_kind: Optional[str] = None,
        as_of_from: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
        holding_days: Optional[int] = None,
        today: Optional[str] = None,
    ) -> dict:
        """列出**待结算**记录（分页 + 总数），供定时复盘使用。

        ## 为什么必须要这个入口

        `retrieve()` 只回**已结算且结算日 ≤ as_of** 的记录（点内纪律），所以它天然
        看不到待结算清单。此前做到期复盘只能靠"落账时自己记住 decision_id"——对定时
        任务等于没有。没有列举入口，复盘岗结构性做不了。

        ## 未到期 ≠ 不存在

        未到期的记录**照样在清单里**，带 `due` 与 `missing_trading_days` 标注。把它们
        隐去会让"这个账本没东西要结"与"有 12 条还没到期"变成同一个输出——而这两件事
        的处置完全不同（前者收工，后者等）。

        到期日按交易日推定：`due` = `as_of` + `holding_days` 个**自然日**的粗估，
        精确交易日以结算时传入序列的日期集合为准（账本不内置日历）；故这里给的是
        `due_estimate` 而不是承诺值。
        """
        lim = self._require_limit(limit, name="limit")
        off = self._require_limit(offset, name="offset")
        pk = self._require_text(pack, name="pack") if pack is not None else None
        kind = None
        if record_kind is not None:
            kind = record_kind.strip()
            if kind not in ("single", "portfolio"):
                raise LedgerError(
                    f"record_kind={record_kind!r} must be 'single' or 'portfolio'"
                )
        since = check_iso_date(as_of_from, name="as_of_from") if as_of_from else None
        hd = check_holding_days(self.holding_days if holding_days is None else holding_days)
        ref_day = check_iso_date(today, name="today") if today else None

        # status='pending' 天然排除 superseded（修订时旧版已置之）：待结算清单只有 tip。
        where = ["caller = ?", "status = 'pending'"]
        params: list[Any] = [caller]
        if pk is not None:
            where.append("pack = ?")
            params.append(pk)
        if kind is not None:
            where.append("record_kind = ?")
            params.append(kind)
        if since is not None:
            where.append("as_of >= ?")
            params.append(since)
        clause = " AND ".join(where)

        with self._read() as con:
            total = con.execute(
                f"SELECT COUNT(*) AS n FROM decisions WHERE {clause}", params
            ).fetchone()["n"]
            rows = con.execute(
                f"SELECT * FROM decisions WHERE {clause} "
                "ORDER BY as_of ASC, created_at ASC, decision_id ASC LIMIT ? OFFSET ?",
                [*params, lim, off],
            ).fetchall()

            items = []
            for row in rows:
                entry = self._decision_item(con, row)
                due = self._due_estimate(row["as_of"], hd)
                entry["due_estimate"] = due
                entry["holding_days"] = hd
                entry["matured"] = bool(ref_day and due and due <= ref_day)
                if ref_day and due and not entry["matured"]:
                    gap = (_date.fromisoformat(due) - _date.fromisoformat(ref_day)).days
                    entry["missing_trading_days_estimate"] = max(0, gap)
                else:
                    entry["missing_trading_days_estimate"] = 0
                items.append(entry)

        return {
            "caller": caller,
            "filters": {"pack": pk, "record_kind": kind, "as_of_from": since},
            "pagination": {"limit": lim, "offset": off, "total": int(total),
                           "returned": len(items)},
            "holding_days": hd,
            "today": ref_day,
            "items": items,
        }

    @staticmethod
    def _due_estimate(as_of: str, holding_days: int) -> str:
        """到期日的粗估（自然日）。精确值取决于调用方结算窗的交易日集合。"""
        return (_date.fromisoformat(as_of) + timedelta(days=holding_days)).isoformat()

    def record_risk_thresholds(
        self,
        *,
        caller: str,
        thresholds: Mapping[str, Any],
        reason: str,
        scope: str = "default",
        now: Optional[str] = None,
    ) -> dict:
        """追加一条阈值变更记录。返回本条 + 上一条（便于核对旧值）。

        阈值必须四项齐全才允许落账：只写一半的阈值表，读出来就是"不可用"，
        而那与"从没配过"在运维上是两件事。
        """
        from ..risk import THRESHOLD_KEYS

        missing = [k for k in THRESHOLD_KEYS if (thresholds or {}).get(k) is None]
        if missing:
            raise LedgerError(
                f"thresholds missing {missing}; a partial threshold set reads as "
                "unavailable, which is indistinguishable from never configured"
            )
        why = self._require_text(reason, name="reason")
        sc = self._require_text(scope, name="scope")
        stamp = now if now is not None else _utc_now()
        payload = _json_dumps({k: thresholds[k] for k in THRESHOLD_KEYS
                               if k in thresholds}
                              | {k: thresholds[k] for k in thresholds
                                 if k not in THRESHOLD_KEYS})

        with self._write_tx() as con:
            prev = con.execute(
                "SELECT * FROM risk_thresholds WHERE caller = ? AND scope = ? "
                "ORDER BY id DESC LIMIT 1", (caller, sc)
            ).fetchone()
            con.execute(
                "INSERT INTO risk_thresholds (caller, scope, thresholds, reason, recorded_at)"
                " VALUES (?, ?, ?, ?, ?)", (caller, sc, payload, why, stamp),
            )
            row = con.execute(
                "SELECT * FROM risk_thresholds WHERE caller = ? AND scope = ? "
                "ORDER BY id DESC LIMIT 1", (caller, sc)
            ).fetchone()
            return {
                "caller": caller,
                "scope": sc,
                "current": {"thresholds": _json_loads(row["thresholds"]),
                            "reason": row["reason"], "recorded_at": row["recorded_at"],
                            "id": int(row["id"])},
                "previous": (
                    None if prev is None else
                    {"thresholds": _json_loads(prev["thresholds"]),
                     "reason": prev["reason"], "recorded_at": prev["recorded_at"],
                     "id": int(prev["id"])}
                ),
                "counts": self._counts(con),
            }

    def latest_risk_thresholds(self, *, caller: str,
                               scope: str = "default") -> Optional[dict]:
        """当前生效阈值（最新一条）。没有记录时返回 None——**不返回空默认值**。"""
        sc = self._require_text(scope, name="scope")
        with self._read() as con:
            row = con.execute(
                "SELECT * FROM risk_thresholds WHERE caller = ? AND scope = ? "
                "ORDER BY id DESC LIMIT 1", (caller, sc)
            ).fetchone()
        if row is None:
            return None
        return {"thresholds": _json_loads(row["thresholds"]), "reason": row["reason"],
                "recorded_at": row["recorded_at"], "id": int(row["id"]), "scope": sc}

    def row_counts(self) -> dict:
        """行数快照——幂等断言"行数不变"时可核对的显式事实。"""
        with self._read() as con:
            return self._counts(con)

    # ── 内部：行读取 ──────────────────────────────────────────

    def _initial_row(self, con: sqlite3.Connection, *, caller: str, record_kind: str,
                     as_of: str, subject: str, symbol: Optional[str] = None,
                     portfolio_key: Optional[str] = None, pack: str, skill: str,
                     series_ref_json: Any = None,
                     ) -> Optional[sqlite3.Row]:
        """按幂等键取初始行。主体用 `subject` 统一寻址——单体走 symbol，组合走 portfolio_key。"""
        return con.execute(
            "SELECT * FROM decisions WHERE caller = ? AND record_kind = ? AND as_of = ? "
            "AND COALESCE(symbol, portfolio_key) = ? AND pack = ? AND skill = ? "
            "AND revises IS NULL",
            (caller, record_kind, as_of, subject, pack, skill),
        ).fetchone()

    def _tip_row(self, con: sqlite3.Connection, *, caller: str, record_kind: str,
                 as_of: str, subject: str, symbol: Optional[str] = None,
                 portfolio_key: Optional[str] = None, pack: str, skill: str,
                 series_ref_json: Any = None,
                 ) -> sqlite3.Row:
        row = con.execute(
            "SELECT * FROM decisions WHERE caller = ? AND record_kind = ? AND as_of = ? "
            "AND COALESCE(symbol, portfolio_key) = ? AND pack = ? AND skill = ? "
            "ORDER BY revision_seq DESC LIMIT 1",
            (caller, record_kind, as_of, subject, pack, skill),
        ).fetchone()
        if row is None:
            raise UnknownDecision(
                f"no decision with key (caller={caller}, record_kind={record_kind}, "
                f"as_of={as_of}, subject={subject}, pack={pack}, skill={skill}) in the ledger"
            )
        return row

    def _require_settle_tip(self, con: sqlite3.Connection, row: sqlite3.Row) -> None:
        """只有修订链 tip 可结算；旧版拒绝并点名 tip（不静默改指 tip）。"""
        tip = self._tip_row(
            con, caller=row["caller"], record_kind=row["record_kind"],
            as_of=row["as_of"], subject=row["symbol"] or row["portfolio_key"],
            symbol=row["symbol"], portfolio_key=row["portfolio_key"],
            pack=row["pack"], skill=row["skill"],
        )
        if row["status"] == STATUS_SUPERSEDED or tip["decision_id"] != row["decision_id"]:
            raise LedgerError(
                f"decision {row['decision_id']!r} 已被修订，只有修订链 tip 可结算；"
                f"请改用 tip {tip['decision_id']!r}"
            )

    def _settlement_row(self, con: sqlite3.Connection,
                        decision_id: str) -> Optional[sqlite3.Row]:
        return con.execute(
            "SELECT * FROM settlements WHERE decision_id = ?", (decision_id,)
        ).fetchone()

    def _counts(self, con: sqlite3.Connection) -> dict:
        decisions = con.execute("SELECT COUNT(*) AS n FROM decisions").fetchone()["n"]
        settlements = con.execute("SELECT COUNT(*) AS n FROM settlements").fetchone()["n"]
        pending = con.execute(
            "SELECT COUNT(*) AS n FROM decisions WHERE status = 'pending'"
        ).fetchone()["n"]
        settled = con.execute(
            "SELECT COUNT(*) AS n FROM decisions WHERE status = 'settled'"
        ).fetchone()["n"]
        return {"decisions": int(decisions), "settlements": int(settlements),
                "pending": int(pending), "settled": int(settled)}

    def _decision_item(self, con: sqlite3.Connection, row: Any) -> dict:
        """记录 → 返回项：decision 快照（payload / evidence / 修订指针）+ 结算结果。"""
        has_settlement = "s_settlement_date" in row.keys()
        if not has_settlement and row["status"] == "settled":
            srow = self._settlement_row(con, row["decision_id"])
            if srow is not None:
                row = _merge_settlement(row, srow)
                has_settlement = True
        settlement = None
        if has_settlement:
            settlement = {
                "settled_at": row["s_settled_at"],
                "settlement_date": row["s_settlement_date"],
                "rule_id": row["s_rule_id"],
                "verdict": row["s_verdict"],
                "entry_price": _clean_float_or_none(row["s_entry_price"], name="entry_price"),
                "exit_price": _clean_float_or_none(row["s_exit_price"], name="exit_price"),
                "raw_return": _clean_float_or_none(row["s_raw_return"], name="raw_return"),
                "benchmark_symbol": row["s_benchmark_symbol"],
                "benchmark_mapping": row["s_benchmark_mapping"],
                "benchmark_return": _clean_float_or_none(row["s_benchmark_return"],
                                                         name="benchmark_return"),
                "alpha": _clean_float_or_none(row["s_alpha"], name="alpha"),
                "holding_days": (int(row["s_holding_days"])
                                 if row["s_holding_days"] is not None else None),
                "metric_ref": row["s_metric_ref"],
                "observed_value": _clean_float_or_none(row["s_observed_value"],
                                                       name="observed_value"),
                "comparator": row["s_comparator"],
                "threshold": _clean_float_or_none(row["s_threshold"], name="threshold"),
                "series_fingerprint": row["s_series_fingerprint"],
                "reflection": row["s_reflection"],
                "gap_kinds": row["s_gap_kinds"],
            }
        return {
            "decision_id": row["decision_id"],
            "as_of": row["as_of"],
            # 主体按种类二选一：单体看 symbol，组合看 portfolio_key。复盘岗必须知道
            # 该用哪个结算入口，所以种类与主体都要出现在条目里。
            "record_kind": row["record_kind"],
            "subject": row["symbol"] if row["record_kind"] == "single" else row["portfolio_key"],
            "symbol": row["symbol"],
            "portfolio_key": row["portfolio_key"],
            "pack": row["pack"],
            "skill": row["skill"],
            "status": row["status"],
            "revises": row["revises"],
            "revision_seq": int(row["revision_seq"]),
            "created_at": row["created_at"],
            "payload": _json_loads(row["payload"]),
            "target_weights": _json_loads(row["target_weights"]),
            # 取价口径出处：结算与复盘要能回答"这条判定用的是哪批价格"。
            "series_ref": _json_loads(row["series_ref"]) if "series_ref" in row.keys() else None,
            "evidence": _json_loads(row["evidence"]),
            "settlement": settlement,
        }

    def _result(self, con: sqlite3.Connection, decision_id: str, *, created: bool,
                reason: str, revises_override: Optional[str] = None) -> dict:
        row = con.execute(
            "SELECT * FROM decisions WHERE decision_id = ?", (decision_id,)
        ).fetchone()
        if row is None:  # 理论不可达：刚插入或刚查到的行
            raise LedgerError(f"decision {decision_id!r} vanished while reading it back")
        return {
            "created": created,
            "reason": reason,
            "decision_id": decision_id,
            "as_of": row["as_of"],
            "symbol": row["symbol"],
            "pack": row["pack"],
            "skill": row["skill"],
            "status": row["status"],
            "revises": row["revises"] if revises_override is None else revises_override,
            "revision_seq": int(row["revision_seq"]),
            "created_at": row["created_at"],
            "counts": self._counts(con),
        }

    def _settlement_result(self, con: sqlite3.Connection, row: sqlite3.Row, *,
                           created: bool, reason: str, reflection_ignored: bool) -> dict:
        decision = con.execute(
            "SELECT as_of, symbol, pack, skill, status FROM decisions WHERE decision_id = ?",
            (row["decision_id"],),
        ).fetchone()
        return {
            "created": created,
            "reason": reason,
            "decision_id": row["decision_id"],
            "decision_as_of": decision["as_of"],
            "symbol": decision["symbol"],
            "pack": decision["pack"],
            "skill": decision["skill"],
            "status": decision["status"],
            "settled_at": row["settled_at"],
            "settlement_date": row["settlement_date"],
            "entry_price": _clean_float_or_none(row["entry_price"], name="entry_price"),
            "exit_price": _clean_float_or_none(row["exit_price"], name="exit_price"),
            "raw_return": _clean_float_or_none(row["raw_return"], name="raw_return"),
            "benchmark_symbol": row["benchmark_symbol"],
            "benchmark_mapping": row["benchmark_mapping"],
            "benchmark_entry_price": _clean_float_or_none(row["benchmark_entry_price"],
                                                  name="benchmark_entry_price"),
            "benchmark_exit_price": _clean_float_or_none(row["benchmark_exit_price"],
                                                 name="benchmark_exit_price"),
            "benchmark_return": _clean_float_or_none(row["benchmark_return"], name="benchmark_return"),
            "rule_id": row["rule_id"],
            "verdict": row["verdict"],
            "alpha": _clean_float_or_none(row["alpha"], name="alpha"),
            "holding_days": int(row["holding_days"]) if row["holding_days"] is not None else None,
            "metric_ref": row["metric_ref"],
            "observed_value": _clean_float_or_none(row["observed_value"],
                                                  name="observed_value"),
            "comparator": row["comparator"],
            "threshold": _clean_float_or_none(row["threshold"], name="threshold"),
            "series_fingerprint": row["series_fingerprint"],
            "reflection": row["reflection"],
            "gap_kinds": row["gap_kinds"],
            "reflection_ignored": bool(reflection_ignored),
            "counts": self._counts(con),
        }

    # ── 内部：聚合 ────────────────────────────────────────────

    def _group_keys(self, con: sqlite3.Connection, *, requested: Optional[list[str]],
                    group_by_skill: bool,
                    caller: str) -> list[tuple[str, Optional[str], str]]:
        """组集合 = 已注册（decisions 表里出现过的）∪ 显式请求。

        显式请求一个**从未落过记录**的 pack 时给一行 (pack, None) 且样本数 0——这正是
        spec "空组明确返回零"的场景。skill 分组下 skill 只能来自已落记录（账本不臆造
        skill 名）；未注册 pack 以 skill=None 出现。
        """
        if group_by_skill:
            rows = con.execute(
                "SELECT DISTINCT pack, skill, record_kind FROM decisions WHERE caller = ? "
                "ORDER BY pack, skill, record_kind",
                (caller,),
            ).fetchall()
            keys = [(r["pack"], r["skill"], r["record_kind"]) for r in rows]
        else:
            rows = con.execute(
                "SELECT DISTINCT pack, record_kind FROM decisions WHERE caller = ? "
                "ORDER BY pack, record_kind",
                (caller,),
            ).fetchall()
            keys = [(r["pack"], None, r["record_kind"]) for r in rows]
        if requested:
            # 显式请求但从未落过记录的 pack：按两种记录种类各补一行零样本，
            # 而不是只补一行——"这个 pack 的组合记录还没样本"与"这个 pack 不存在"
            # 是两件事，合并成一行会把前者抹掉。
            known = {(k[0], k[2]) for k in keys}
            # 只对本调用者的账本里**实际出现过**的记录种类补零：纯单体账本的输出
            # 因此与引入 record_kind 之前逐行相同（不为一个从未有组合记录的账本
            # 凭空造出一行组合零样本）。账本为空时退回 'single'。
            observed = sorted({k[2] for k in keys}) or ["single"]
            for p in requested:
                for kind in observed:
                    if (p, kind) not in known:
                        keys.append((p, None, kind))
        seen: set[tuple[str, Optional[str], str]] = set()
        out: list[tuple[str, Optional[str], str]] = []
        for k in keys:
            if k not in seen:
                seen.add(k)
                out.append(k)
        return sorted(out, key=lambda k: (k[0], k[1] or "", k[2]))

    def _settled_rows(self, con: sqlite3.Connection, *, as_of: str,
                      caller: str) -> list[dict]:
        """统计口径内的全部已结算行（结算日 ≤ as_of）。

        **刻意不在 SQL 层按 `packs` 过滤**：`packs` 参数决定的是"要出现哪些组"，
        不是"丢掉了别的组的样本"——若在这里过滤，显式请求 `pack A` 会让已注册的
        pack B 显示 samples=0（把"没查"伪装成"没样本"）。组过滤在 `_stats_row` 里做。
        """
        # 两类结算各在自己的表里，**按决策的 record_kind 选表**：无条件 UNION ALL
        # 会让同一 decision 在遗留双行时被计两次（samples / mean_alpha 双计）。
        # rule_id / verdict 必须一起取出来：阈值口径的结算**没有 alpha**，把它和
        # 价格口径混在同一个胜率里，那个胜率就没有主语了。portfolio_settlements 是
        # 独立的表且恒为价格口径，故补常量 'alpha_vs_benchmark'（它没有 verdict 概念）。
        rows = con.execute(
            "SELECT d.pack, d.skill, d.record_kind, s.holding_days, s.raw_return, s.alpha, "
            "s.rule_id AS rule_id, s.verdict AS verdict, s.gap_kinds AS gap_kinds, "
            "d.symbol AS symbol, d.as_of AS as_of, d.payload AS payload, d.thesis AS thesis "
            "FROM decisions d JOIN settlements s ON s.decision_id = d.decision_id "
            "WHERE d.status = 'settled' AND s.settlement_date <= ? AND d.caller = ? "
            "AND d.record_kind = 'single' "
            "AND NOT EXISTS (SELECT 1 FROM decisions r WHERE r.revises = d.decision_id) "
            "UNION ALL "
            "SELECT d.pack, d.skill, d.record_kind, p.holding_days, p.raw_return, p.alpha, "
            "'alpha_vs_benchmark' AS rule_id, NULL AS verdict, NULL AS gap_kinds, "
            "d.symbol AS symbol, d.as_of AS as_of, NULL AS payload, d.thesis AS thesis "
            "FROM decisions d JOIN portfolio_settlements p ON p.decision_id = d.decision_id "
            "WHERE d.status = 'settled' AND p.settlement_date <= ? AND d.caller = ? "
            "AND d.record_kind = 'portfolio' "
            "AND NOT EXISTS (SELECT 1 FROM decisions r WHERE r.revises = d.decision_id)",
            (as_of, caller, as_of, caller),
        ).fetchall()
        return [
            {
                "pack": r["pack"],
                "skill": r["skill"],
                "record_kind": r["record_kind"],
                # 阈值口径的结算没有持有期概念（它的窗口是观察窗，不是持有期）。
                "holding_days": (int(r["holding_days"])
                                 if r["holding_days"] is not None else None),
                "raw_return": _clean_float_or_none(r["raw_return"], name="raw_return"),
                "alpha": _clean_float_or_none(r["alpha"], name="alpha"),
                "rule_id": r["rule_id"],
                "verdict": r["verdict"],
                "gap_kinds": r["gap_kinds"],
                # 方向感知与独立注去重所需：标的(as_of)用于组内去重/样本分布，
                # side 从决策 payload 取（组合记录无 payload → None，不判方向）。
                "symbol": r["symbol"],
                "as_of": r["as_of"],
                "side": (_json_loads(r["payload"]) or {}).get("side")
                        if isinstance((_json_loads(r["payload"]) or {}), dict) else None,
                "thesis": r["thesis"],
            }
            for r in rows
        ]

    @staticmethod
    def _gap_breakdown(rows: list[dict]) -> dict:
        """按缺口归类计数：回答"结不出来的那些，缺的是哪一路"。

        `insufficient_data` 只说明"没定论"，没说明"该去补什么"。三路缺口的处置
        完全不同（补基准序列 / 推价格水位 / 补指标观测），混成一个数就没法行动。
        只在真的出现过该缺口时出现在结果里——不预先铺三个 0，那会让"没缺"和"缺过"
        在结果里同形。
        """
        out: dict[str, int] = {}
        for r in rows:
            raw = r.get("gap_kinds") or ""
            for kind in (k.strip() for k in raw.split(",")):
                if kind:
                    out[kind] = out.get(kind, 0) + 1
        return out

    @staticmethod
    def _direction_bets(rows: list[dict]) -> list[dict]:
        """独立单元：仅取有方向结论(verdict∈{hit,miss})的行，聚成独立注。

        **论点优先、标的兜底**：某行 thesis 非空 → 同 `(pack, side, thesis, as_of, holding_days)`
        的多行算 **1 个论点注**（成员 verdict 多数票，平票记 miss）；thesis 为空 → 退回
        `(归一symbol, as_of, pack, side)` 逐标的去重。返回每条独立单元一个含 `verdict`
        与 `thesis` 的 dict，供命中率统计直接计数。
        """
        order: list[tuple] = []
        groups: dict[tuple, list[str]] = {}
        thesis_of: dict[tuple, Optional[str]] = {}

        def _lower(v) -> str:
            return v.lower() if isinstance(v, str) else ""

        for r in rows:
            v = r.get("verdict")
            if v not in ("hit", "miss"):
                continue
            thesis = r.get("thesis").strip() if isinstance(r.get("thesis"), str) else ""
            if thesis:
                # 一个 thesis = 一注：跨标的、跨日期都算同一主张（不按窗口再切），
                # 否则"每日重申同一判断"又被拆成多注，回到行数虚增。
                key = ("T", r.get("pack"), _lower(r.get("side")), thesis)
                thesis_of[key] = thesis
            else:
                key = ("S", _normalize_symbol(r.get("symbol")), r.get("as_of"),
                       r.get("pack"), _lower(r.get("side")))
                thesis_of[key] = None
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(v)

        units: list[dict] = []
        for key in order:
            vs = groups[key]
            hits = sum(1 for x in vs if x == "hit")
            misses = sum(1 for x in vs if x == "miss")
            # 论点多数票；平票保守记 miss（不因分歧记赢）。
            verdict = "hit" if hits > misses else "miss"
            units.append({"verdict": verdict, "thesis": thesis_of[key],
                          "disagree": hits > 0 and misses > 0})
        return units

    @staticmethod
    def _rule_breakdown(rows: list[dict]) -> dict:
        """按结算口径分开计数：两种口径的问法不同，不能合成一个数。

        价格口径回答"跑赢基准多少"；阈值口径回答"指标有没有达到阈值"。后者的
        `insufficient_data` **既不是命中也不是未命中**，必须单列——把它算进 miss
        就等于把"不知道"记成"判断错了"。
        """
        out: dict[str, dict] = {}
        for rule in sorted({r.get("rule_id") or "alpha_vs_benchmark" for r in rows}):
            sel = [r for r in rows if (r.get("rule_id") or "alpha_vs_benchmark") == rule]
            if rule == "metric_threshold":
                verdicts = [r.get("verdict") for r in sel]
                hits = sum(1 for v in verdicts if v == "hit")
                misses = sum(1 for v in verdicts if v == "miss")
                insufficient = sum(1 for v in verdicts if v == "insufficient_data")
                decided = hits + misses
                out[rule] = {
                    "samples": len(sel),
                    "hits": hits,
                    "misses": misses,
                    "insufficient_data": insufficient,
                    # 命中率的分母是"有结论的那些"，不含 insufficient_data。
                    "hit_rate": (hits / decided) if decided else None,
                }
            else:
                alphas = [r["alpha"] for r in sel if r["alpha"] is not None]
                # 命中按方向感知 verdict + 独立注去重（不再用 alpha>0 的比例）。
                bets = LedgerStore._direction_bets(sel)
                hits = sum(1 for r in bets if r["verdict"] == "hit")
                out[rule] = {
                    "samples": len(sel),
                    "alpha_samples": len(alphas),
                    "independent_bets": len(bets),
                    "wins": hits,
                    "mean_alpha": _mean(alphas) if alphas else None,
                    "hit_rate": (hits / len(bets)) if bets else None,
                    # 兼容旧键：win_rate 与 hit_rate 同为方向命中率（语义已变更，BREAKING）。
                    "win_rate": (hits / len(bets)) if bets else None,
                }
        return out

    @staticmethod
    def _stats_row(base: dict, rows: list[dict], *, holding: Optional[int]) -> dict:
        sel = [
            r for r in rows
            if r["pack"] == base["pack"]
            and r["record_kind"] == base["record_kind"]
            and (base["skill"] is None or r["skill"] == base["skill"])
            and (holding is None or r["holding_days"] == holding)
        ]
        out = dict(base)
        if holding is not None:
            out["holding_days"] = holding
        out["samples"] = len(sel)
        if not sel:
            # 空组：显式 0 + null 比值（"没有样本"既不是"不存在"，也不是"胜率 0"）
            out.update({"wins": 0, "alpha_samples": 0, "independent_bets": 0,
                        "independent_theses": 0,
                        "mean_alpha": None, "win_rate": None, "hit_rate": None,
                        "symbols": [], "window": None, "mean_raw_return": None,
                        "by_rule": {}, "gaps": {}})
            return out

        # 只有 alpha 口径的行才能进"胜率 / 平均 alpha"。阈值口径的结算没有 alpha，
        # 把它的 NULL 当成 0 参与均值，等于把"另一种问法"记成"跑输基准"——胜率会被
        # 系统性拉低，而且再也无法从输出里看出是哪种口径造成的。
        alpha_rows = [r for r in sel if r["alpha"] is not None]
        alphas = [r["alpha"] for r in alpha_rows]
        raws = [r["raw_return"] for r in alpha_rows]
        # 命中按方向感知 verdict + 论点优先/标的兜底去重；并列给出样本口径，莫只报百分比。
        bets = LedgerStore._direction_bets(alpha_rows)
        hits = sum(1 for r in bets if r["verdict"] == "hit")
        hit_rate = (hits / len(bets)) if bets else None
        independent_theses = sum(1 for u in bets if u.get("thesis"))
        disagreements = sum(1 for u in bets if u.get("disagree"))
        symbols = sorted({_normalize_symbol(r["symbol"]) for r in sel if r.get("symbol")})
        asofs = [r["as_of"] for r in sel if r.get("as_of")]
        out.update({
            "wins": hits,
            "alpha_samples": len(alpha_rows),
            "independent_bets": len(bets),
            # 独立论点数：同一句判断打在多标的上只算 1（thesis 非空的独立单元数）。
            "independent_theses": independent_theses,
            # 论点内部 verdict 分歧的组数（留痕，不静默）。
            "thesis_disagreements": disagreements,
            "hit_rate": hit_rate,
            # win_rate 语义变更（BREAKING）：现为「方向命中率（论点/独立注）」。
            "win_rate": hit_rate,
            # 样本口径：独立注数/论点数 + 标的分布 + 结算窗口，与百分比并列给出。
            "symbols": symbols,
            "window": ({"start": min(asofs), "end": max(asofs)} if asofs else None),
            "mean_alpha": _mean(alphas) if alphas else None,
            "mean_raw_return": _mean(raws) if raws else None,
            "by_rule": LedgerStore._rule_breakdown(sel),
            "gaps": LedgerStore._gap_breakdown(sel),
        })
        return out

    # ── 内部：入参校验 ────────────────────────────────────────

    @staticmethod
    def _require_text(value: Any, *, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise LedgerError(f"{name} must be a non-empty string, got {value!r}")
        return value.strip()

    @staticmethod
    def _require_limit(value: Any, *, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise LedgerError(f"{name} must be a non-negative integer, got {value!r}")
        return int(value)

    @staticmethod
    def _check_payload(payload: Any, *, as_of: str, symbol: str, pack: str,
                       skill: str, record_kind: str = "single") -> dict:
        """`payload` 必须是合法契约实例，且与记录键逐项一致（不一致即拒绝并点名两边）。

        `record_kind='single'` → `Rating`（键维度 `as_of` / `subject`）；
        `record_kind='portfolio'` → `PortfolioIntent`（无 `subject` 字段，键维度只有 `as_of`）。
        两类都要 `producer.pack/skill` 与记录键一致——产出方可追溯是两类记录的共同要求。
        """
        if hasattr(payload, "to_dict"):
            payload = payload.to_dict()
        # v2 决策（有 subject_kind）走 Decision 校验；其余仍按 Rating/PortfolioIntent。
        # 判据用字段存在性而不是 schema_version：v2 要求的正是"主体种类 + 动作"这一对，
        # 缺了它就不是 v2，哪怕版本号写着 2。
        if isinstance(payload, dict) and "subject_kind" in payload:
            kind = "decision"
        else:
            kind = "portfolio_intent" if record_kind == "portfolio" else "rating"
        result = validate(payload, kind=kind)
        if not result["valid"]:
            first = result["errors"][0]
            raise ContractError(first["path"], first["reason"])
        id_fields = (("as_of", as_of),) if record_kind == "portfolio" else (
            ("as_of", as_of), ("subject", symbol)
        )
        # v2 的 subject 同样必须等于记录键里的主体，否则"记录说的是门店 A、payload 说的是
        # 门店 B"这种错配会静默通过，日后按 subject 聚合时才发现对不上。
        for field, given in id_fields:
            if payload[field] != given:
                raise ContractError(
                    field,
                    f"payload.{field}={payload[field]!r} disagrees with the ledger's "
                    f"{field}={given!r}; a record's key dimensions must equal the contract "
                    f"instance's own values (refused, not silently resolved)",
                )
        producer = payload["producer"]
        for field, given in (("pack", pack), ("skill", skill)):
            if producer[field] != given:
                raise ContractError(
                    f"producer.{field}",
                    f"payload.producer.{field}={producer[field]!r} disagrees with the "
                    f"ledger's {field}={given!r}",
                )
        return payload

    @staticmethod
    def _check_series_ref(series_ref: Any) -> Optional[str]:
        """校验并序列化取价路径的 `PriceSeriesRef`（可选）。

        为什么在账本里校验而不是信调用方：口径是**账本的记录维度**，一旦落进库就要能被
        结算时比对。不合法就当场拒绝，不留一个"看起来有 ref 其实缺字段"的行。
        """
        if series_ref is None:
            return None
        from ..contracts.models import check_price_series_ref

        payload = series_ref.to_dict() if hasattr(series_ref, "to_dict") else series_ref
        errs = check_price_series_ref(payload)
        if errs:
            raise ContractError(errs[0]["path"], errs[0]["reason"])
        return _json_dumps(payload)

    @staticmethod
    def _assert_caliber(row: Any, series_ref: Any) -> dict:
        """比对落账 ref 与结算 ref；按 `PRICE_CALIBER_ENFORCEMENT` 决定 warn 还是 refuse。

        三态结论（这是本方法的全部意义）：
          - `comparable: true`  → 两侧同源同口径，数字可直接比
          - `comparable: false` → 两侧不同源/不同口径，或仅一侧有 ref → **不可比**，
            `warn` 下产出告警、`refuse` 下抛错
          - `checked: false`    → 两侧都没有 ref（历史记录），既不告警也不判定为可比

        **为什么"仅一侧有 ref"也算不可比**：只有一侧能说出自己的源与锚点，就没有办法
        断言两边是同一批数据；把它当"可比"等于默认缺失的那侧与另一侧同源——那是本仓
        最忌讳的那类推断（读不到当成不存在）。

        **为什么不把 `warn` 当成足够**：设计里 `warn` 只是迁移期的观察窗；收敛完成后必须
        切 `refuse`，否则开关会变成永久的静默降级口。探针（task 6.3）会断言该值。
        """
        import os

        mode = (os.environ.get("PRICE_CALIBER_ENFORCEMENT") or "warn").strip().lower()
        if mode not in ("warn", "refuse"):
            raise LedgerError(
                f"PRICE_CALIBER_ENFORCEMENT={mode!r} must be 'warn' or 'refuse'"
            )

        recorded = _json_loads(row["series_ref"]) if "series_ref" in row.keys() else None
        incoming = (series_ref.to_dict() if hasattr(series_ref, "to_dict") else series_ref)

        if recorded is None and incoming is None:
            return {"checked": False, "comparable": None, "mode": mode,
                    "reason": "neither side carries a series_ref (legacy record)"}

        if recorded is None or incoming is None:
            missing = "record" if recorded is None else "settlement"
            msg = (f"series_ref present only on the {('settlement' if missing == 'record' else 'record')} "
                   f"side; cannot assert the two price series share one caliber")
            if mode == "refuse":
                raise SettlementRefused(msg)
            return {"checked": True, "comparable": False, "mode": mode,
                    "reason": msg, "warning": True}

        diffs = [k for k in ("source_id", "adjustment", "adjustment_anchor", "as_of_max")
                 if (recorded or {}).get(k) != (incoming or {}).get(k)]
        if not diffs:
            return {"checked": True, "comparable": True, "mode": mode,
                    "source_id": (recorded or {}).get("source_id")}

        detail = {k: {"recorded": (recorded or {}).get(k), "settlement": (incoming or {}).get(k)}
                  for k in diffs}
        msg = f"caliber mismatch on {', '.join(diffs)}; results are not comparable"
        if mode == "refuse":
            raise SettlementRefused(msg + f" ({detail})")
        return {"checked": True, "comparable": False, "mode": mode, "reason": msg,
                "difference": detail, "warning": True}

    @staticmethod
    def _check_target_weights(target_weights: Any) -> Optional[str]:
        if target_weights is None:
            return None
        if hasattr(target_weights, "to_dict"):
            target_weights = target_weights.to_dict()
        result = validate(target_weights, kind="target_weights")
        if not result["valid"]:
            first = result["errors"][0]
            raise ContractError(first["path"], first["reason"])
        return _json_dumps(target_weights)

    @staticmethod
    def _check_evidence(evidence: Optional[Sequence[str]], *, payload: Any) -> list[str]:
        """引用数组：缺省取 `payload.target_evidence_ids`（判定自带的引用来源）。"""
        if evidence is None:
            refs = payload.get("target_evidence_ids") if isinstance(payload, Mapping) else []
            return [str(r) for r in (refs or [])]
        if isinstance(evidence, (str, bytes)) or not isinstance(evidence, Sequence):
            raise LedgerError(
                f"evidence must be an array of reference strings, got {evidence!r}"
            )
        out: list[str] = []
        for i, r in enumerate(evidence):
            if not isinstance(r, str) or not r.strip():
                raise LedgerError(f"evidence[{i}] must be a non-empty string, got {r!r}")
            out.append(r.strip())
        return out
