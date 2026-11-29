"""fd-quant MCP 服务入口：**计算面七族 + 决策账本族**（stdio + HTTP 双传输）。

启动：
    python -m fd_quant.server                # stdio（MCP 默认）
    python -m fd_quant.server --http 8080    # HTTP（streamable-http）

与 `fd_quant.compute.server` 的分工（两个入口都保留，各有正当用途）：

- `fd_quant.server`（本文件）：**服务上牌的那个面**。工具集取
  `fd_quant.surface.all_surface_tools()` = 计算面七族 + 账本四工具，与
  `tool-surface.json` 是同一份清单（`scripts/gen_surface.py` 与
  `scripts/selfcheck_surface.py` 也读同一个汇总点）。
- `fd_quant.compute.server`：**纯计算面入口**，工具集只有 `fd_quant.compute.all_tools()`。
  它不含账本，故可跑在读不到本地盘的沙箱里；账本要持有本地 SQLite，本模块只把
  `fd_quant.ledger` 拉进来，`fd_quant/compute/` 内不出现任何账本或 sqlite 依赖
  （计算层的封闭性由 `tests/test_offline_boundary.py` 断言，未被本改动打破）。

两类工具的纪律不同，`instructions` 里显式分开写，免得调用方把账本也当成纯计算：
计算工具只对传入序列作答；账本工具把记录落到本地库（**每个调用者一个库文件**，
位置由服务端按调用者派生——不接受入参指定，调用方改不动落点），但同样**不取数、
不联网**——价格与基准序列一律由调用方传入。
"""
from __future__ import annotations

import argparse
import functools
import sys

from fastmcp import FastMCP

from .error_mapping import map_errors
from .output_schemas import output_schema_for
from .tool_face import StripExtraArgs, hide_params
from . import workflows
from .surface import all_surface_tools, missing_families

SERVER_NAME = "fd-quant"

#: 仅进程内可用的工具参数：不出现在 MCP 参数面，客户端传了也会被丢弃。
#: 加进来之前先问一句：这个参数能不能改变「数据落到哪 / 谁能看到」？
#: 能，就不该由调用方给。
PROCESS_ONLY_PARAMS = ("db_path",)

INSTRUCTIONS = (
    "fd-quant 量化能力面，两组工具：\n"
    "① 确定性计算面（技术指标 / 组合统计 / 基本面比率 / 估值算子 / regime 检测 / "
    "因子统计 / 口径校验）：只对传入的序列与参数作答——不取数、不读库、不联网、不调 LLM。"
    "每个工具要求 as_of（ISO 日期）并在输入序列上执行：含 as_of 之后的数据点会被拒绝并"
    "点名该日期。返回统一带 evidence 六字段与输入的起止日期。\n"
    "② 决策账本（record_decision / settle_decision / retrieve_decisions / "
    "summarize_pack_performance）：把决策追加式落到本地 SQLite（幂等键 "
    "caller + as_of + symbol + pack + skill，重复提交被拒并返回既有 decision_id）。"
    "caller 由调用上下文解析、不接受入参声明，记录按调用者隔离——一个调用者只看到"
    "自己的判定与聚合（隔离在存储层：每个调用者一个独立库文件，落点由服务端派生，"
    "不接受入参指定）。到期按传入的价格"
    "序列结算原始收益与相对基准 alpha（基准按市场后缀映射，可显式覆盖），按 pack 聚合口径"
    "统计。账本同样不取数、不联网——价格与基准序列由调用方传入；持有期按交易日计，交易日历"
    "来自传入序列的日期集合。账本无任何推送/广播接口：反思只存、只随检索带出。"
)


def build_server() -> FastMCP:
    app = FastMCP(name=SERVER_NAME, instructions=INSTRUCTIONS)

    from . import wellknown

    wellknown.register(app)  # /.well-known/line-manifest.json（公开、免鉴权、零网络）

    missing = missing_families()
    if missing:
        # 不静默：缺族时在 stderr 留痕，免得"工具面少了一族"被当成正常。
        print(
            f"[{SERVER_NAME}] WARNING: compute families not yet present: {', '.join(missing)}",
            file=sys.stderr,
        )

    for spec in all_surface_tools():
        # 包一层错误映射（mcp-error-semantics）：领域异常 → 结构化错误码。
        # 不包的话 fastmcp 会把异常包成一段文本、structuredContent 为空，
        # 调用方只能靠解析中文决定要不要重试。
        #
        # 再摘掉进程内专用参数（seal-ledger-path-and-caller-isolation 2.1）：
        # `db_path` 只服务仓内测试与嵌入式调用，不该出现在 MCP 参数面——
        # 它一旦可被调用方指定，「按 caller 隔离」就退化成"请自觉遵守"。
        # 输出结构仍以 `schemas/outputs.json` 作为文档真源，但**广告一个宽松壳**，
        # 不广告逐键 schema。2026-11-30 实测：生成器按运行时样本取类型并集，对
        # "所有样本里都是 null"的可选键只写出 `{"type":"null"}`（如
        # summarize_information_ratio.information_ratio、document_regime_defaults.input_start），
        # 平台客户端据此校验 structuredContent，合法返回被判 schema mismatch、工具整只不可用。
        # 宽松壳保留"有声明"这一契约事实（selfcheck 要求 declare 数与工具数一致），
        # 又不会把"样本没见过"误当成"不允许"。
        app.tool(hide_params(map_errors(spec.fn), PROCESS_ONLY_PARAMS), name=spec.name,
                 description=spec.doc, annotations=spec.tool_annotations,
                 output_schema={"type": "object", "additionalProperties": True})
    # 兜底：schema 里没有不等于传了没用（实测 fastmcp 仍会透传），
    # 所以进工具前把客户端硬塞的同名参数丢掉。
    app.add_middleware(StripExtraArgs(PROCESS_ONLY_PARAMS))

    for uri, (title, text) in workflows.RESOURCES.items():
        # 每个 URI 一个闭包：直接捕获 text 会在循环结束后全部指向最后一份。
        app.resource(uri, name=title, mime_type="text/markdown")(
            functools.partial(lambda _t: _t, text))

    @app.custom_route("/health", methods=["GET"])
    async def health(_request):  # noqa: ANN001 — FastMCP 传 Request，此处不用
        """探针端点：只回答"进程活着且工具面已装配"。

        **为什么不拿 `/mcp` 当探针**：它只接 POST，GET 应答 400/405 是协议正常
        形态。拿它当探针会把"服务健康"读成"服务挂了"——本仓在网关侧踩过同类
        判读错误（裸 405 曾被误当故障信号）。
        """
        from starlette.responses import JSONResponse

        from .surface import missing_families, tools_by_group

        groups = {g: len(ts) for g, ts in tools_by_group().items()}
        payload = {
            "status": "ok",
            "server": SERVER_NAME,
            "tools": sum(groups.values()),
            "groups": groups,
        }
        # 缺族不是致命（开发期），但必须在探针里可见——否则"少了一族"会被当成健康。
        missing = missing_families()
        if missing:
            payload["missing_families"] = missing
            payload["status"] = "degraded"
        return JSONResponse(payload, status_code=200 if not missing else 503)

    return app


app = build_server()


def announce_ledger_migration(stream=None) -> "str | None":
    """把「根目录有孤立旧库」的迁移提示打到 **stderr**，返回提示文本（没有则 None）。

    **刻意不打 stdout**：stdio 传输下 stdout 就是 MCP 报文通道，往上写一个字都会
    破坏协议流（客户端表现为「连上了但没有工具」）。任务 1.3 的判据原文写的是
    「捕获 stdout」，这里按传输语义改成 stderr 并在此说明——判据要看的是「启动时
    有人看得见这条提示」，不是「它恰好在 fd 1 上」。
    """
    from .ledger.store import migration_hint

    hint = migration_hint()
    if hint:
        print(hint, file=stream if stream is not None else sys.stderr)
    return hint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=SERVER_NAME)
    parser.add_argument("--http", type=int, default=None, metavar="PORT",
                        help="serve streamable-http on PORT instead of stdio")
    parser.add_argument("--host", default="127.0.0.1",
                        help="HTTP bind host (default 127.0.0.1)")
    parser.add_argument("--list-tools", action="store_true",
                        help="print the tool inventory and exit")
    args = parser.parse_args(argv)

    if args.list_tools:
        for spec in all_surface_tools():
            print(f"{spec.group:22s} {spec.name}")
        return 0

    # 迁移提示放在两种传输之前：迁移是部署期的事，与本次怎么 serve 无关。
    announce_ledger_migration()

    if args.http:
        serve_http(args.host, args.http)
        return 0

    app.run()  # stdio
    return 0


def serve_http(host: str, port: int) -> None:  # pragma: no cover - 传输层
    """HTTP 面：配了 ``MCP_BEARER_TOKEN`` 才套共享 bearer 门，否则原样跑。

    未配置分支保持 ``app.run(transport="http")``——与接入前逐字节一致。这是
    「开关关闭时行为不变」唯一可靠的实现方式：不是挂一个内部空转的中间件。
    """
    from .auth import BearerAuthMiddleware, configured_token

    if not configured_token():
        app.run(transport="http", host=host, port=port)
        return

    import uvicorn
    from starlette.middleware import Middleware

    uvicorn.run(
        app.http_app(middleware=[Middleware(BearerAuthMiddleware)]),
        host=host,
        port=port,
    )


if __name__ == "__main__":
    raise SystemExit(main())
