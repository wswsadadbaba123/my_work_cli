"""CLI entry point for xb-CLI.

Corresponds to TS: main.tsx + entrypoints/cli.tsx.

All modules are wired into the runtime here — no dead code.

=== 整体架构角色 ===

main.py 是整个系统的「控制面」——它不执行对话逻辑，
而是负责把所有运行时依赖装配好，然后交给内核（query_loop 状态机）去运转。

核心职责：
  1. 装配（Wiring）: 工具注册、prompt 构建、权限/hooks/MCP/team 连接
  2. 封装（Packaging）: 把装配结果打包成 QueryEngine 实例
  3. 驱动（Driving）: 用 engine.submit()（一次性）或 engine.run_turn()（REPL 循环）驱动内核
  4. 后处理: 每轮结束后做 session 持久化 + 后台 memory extraction

调用链:
  main() → _run_print_mode() 或 _run_repl()
    → _build_engine() [装配所有依赖]
      → _build_registry() [注册所有工具]
      → _build_system()  [构建 system prompt]
    → engine.submit() 或 engine.run_turn()
      → 内核 query_loop() [状态机运转]

关键设计决策:
  - 所有工具在 _build_registry() 中一次性注册，但部分工具需要在
    _build_engine() 中做「二次布线」（注入运行时依赖如 task_registry、team_context）
  - call_model_factory 通过闭包 + engine_ref 实现延迟绑定，
    使子 agent 能复用父 agent 的 QueryEngine.make_call_model()
  - REPL 主循环是一个 while True 事件循环，每轮结束做 save + extract
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections.abc import AsyncIterator  # noqa: TC003
from pathlib import Path

import click

# --- 内核层 ---
from xb.api.xbcli import stream_response          # provider adapter: 把 Anthropic SDK 的流式事件转为内部 QueryEvent
from xb.api.provider import get_provider_for_model             # Anthropic SDK 客户端工厂
from xb.core.events import QueryEvent, TurnComplete # 内核事件类型（query_loop 的产出物）
from xb.core.query_engine import QueryEngine        # 运行时依赖容器，封装 main → query_loop 的中间层

# --- 装配层 ---
from xb.hooks.hook_runner import load_hooks         # 从 settings.json 加载 hook 配置
from xb.models.messages import AssistantMessage, Message, UserMessage  # transcript 的基本元素
from xb.prompts.builder import build_system_prompt   # system prompt 拼装器（多段合并）
from xb.prompts.xbclimd import load_xbcli_md       # 从 cwd 向上搜索 CLAUDE.md 文件
from xb.session.history import HistoryEntry, add_to_history  # 用户输入历史（~/.claude/history.jsonl）
from xb.session.storage import save_session          # transcript 持久化到 ~/.claude/sessions/
from xb.skills.loader import load_skills             # 从 ~/.claude/skills/ 加载 skill markdown

# --- 工具层（顶层直接 import 的是 6 个核心文件操作工具）---
from xb.tools.base import ToolRegistry               # 工具注册表：name → Tool 实例的映射 + schema 生成
from xb.tools.bash.bash_tool import BashTool
from xb.tools.file_edit.file_edit_tool import FileEditTool
from xb.tools.file_read.file_read_tool import FileReadTool
from xb.tools.file_write.file_write_tool import FileWriteTool
from xb.tools.glob_tool.glob_tool import GlobTool
from xb.tools.grep_tool.grep_tool import GrepTool

# --- 配置层 ---
from xb.utils.config_loader import config            # 超参数配置加载器

# --- UI 层（与内核解耦，只消费事件流）---
from xb.ui.renderer import console, render_event

logger = logging.getLogger(__name__)


def _build_registry(
    cwd: str,
    call_model_factory: object | None = None,
    model: str = "",
    mcp_manager: Any | None = None,
) -> ToolRegistry:
    """Build the default tool registry with all tools.

    === 工具注册策略 ===

    这个函数注册所有工具的「第一遍」。部分工具（AgentTool、TeamCreate、SendMessage、
    TaskStop）需要运行时依赖（如 task_registry、team_context），在这里只做基础注册，
    后续在 _build_engine() 中做「二次布线」覆盖注册。

    工具分层：
      Tier 1 - 文件操作（顶层 import，随 main.py 启动就绑定）
      Tier 2 - 任务/搜索/notebook 等（lazy import，按需加载）
      Tier 3 - 协作工具 Agent/Team/SendMessage（需要 call_model_factory + 运行时注入）

    lazy import 的原因：避免循环依赖 + 减少启动时间。每个工具可能依赖不同的
    第三方库（如 notebook 依赖 nbformat），延迟到实际注册时才导入。
    """
    registry = ToolRegistry()
    # --- Tier 1: 核心文件操作工具（与 cwd 绑定）---
    registry.register(BashTool(cwd=cwd))
    registry.register(FileReadTool())
    registry.register(FileEditTool())
    registry.register(FileWriteTool())
    registry.register(GlobTool())
    registry.register(GrepTool())

    # --- Tier 2: 扩展工具（lazy import）---
    from xb.tools.task_tools.task_tools import (
        TaskCreateTool,
        TaskGetTool,
        TaskListTool,
        TaskStopTool,
        TaskUpdateTool,
    )

    registry.register(TaskCreateTool())
    registry.register(TaskGetTool())
    registry.register(TaskListTool())
    registry.register(TaskUpdateTool())
    registry.register(TaskStopTool())

    from xb.tools.web_fetch.web_fetch_tool import WebFetchTool

    registry.register(WebFetchTool())

    from xb.tools.ask_user.ask_user_tool import AskUserQuestionTool

    registry.register(AskUserQuestionTool(input_fn=True))

    from xb.tools.todo.todo_write_tool import TodoWriteTool

    registry.register(TodoWriteTool(project_dir=cwd))

    from xb.tools.web_search.web_search_tool import WebSearchTool

    registry.register(WebSearchTool())

    from xb.tools.notebook.notebook_edit_tool import NotebookEditTool

    registry.register(NotebookEditTool())

    from xb.tools.tool_search.tool_search_tool import ToolSearchTool

    registry.register(ToolSearchTool(registry=registry, mcp_manager=mcp_manager))

    # --- MCP Lazy Loading Tools ---
    # 只注册 McpLoadTools 工具，用于按需加载 MCP 服务器
    # McpListServers 已移除，因为它与懒加载目的矛盾：
    # - 懒加载的目的是不告诉模型有哪些 MCP 服务器
    # - 模型应该通过 ToolSearch 来发现需要的 MCP 服务器
    # - 只有 McpLoadTools 用于按需加载特定服务器
    if mcp_manager is not None:
        from xb.tools.mcp_tool import McpLoadToolsTool

        registry.register(McpLoadToolsTool(mcp_manager=mcp_manager))

    # SkillTool — 让模型可以通过工具调用加载 skill prompt
    # 注意：skills 还有另一条触发路径——在 _run_repl() 中注册为 slash command
    # 两条路径最终效果相同：把 skill 的 markdown prompt 注入 transcript
    from xb.skills.loader import load_skills as _load_skills
    from xb.tools.skill.skill_tool import SkillTool

    skills = _load_skills(cwd)
    registry.register(SkillTool(skills=skills))

    # PlanMode tools — enter/exit plan mode
    from xb.tools.plan_mode.plan_mode_tool import EnterPlanModeTool, ExitPlanModeTool

    registry.register(EnterPlanModeTool())
    registry.register(ExitPlanModeTool())

    # BriefTool — conversation summary stats
    from xb.tools.brief.brief_tool import BriefTool

    registry.register(BriefTool())

    # LSPTool — language server protocol integration (stub)
    from xb.tools.lsp.lsp_tool import LSPTool

    registry.register(LSPTool())

    # --- Tier 3: 协作工具（Team / Swarm）---
    # 这些工具在这里只做「骨架注册」，_build_engine() 会做二次布线注入 team_context
    from xb.tools.send_message.send_message_tool import SendMessageTool
    from xb.tools.team.team_create_tool import TeamCreateTool
    from xb.tools.team.team_delete_tool import TeamDeleteTool

    registry.register(TeamCreateTool())
    registry.register(TeamDeleteTool())
    registry.register(SendMessageTool())

    # AgentTool — 依赖 call_model_factory 来给子 agent 创建 call_model
    # call_model_factory 为 None 时（理论上不会发生）跳过注册
    if call_model_factory is not None:
        from xb.tools.agent.agent_tool import AgentTool

        registry.register(AgentTool(
            parent_registry=registry,
            call_model_factory=call_model_factory,
            model=model,
        ))

    return registry


async def _connect_mcp_servers(cwd: str, registry: ToolRegistry) -> None:
    """[DEPRECATED] Load MCP configs and connect servers.

    This function is deprecated in favor of lazy loading.
    MCP servers are now loaded on-demand using:
    - McpListServers: List all configured MCP servers
    - McpLoadTools: Load tools from specific MCP servers
    - ToolSearch: Search both registered tools and available MCP servers

    原功能：MCP (Model Context Protocol) 允许外部进程向 Claude Code 暴露自定义工具。
    配置来源: ~/.claude/mcp.json + 项目级 .mcp.json
    每个 MCP server 连接后，其工具会被动态注册到 registry 中，
    从此与内置工具一视同仁地参与 query_loop 的工具调用流程。
    """
    from xb.mcp.client import connect_mcp_server
    from xb.mcp.config import load_mcp_configs

    configs = load_mcp_configs(cwd)
    for config in configs:
        logger.info("Connecting MCP server: %s", config.name)
        await connect_mcp_server(config, registry)

#############################################添加新的API提供商！！！！！#######################################################
def _load_env_from_file(env_file: Path, result: dict[str, str]) -> None:
    """Load environment variables from a .env file into the result dictionary.
    
    This function does NOT set values to os.environ - that is done separately
    after all files are loaded, respecting priority order.
    
    Handles encoding gracefully by trying UTF-8 first, then falling back to
    system default encoding with error handling.
    """
    if env_file.is_file():
        content = ""
        # Try UTF-8 first (standard for .env files)
        try:
            content = env_file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # Fall back to system default encoding with error handling
            try:
                content = env_file.read_text(encoding="utf-8-sig")  # Handle BOM
            except UnicodeDecodeError:
                try:
                    content = env_file.read_text(encoding="mbcs")  # Windows ANSI
                except Exception:
                    # Last resort: read with errors ignored
                    content = env_file.read_text(encoding="utf-8", errors="ignore")
        
        for line in content.splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                key = k.strip()
                value = v.strip()
                # Only set if not already set (higher priority files take precedence)
                if key not in result:
                    result[key] = value


def _load_env() -> dict[str, str]:
    """Load config from environment variables and .env files from multiple locations.
    
    Priority order (highest to lowest):
    1. System environment variables (already set in os.environ)
    2. Current working directory (cwd) .env file
    3. User home directory config (~/.xbcli/.env or ~/.config/xbcli/.env)
    4. Installation package directory .env file (fallback)
    
    Supported keys: ANTHROPIC_API_KEY, ANTHROPIC_BASE_URL, DASHSCOPE_API_KEY, 
                    DEEPSEEK_API_KEY, OPENAI_API_KEY.
    """
    result: dict[str, str] = {}

    # Priority 4: Load from installation package directory first (lowest priority)
    install_env_file = Path(__file__).parent.parent / ".env"
    _load_env_from_file(install_env_file, result)

    # Priority 3: Load from user home directory config
    home = Path.home()
    user_env_paths = [
        home / ".xbcli" / ".env",
        home / ".config" / "xbcli" / ".env",
        home / ".xbcli.env",
    ]
    for user_env_file in user_env_paths:
        _load_env_from_file(user_env_file, result)

    # Priority 2: Load from current working directory .env file
    cwd_env_file = Path.cwd() / ".env"
    _load_env_from_file(cwd_env_file, result)

    # Priority 1: System environment variables override all .env files
    # Also, set all loaded values to os.environ so other parts of the code can access them
    supported_keys = (
        "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", 
        "DASHSCOPE_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"
    )
    
    for key in supported_keys:
        # First, check if already in os.environ (highest priority)
        env_val = os.environ.get(key)
        if env_val:
            result[key] = env_val
        # If not in os.environ but in result, set it to os.environ
        elif key in result:
            os.environ[key] = result[key]

    return result


def _get_api_key() -> str | None:
    """Get API key from environment variable or project .env file."""
    return _load_env().get("ANTHROPIC_API_KEY")


def _create_client_for_model(model: str) -> object:
    """Backward-compatible helper for legacy call sites.

    Returns an LLM provider for the given model.
    """
    return get_provider_for_model(model)


def _make_call_model_factory(provider: object) -> object:
    """Factory that creates call_model functions for a given model.

    Used by AgentTool to create call_model for sub-agents with different models.

    === call_model 三层抽象 ===

    理解 call_model 是理解整个系统依赖注入的关键：

    1. provider.stream_response( model=..., ...)
       ↑ 最底层：直接调 Anthropic SDK，返回 AsyncIterator[QueryEvent]

    2. call_model(**kwargs) → AsyncIterator[QueryEvent]
       ↑ 中间层：绑定了 client + model + max_tokens 的闭包
       query_loop 只认识这个签名，不关心底层是哪个 provider

    3. call_model_factory(model=..., max_tokens=...) → call_model
       ↑ 最顶层：给 AgentTool 用，让子 agent 可以指定不同的 model

    为什么 query_loop 不直接拿 client？
    → 解耦。测试时可以注入 mock_call_model，不需要真实 API 调用。
    → 子 agent 复用同一个 factory，自动继承父 agent 的 client 配置。

    注意：_build_engine() 中实际使用的 factory 是通过 engine_ref 闭包实现的，
    能够透传到 QueryEngine.make_call_model()，而非直接使用这个基础版本。
    """

    def factory(model: str = config.get("l1.models.default", "claude-sonnet-4-20250514"), max_tokens: int = config.get("l1.models.max_tokens", 16384)) -> object:
        async def call_model(**kwargs: object) -> AsyncIterator[QueryEvent]:
            # query_loop 在 max_output_tokens 恢复时会传入 max_tokens=65536（ESCALATED_MAX_TOKENS）
            # 这里用 pop 取出来，如果 query_loop 没传就用构造时的默认值
            effective_max: object = kwargs.pop("max_tokens", max_tokens)
            async for event in provider.stream_response( model=model, max_tokens=effective_max, **kwargs):  # type: ignore[arg-type]
                yield event

        return call_model

    return factory


def _make_call_model(provider: object, model: str, max_tokens: int = config.get("l1.models.max_tokens", 16384)) -> object:
    """Create a call_model function bound to a specific model.

    与 _make_call_model_factory 的区别：factory 返回的是「能造 call_model 的函数」，
    这个函数直接返回「一个绑定好的 call_model」。用于不需要动态切换 model 的场景。
    """

    async def call_model(**kwargs: object) -> AsyncIterator[QueryEvent]:
        # 同上：允许 query_loop 在运行时覆盖 max_tokens
        effective_max: object = kwargs.pop("max_tokens", max_tokens)
        async for event in provider.stream_response( model=model, max_tokens=effective_max, **kwargs):  # type: ignore[arg-type]
            yield event

    return call_model


def _build_system(cwd: str, model: str, claude_md: str | None) -> str:
    """Build the system prompt with memories and CLAUDE.md.

    === system prompt 的组成 ===

    build_system_prompt() 返回一个 list[str]，每个元素是一个「段落」，
    按以下顺序拼接（由 builder.py 控制）：

      1. Intro      — 身份声明 + 安全指令
      2. System     — 工具选择、输出格式等系统级行为
      3. Doing tasks — 任务执行原则
      4. Actions    — 高风险操作的确认规范
      5. Using tools — 工具使用规范（优先用专用工具而非 Bash）
      6. Tone/Style — 语气和风格
      7. Output efficiency — 简洁输出
      8. Environment — 运行时环境信息（cwd、OS、model 等）
      9. SUMMARIZE   — 工具结果摘要提示
     10. Memory      — 如果 memory_dir 存在，注入 memory 行为指令 + MEMORY.md 索引
     11. CLAUDE.md   — 如果找到 CLAUDE.md，注入用户自定义指令

    这些段落最终用 "\\n\\n" 拼成一个字符串，作为 API 请求的 system 参数。
    """
    from xb.memory.session_memory import get_memory_dir, load_memory_index

    # memory_dir 路径: ~/.claude/projects/<sha256(cwd)[:12]>/memory/
    mem_dir = get_memory_dir(cwd)
    # 提前 mkdir —— 让模型在 tool_use 中可以直接往这个目录写 memory 文件
    # 不在 get_memory_dir() 里做是因为读取路径不应该有写副作用
    mem_dir.mkdir(parents=True, exist_ok=True)
    # 读取 MEMORY.md 索引（一行一条的 markdown 链接列表），作为 memory prompt 的内容
    memory_index = load_memory_index(cwd)

    parts = build_system_prompt(
        cwd=cwd,
        model=model,
        xbcli_md_content=claude_md,
        memory_dir=str(mem_dir),
        memory_index_content=memory_index,
    )
    return "\n\n".join(parts)


def _build_engine(
    provider: object,
    model: str,
    cwd: str,
    *,
    is_interactive: bool = True,
) -> QueryEngine:
    """Build a QueryEngine with all runtime dependencies wired.

    Wiring: PermissionContext, TaskRegistry, BackgroundAgentManager, hooks.

    === 这是整个系统最关键的装配函数 ===

    _build_engine() 把散落的组件焊接成一台可以运转的机器：

    装配步骤（按执行顺序）：
      Step 1: 加载 CLAUDE.md → 构建 system prompt → 加载 hooks
      Step 2: 注入 coordinator prompt（如果处于 coordinator 模式）
      Step 3: 创建 PermissionContext（交互/非交互两种模式）
      Step 4: 创建 TaskRegistry + BackgroundAgentManager + TeamContext
      Step 5: 构建 call_model_factory（通过 engine_ref 延迟绑定）
      Step 6: 调用 _build_registry() 注册所有工具
      Step 7: 「二次布线」—— 用运行时依赖重新注册 AgentTool、TeamCreate 等
      Step 8: 组装 QueryEngine 实例

    为什么需要「二次布线」？
    → _build_registry() 注册工具时，TaskRegistry / TeamContext 等还不存在
    → 它们是在 _build_engine() 中创建的
    → 所以必须先注册一个「骨架版」工具，再用完整版覆盖
    → 这就是为什么你会看到 registry._tools.pop() + registry.register() 的模式

    engine_ref 闭包技巧：
    → factory 闭包捕获了 engine_ref（一个列表），engine 创建后才 append 进去
    → 这样 AgentTool 调用 factory 时，engine 已经存在，可以走 engine.make_call_model()
    → 如果 engine 还不存在（理论上不会），降级到 _make_call_model() 基础版
    """
    # === Step 1: 基础构建 ===
    claude_md = load_xbcli_md(cwd)       # 从 cwd 向上搜索 .claude/CLAUDE.md
    system = _build_system(cwd, model, claude_md)  # 拼装完整 system prompt
    hooks = load_hooks()                  # 从 ~/.claude/settings.json 读取 hook 配置

    # === Step 2: Coordinator 模式 ===
    # 如果设置了环境变量 CC_COORDINATOR=1，会在 system prompt 前面追加
    # coordinator 专用指令（教模型如何分配任务给 teammates）
    from xb.swarm.coordinator import maybe_inject_coordinator_prompt

    system = maybe_inject_coordinator_prompt(system)

    # === Step 3: 权限上下文 ===
    # PermissionMode.ACCEPT_EDITS: 文件编辑自动放行，危险操作仍需确认
    # is_interactive=False 时（print mode / 子 agent）：所有权限请求自动放行
    from xb.permissions.gate import PermissionContext, PermissionMode

    permission_ctx = PermissionContext(
        mode=PermissionMode.ACCEPT_EDITS,
        is_interactive=is_interactive,
    )

    # === Step 4: 运行时基础设施 ===
    from xb.session.task_registry import TaskRegistry as _TaskRegistry
    from xb.tools.agent.background import BackgroundAgentManager

    task_registry = _TaskRegistry()       # 跟踪所有后台任务（agent/teammate）的状态机
    bg_manager = BackgroundAgentManager(task_registry=task_registry)  # 管理后台 agent 的生命周期

    # TeamContext — 可变团队状态容器（team_name、成员列表）
    # 创建时是空的，TeamCreateTool 触发时才激活
    from xb.swarm.team_context import TeamContext

    team_context = TeamContext()

    # === Step 5: MCP Server Manager（懒加载）===
    # 创建 McpServerManager 来管理 MCP 服务器的懒加载
    # 只加载配置，不立即连接服务器
    from xb.mcp.manager import McpServerManager

    mcp_manager = McpServerManager(cwd=cwd, registry=None)
    mcp_server_count = mcp_manager.load_configs()
    if mcp_server_count > 0:
        logger.info("Loaded %d MCP server configurations (lazy loading enabled)", mcp_server_count)

    # === Step 6: call_model_factory（延迟绑定）===
    # engine_ref 是一个列表，engine 创建后才会被 append 进来
    # 这解决了「factory 需要 engine，但 engine 的构造又需要 factory」的鸡生蛋问题
    engine_ref: list[QueryEngine] = []

    def _factory(m: str | None = None, max_tokens: int = config.get("l1.models.max_tokens", 16384)) -> object:
        if engine_ref:
            # 正常路径：engine 已创建，走 QueryEngine.make_call_model()
            return engine_ref[0].make_call_model(model=m, max_tokens=max_tokens)
        # 降级路径：engine 还未创建（理论上不会走到这里）
        return _make_call_model(provider, m or model, max_tokens)

    # === Step 7: 工具注册（第一遍）===
    # 传入 mcp_manager 以支持 MCP 懒加载工具
    registry = _build_registry(cwd, call_model_factory=_factory, model=model, mcp_manager=mcp_manager)
    # 将 registry 注入到 mcp_manager 中（因为创建 registry 时需要 mcp_manager）
    mcp_manager._registry = registry

    # === Step 8: 二次布线 ===
    # 以下代码用完整版工具实例覆盖 _build_registry() 中注册的骨架版

    # 8a. AgentTool 二次布线：注入 bg_manager + cwd
    from xb.tools.agent.agent_tool import AGENT_TOOL_NAME, AgentTool

    if registry.get(AGENT_TOOL_NAME) is not None:
        registry._tools.pop(AGENT_TOOL_NAME, None)
        registry.register(AgentTool(
            parent_registry=registry,
            call_model_factory=_factory,
            model=model,
            bg_manager=bg_manager,
            cwd=cwd,
        ))

    # 8b. TeamCreate/Delete 二次布线：注入 team_context
    from xb.tools.team.team_create_tool import TeamCreateTool

    tc = registry.get("TeamCreate")
    if isinstance(tc, TeamCreateTool):
        tc._team_context = team_context

    td = registry.get("TeamDelete")
    if td is not None:
        td._team_context = team_context  # type: ignore[attr-defined]

    # 8c. SendMessage 二次布线：注入 team_context（使其能动态解析 team_name）
    from xb.tools.send_message.send_message_tool import SendMessageTool

    sm = registry.get("SendMessage")
    if isinstance(sm, SendMessageTool):
        sm._team_context = team_context

    # 8d. TaskStopTool 二次布线：注入 task_registry（使其能取消后台任务）
    from xb.tools.task_tools.task_tools import TaskStopTool

    task_stop = registry.get("TaskStop")
    if isinstance(task_stop, TaskStopTool):
        task_stop._task_registry = task_registry

    # === Step 9: 组装 QueryEngine ===
    # QueryEngine 是 main.py 和 query_loop 之间的中间层
    # 它持有：client, model, registry, system_prompt, hooks, permission_ctx
    # 并暴露 run_turn()（REPL 单轮）和 submit()（一次性提交）两个驱动接口
    engine = QueryEngine(
        provider=provider,
        model=model,
        registry=registry,
        system_prompt=system,
        hooks=hooks,
        permission_ctx=permission_ctx,
    )
    # 挂载额外的运行时状态（QueryEngine 构造函数未显式声明这些属性）
    engine._task_registry = task_registry  # type: ignore[attr-defined]
    engine._bg_manager = bg_manager  # type: ignore[attr-defined]
    engine._team_context = team_context  # type: ignore[attr-defined]
    engine._mcp_manager = mcp_manager  # type: ignore[attr-defined]
    # 关键：把 engine 放入 engine_ref，让 _factory 闭包从此能访问到 engine
    engine_ref.append(engine)
    return engine


def _read_multiline_input() -> str:
    """Read user input with multi-line support.

    多行输入判定规则（_needs_continuation）：
    - 行尾有反斜杠 \\ → 继续
    - 括号不平衡 ()[]{{}} → 继续
    - 三引号未闭合 \"\"\"/''' → 继续
    """
    lines: list[str] = []
    try:
        first_line = console.input("[bold blue]> [/]")
    except EOFError:
        raise
    except KeyboardInterrupt:
        console.print()
        return ""

    lines.append(first_line)

    while _needs_continuation(lines):
        try:
            next_line = console.input("[dim]... [/]")
            lines.append(next_line)
        except (EOFError, KeyboardInterrupt):
            break

    return "\n".join(lines)


def _needs_continuation(lines: list[str]) -> bool:
    """Check if input needs more lines."""
    text = "\n".join(lines)
    if text.rstrip().endswith("\\"):
        return True
    open_count = text.count("(") + text.count("[") + text.count("{")
    close_count = text.count(")") + text.count("]") + text.count("}")
    if open_count > close_count:
        return True
    return text.count('"""') % 2 != 0 or text.count("'''") % 2 != 0


# ---------------------------------------------------------------------------
# --print mode
# ---------------------------------------------------------------------------


async def _run_print_mode(prompt: str, model: str) -> None:
    """Non-interactive mode: single prompt -> output -> exit.

    P0.5a: Uses QueryEngine to encapsulate runtime dependencies.

    print mode 是最简路径：
      API key → client → _build_engine() → MCP → engine.submit(prompt)
    不需要 session 持久化、memory extraction、resume 等 REPL 专属逻辑。
    engine.submit() 内部创建 transcript [UserMessage(prompt)]，然后直接跑 query_loop。
    """
    env = _load_env()
    
    try:
        provider = get_provider_for_model(model)
    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        sys.exit(1)
    cwd = str(Path.cwd())

    engine = _build_engine(provider, model, cwd, is_interactive=False)

    async for event in engine.submit(prompt, max_turns=20):
        render_event(event)


# ---------------------------------------------------------------------------
# REPL mode
# ---------------------------------------------------------------------------


async def _run_repl(model: str, resume_id: str | None = None) -> None:
    """Interactive REPL mode.

    P0.5a: Uses QueryEngine for runtime wiring.

    === REPL 主循环结构 ===

    整个函数分为三个阶段：

    【初始化阶段】
      - 创建 client + engine + MCP 连接
      - 注册 skills 为 slash commands
      - 创建 ExtractionCoordinator（后台 memory 提取）
      - 如果有 resume_id，加载并修复旧 transcript + task snapshot

    【主循环】 while True:
      A. 读取用户输入（支持多行）
      B. 判断是否是 slash command（/clear, /compact, /model, /skill）
         → 是：立即处理，continue 回到循环顶部
         → 否：构造 UserMessage，append 到 transcript
      C. 收件箱轮询（如果处于 team 模式，拉取 teammate 消息注入 transcript）
      D. engine.run_turn() → 驱动一轮 query_loop，消费事件流渲染 UI
      E. 后处理：
         - save_session(): 持久化 transcript + task snapshot
         - _bg_extract(): 后台异步提取 memory（不阻塞下一轮输入）

    【退出】
      - 用户输入 EOF（Ctrl+D）时退出
    """
    env = _load_env()
    try:
        provider = get_provider_for_model(model)
    except Exception as e:
        console.print(f"[red]Error: {e}[/]")
        sys.exit(1)
    cwd = str(Path.cwd())

    engine = _build_engine(provider, model, cwd)

    # Skills — load and register as slash commands
    skills = load_skills(cwd)
    if skills:
        from xb.commands.registry import register_command

        for skill in skills:
            _name = skill.name

            def _make_skill_handler(name: str) -> object:
                def handler(**_kwargs: object) -> str:
                    return f"__SKILL__{name}"
                return handler

            register_command(skill.name, skill.description, _make_skill_handler(_name))

    # messages 是 engine 内部 transcript 的引用——同一个 list 对象
    # REPL 中对 messages 的操作（append/clear/extend）直接影响 engine 的状态
    messages: list[Message] = engine.messages
    from xb.session.recovery import validate_transcript
    from xb.session.storage import load_session, load_task_snapshot

    def _restore_session_state(target_session_id: str) -> int | None:
        """Replace current runtime state with a persisted session."""
        loaded = load_session(target_session_id)
        if not loaded:
            return None

        repaired = validate_transcript(loaded)
        messages.clear()
        messages.extend(repaired)

        if hasattr(engine, "_task_registry"):
            task_registry = engine._task_registry
            if hasattr(task_registry, "_tasks"):
                task_registry._tasks.clear()

            task_snap = load_task_snapshot(target_session_id)
            if task_snap:
                task_registry.restore(task_snap)

        return len(messages)

    # _bg_tasks 持有后台 memory extraction 的 asyncio.Task 引用，防止被 GC 回收
    _bg_tasks: set[asyncio.Task[None]] = set()

    # ExtractionCoordinator 替代了直接调用 extract_memories()
    # 它内部维护增量计数（_last_extracted_count）和 coalescing 逻辑：
    # 如果上一次提取还在运行，新请求会被合并（设置 dirty 标记），等上一次完成后自动重跑
    from xb.memory.extractor import ExtractionCoordinator

    extraction_coord = ExtractionCoordinator()

    # === Resume 恢复流程 ===
    # 从 ~/.claude/sessions/<session_id>.jsonl 加载旧 transcript
    # 必须做 validate_transcript() 修复，因为上次可能是中途崩溃退出的，
    # transcript 末尾可能有 orphaned tool_use（没有配对的 tool_result）
    # → 不修复的话 API 调用会报协议错误
    if resume_id:
        restored_count = _restore_session_state(resume_id)
        if restored_count is not None:
            console.print(f"[dim]Resumed session {resume_id} ({restored_count} messages)[/]")
        else:
            console.print(f"[yellow]Session {resume_id} not found, starting fresh.[/]")

    from uuid import uuid4

    from xb.ui.renderer import print_welcome

    print_welcome()
    session_id = resume_id or str(uuid4())[:8]
    claude_md = load_xbcli_md(cwd)

    async def _run_and_render_turn() -> None:
        async for event in engine.run_turn():
            render_event(event)
            if isinstance(event, TurnComplete):
                engine._total_input_tokens += event.usage.input_tokens
                engine._total_output_tokens += event.usage.output_tokens

    # ==========================================
    # === REPL 主循环开始 ===
    # ==========================================
    while True:
        # --- A. 读取用户输入 ---
        try:
            user_input = _read_multiline_input()
        except EOFError:
            console.print("\nBye!")
            break

        if not user_input.strip():
            continue

        # --- B. Slash command 处理 ---
        # slash command 不进入 query_loop，而是在 REPL 层直接处理
        # 每个 command handler 返回一个标记字符串（__CLEAR__, __MODEL__xxx 等）
        if user_input.strip().startswith("/"):
            from xb.commands.registry import get_command, parse_slash_command

            cmd_name, cmd_args = parse_slash_command(user_input)
            cmd = get_command(cmd_name)
            if cmd is None:
                console.print(f"[red]Unknown command: /{cmd_name}[/]")
                continue

            result = cmd.handler(
                args=cmd_args,
                current_model=engine.model,
                total_input_tokens=engine.total_input_tokens,
                total_output_tokens=engine.total_output_tokens,
            )

            # 各 slash command 的处理分支：
            # __CLEAR__   → 清空 transcript（messages.clear()）
            # __COMPACT__ → 手动触发 compact（压缩 transcript）
            # __MODEL__x  → 切换模型 + 重建 system prompt
            # __SKILL__x  → 把 skill prompt 作为 UserMessage 注入 transcript
            if result == "__CLEAR__":
                messages.clear()
                console.print("[dim]Conversation cleared.[/]")
                continue
            elif result == "__COMPACT__":
                from xb.compact.compact import compact_messages

                compacted = await compact_messages(
                    messages,
                    engine.make_call_model(max_tokens=config.get("l2.compaction.compact_model_max_tokens", 4096)),
                )
                messages.clear()
                messages.extend(compacted)
                console.print("[yellow]Context compacted.[/]")
                continue

            elif result == "__EXIT__":
                console.print("\nBye!")
                break

            elif result == "__CONFIG__":
                providers = config.get("l1.providers", {})
                provider_names = ", ".join(sorted(providers.keys())) if providers else "(none)"
                console.print(
                    "\n".join(
                        [
                            f"Current model: {engine.model}",
                            f"Configured providers: {provider_names}",
                            f"Model max_tokens: {config.get('l1.models.max_tokens', 16384)}",
                            f"Working directory: {cwd}",
                        ]
                    )
                )
                continue

            elif isinstance(result, str) and result.startswith("__UNDO__"):
                if not messages:
                    console.print("[yellow]Nothing to undo.[/]")
                    continue

                arg = result[len("__UNDO__"):].strip()
                steps = 1
                if arg:
                    if not arg.isdigit():
                        console.print("[yellow]Usage: /undo [number][/]")
                        continue
                    steps = max(1, min(int(arg), 50))

                removed_total = 0
                affected_turns = 0
                for _ in range(steps):
                    target: tuple[int, int] | None = None
                    for i in range(len(messages) - 1, -1, -1):
                        if not isinstance(messages[i], UserMessage):
                            continue
                        j = i + 1
                        while j < len(messages) and not isinstance(messages[j], UserMessage):
                            j += 1
                        if j > i + 1:
                            target = (i, j)
                            break

                    if target is None:
                        break

                    user_idx, end_idx = target
                    removed = end_idx - user_idx - 1
                    del messages[user_idx + 1:end_idx]
                    removed_total += removed
                    affected_turns += 1

                if affected_turns == 0:
                    console.print("[yellow]No model output to undo.[/]")
                else:
                    console.print(
                        f"[dim]Undid {affected_turns} turn(s), removed {removed_total} model message(s). User inputs kept.[/]"
                    )
                continue

            elif result == "__RETRY__":
                if not messages:
                    console.print("[yellow]Nothing to retry.[/]")
                    continue

                removed_any = False
                while messages and not isinstance(messages[-1], UserMessage):
                    messages.pop()
                    removed_any = True

                if not messages or not isinstance(messages[-1], UserMessage):
                    console.print("[yellow]No previous user message to retry.[/]")
                    continue

                if removed_any:
                    console.print("[dim]Retrying last turn...[/]")
                else:
                    console.print("[dim]Generating response for the latest user input...[/]")
                try:
                    await _run_and_render_turn()
                except KeyboardInterrupt:
                    console.print("\n[dim]Interrupted.[/]")
                continue

            elif isinstance(result, str) and result.startswith("__HISTORY__"):
                arg = result[len("__HISTORY__"):].strip()

                from xb.session.history import get_history

                history_entries = get_history(project=cwd, limit=5000)
                if not history_entries:
                    console.print("[dim]No conversation history yet.[/]")
                    continue

                sessions: dict[str, dict[str, object]] = {}
                for entry in history_entries:
                    sid = entry.session_id.strip()
                    if not sid:
                        continue
                    if sid not in sessions:
                        sessions[sid] = {
                            "preview": entry.display,
                            "timestamp": entry.timestamp,
                            "turns": 0,
                        }
                    sessions[sid]["turns"] = int(sessions[sid]["turns"]) + 1

                if not sessions:
                    console.print("[dim]No restorable sessions found in history.[/]")
                    continue

                session_rows = list(sessions.items())

                if arg:
                    target_sid: str | None = None
                    if arg.isdigit():
                        idx = int(arg)
                        if 1 <= idx <= len(session_rows):
                            target_sid = session_rows[idx - 1][0]
                        else:
                            console.print(
                                f"[yellow]Invalid history id: {arg}. Use /history to see valid ids (1-{len(session_rows)}).[/]"
                            )
                            continue
                    else:
                        if arg in sessions:
                            target_sid = arg
                        else:
                            matches = [sid for sid, _ in session_rows if sid.startswith(arg)]
                            if len(matches) == 1:
                                target_sid = matches[0]
                            elif len(matches) > 1:
                                console.print("[yellow]Session id is ambiguous. Please use a longer id prefix.[/]")
                                continue
                            else:
                                console.print("[yellow]Session id not found. Use /history to view available ids.[/]")
                                continue

                    if target_sid == session_id:
                        console.print(f"[dim]Already on session {session_id}.[/]")
                        continue

                    restored_count = _restore_session_state(target_sid)
                    if restored_count is None:
                        console.print(
                            f"[yellow]Session {target_sid} could not be loaded. It may have been deleted.[/]"
                        )
                        continue

                    session_id = target_sid
                    console.print(f"[dim]Resumed session {session_id} ({restored_count} messages)[/]")
                    continue

                selected = session_rows[:10]
                lines = [
                    f"Recent sessions (newest first, showing {len(selected)}/{len(sessions)}):"
                ]
                for idx, (sid, info) in enumerate(selected, 1):
                    preview = str(info.get("preview", "")).replace("\n", " ").replace("\r", " ").strip()
                    preview = preview or "[empty]"
                    if len(preview) > 80:
                        preview = preview[:77] + "..."
                    marker = "*" if sid == session_id else " "
                    lines.append(
                        f"{marker} {idx}. {sid[:8]} - {preview} (turns={info.get('turns', 0)})"
                    )
                lines.append("Use /history <id> to resume (id is the list number or session id prefix).")
                console.print("\n".join(lines))
                continue

            elif isinstance(result, str) and result.startswith("__MODEL__"):
                new_model = result[len("__MODEL__"):]
                try:
                    engine._provider = get_provider_for_model(new_model)  # type: ignore[attr-defined]
                except Exception as e:
                    console.print(f"[red]Error: {e}[/]")
                    continue

                engine.model = new_model
                engine.system_prompt = _build_system(cwd, engine.model, claude_md)
                console.print(f"[dim]Model changed to: {engine.model}[/]")
                continue

            elif isinstance(result, str) and result.startswith("__SKILL__"):
                from xb.skills.loader import get_skill_by_name

                skill_name = result[len("__SKILL__"):]
                found_skill = get_skill_by_name(skills, skill_name)
                if found_skill:
                    messages.append(UserMessage(content=found_skill.prompt))
                    console.print(f"[dim]Skill /{skill_name} activated[/]")
                else:
                    console.print(f"[red]Skill not found: {skill_name}[/]")
                    continue
            else:
                console.print(result)
                continue
        else:
            # 普通用户输入 → 构造 UserMessage 追加到 transcript
            # 这是 transcript 的第一个写入点：用户消息落盘
            messages.append(UserMessage(content=user_input))

        # 记录到输入历史（~/.claude/history.jsonl），用于 session 列表展示
        add_to_history(HistoryEntry(
            display=user_input[:200],
            timestamp=time.time(),
            project=cwd,
            session_id=session_id,
        ))

        # --- C. 收件箱轮询（仅 Team 模式）---
        # 在进入 query_loop 之前，检查是否有 teammate 发来的消息
        # 如果有，把它们包装成 <task-notification> 格式的 UserMessage 注入 transcript
        # 这样模型在下一轮就能看到 teammate 的汇报
        if hasattr(engine, '_team_context') and engine._team_context.is_active:
            from xb.swarm.identity import TEAM_LEAD_NAME
            from xb.swarm.mailbox import TeammateMailbox

            try:
                mailbox = TeammateMailbox(engine._team_context.team_name)
                inbox = mailbox.receive(TEAM_LEAD_NAME)
                if inbox:
                    mailbox.mark_all_read(TEAM_LEAD_NAME)
                    for msg in inbox:
                        notification = f"<task-notification>\n[From {msg.from_name}]: {msg.text}\n</task-notification>"
                        messages.append(UserMessage(content=notification))
                        console.print(f"[dim]Received message from {msg.from_name}[/]")
            except Exception as e:
                logger.debug("Inbox poll failed: %s", e)

        # --- D. 驱动内核 ---
        # engine.run_turn() 内部调用 query_loop()，这是状态机运转的入口
        # query_loop 是一个 async generator，每 yield 一个 QueryEvent 就在这里被消费
        # 事件类型：TextDelta（文本增量）、ToolUseStart（工具调用开始）、
        #           ToolResultReady（工具结果）、TurnComplete（单轮结束）、ErrorEvent 等
        try:
            await _run_and_render_turn()
        except KeyboardInterrupt:
            console.print("\n[dim]Interrupted.[/]")
            continue

        # --- E. 后处理 ---

        # E1. 持久化 transcript + task 状态
        # 每轮结束都存一次，这样即使下次崩溃也能 resume 恢复
        task_snap = engine._task_registry.snapshot() if hasattr(engine, '_task_registry') else None
        save_session(session_id, messages, task_snapshot=task_snap)

        # E2. 后台 memory extraction
        # 用一个低配的 call_model（max_tokens=1024）去扫描最近的对话，
        # 提取值得长期记忆的信息保存到 memory 文件 + 更新 MEMORY.md 索引
        # 整个过程是异步的（asyncio.create_task），不阻塞下一轮用户输入
        _extraction_call = engine.make_call_model(max_tokens=config.get("l2.memory_extraction.extraction_model_max_tokens", 1024))
        _extraction_msgs = messages
        _extraction_cwd = cwd

        async def _bg_extract(
            msgs: list[Message] = _extraction_msgs,
            wd: str = _extraction_cwd,
            call: object = _extraction_call,
        ) -> None:
            try:
                saved = await extraction_coord.request_extraction(msgs, wd, call)
                if saved:
                    console.print(f"[dim]Saved {len(saved)} memory(s): {', '.join(saved)}[/]")
            except Exception as e:
                logger.debug("Memory extraction skipped: %s", e)

        task = asyncio.create_task(_bg_extract())
        _bg_tasks.add(task)                       # 持有引用防止 GC
        task.add_done_callback(_bg_tasks.discard)  # 完成后自动移除


# ===========================================================================
# CLI 入口
# ===========================================================================

@click.command()
@click.option("-p", "--print", "print_mode", is_flag=True, help="Non-interactive mode")
@click.option("--model", default=config.get("l1.models.default", "claude-sonnet-4-20250514"), help="Model to use")
@click.option("--verbose", is_flag=True, help="Verbose output")
@click.option("-c", "--resume", "resume_id", default=None, help="Resume session by ID")
@click.argument("prompt", required=False)
def main(
    print_mode: bool,
    model: str,
    verbose: bool,
    resume_id: str | None,
    prompt: str | None,
) -> None:
    """xb-CLI -- AI Code CLI.

    两种运行模式：
      1. print mode (-p): echo "prompt" | python -m xb -p → 单次输出后退出
      2. REPL mode (默认): 交互式对话循环，支持 /command、resume、memory
    """
    if verbose:
        logging.basicConfig(level=logging.DEBUG)

    if print_mode:
        if not prompt:
            prompt = sys.stdin.read().strip()
        if not prompt:
            console.print("[red]Error: No prompt provided.[/]")
            sys.exit(1)
        asyncio.run(_run_print_mode(prompt, model))
    else:
        asyncio.run(_run_repl(model, resume_id=resume_id))


if __name__ == "__main__":
    main()
