"""MCP server configuration loading.

从两个来源加载 MCP 服务器配置：
1. 用户级配置：~/.xbcli/settings.json 中的 mcpServers 字段
2. 项目级配置：项目根目录下的 .mcp.json 文件

项目级配置会追加在用户级配置之后，两者都有效。
如果同名服务器在两处都有定义，目前不做去重（都会被加载）。

Corresponds to TS: services/mcp/config.ts.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class McpServerConfig:
    """Configuration for a single MCP server."""

    # 服务器的唯一标识名称（来自配置文件的 key）
    name: str
    # 传输协议类型："stdio"（子进程）| "sse"（Server-Sent Events）| "http"
    transport: str  # "stdio" | "sse" | "http"
    # stdio 模式下的启动命令（如 "npx"、"python"）
    command: str = ""
    # 传给 command 的命令行参数列表
    args: list[str] = field(default_factory=list)
    # 传给子进程的环境变量（仅 stdio 模式有效）
    env: dict[str, str] = field(default_factory=dict)
    # SSE/HTTP 模式下的服务器 URL
    url: str = ""
    # 工作目录（可选）
    cwd: str = ""
    # HTTP 头信息（仅 SSE/HTTP 模式有效）
    headers: dict[str, str] = field(default_factory=dict)
    # 是否启用该服务器（可选，默认为 True）
    enabled: bool = True


def load_mcp_configs(
    cwd: str,
    xbcli_dir: Path | None = None,
) -> list[McpServerConfig]:
    """Load MCP server configurations from standard locations.

    Supports standard MCP JSON configuration format used by Claude Desktop,
    VS Code, Cursor, and other MCP-compatible clients.

    Sources (in order of priority, later sources override earlier ones):
    1. ~/.mcp.json (user-level standard config)
    2. ~/.xbcli/settings.json -> mcpServers (xbcli-specific)
    3. .mcp.json in project root (project-level standard config)
    4. mcp.json in project root (alternative project-level name)
    5. .vscode/mcp.json (VS Code style config)
    """
    configs: list[McpServerConfig] = []
    seen_names: set[str] = set()

    def _load_from_path(path: Path, root_key: str = "mcpServers") -> None:
        """Load MCP config from a file and add to configs if not already seen."""
        if not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            mcp_servers = data.get(root_key, {})
            for name, server_config in mcp_servers.items():
                if name in seen_names:
                    continue
                cfg = _parse_server_config(name, server_config)
                if cfg and cfg.enabled:
                    configs.append(cfg)
                    seen_names.add(name)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to load MCP config from %s: %s", path, e)

    # --- 来源 1：用户级标准配置 ~/.mcp.json ---
    home = Path.home()
    _load_from_path(home / ".mcp.json")

    # --- 来源 2：用户级 xbcli 特定配置 ---
    settings_path = (xbcli_dir or home / ".xbcli") / "settings.json"
    _load_from_path(settings_path)

    # --- 来源 3：项目级标准配置 .mcp.json ---
    project_dir = Path(cwd)
    _load_from_path(project_dir / ".mcp.json")

    # --- 来源 4：项目级替代配置 mcp.json ---
    _load_from_path(project_dir / "mcp.json")

    # --- 来源 5：VS Code 风格配置 ---
    _load_from_path(project_dir / ".vscode" / "mcp.json", root_key="servers")

    return configs


def _parse_server_config(name: str, raw: dict[str, Any]) -> McpServerConfig | None:
    """Parse a single MCP server config entry.

    Supports standard MCP configuration format:
    - Auto-detects transport type if not explicitly specified
    - For stdio: requires 'command' field
    - For http/sse: requires 'url' field
    - Supports optional fields: cwd, headers, enabled
    """
    # 检查 enabled 字段（如果显式设置为 false 则跳过）
    enabled = raw.get("enabled", True)
    if enabled is False:
        logger.info("Skipping disabled MCP server '%s'", name)
        return None

    # 兼容两种 key 名："type"（新版格式）和 "transport"（旧版格式）
    # 如果都没有，根据配置内容自动推断
    transport = raw.get("type", raw.get("transport", ""))

    # 自动推断传输类型（支持标准配置中不显式指定 type 的情况）
    if not transport:
        # 检查是否有 command（stdio 模式）
        if raw.get("command"):
            transport = "stdio"
        # 检查是否有 url（http/sse 模式）
        elif raw.get("url"):
            # 默认使用 http，除非显式指定 sse
            transport = "http"
        else:
            logger.warning("Skipping MCP server '%s': cannot determine transport type (missing command or url)", name)
            return None

    # 验证传输类型
    if transport not in ("stdio", "sse", "http"):
        logger.warning("Skipping MCP server '%s': unknown transport '%s'", name, transport)
        return None

    # 读取公共可选字段
    cwd = raw.get("cwd", "")
    headers = raw.get("headers", {})
    # 同时支持 requestInit.headers（Tabnine/FastMCP 风格）
    if not headers and "requestInit" in raw:
        headers = raw["requestInit"].get("headers", {})

    if transport == "stdio":
        # stdio 模式必须指定 command，这是启动子进程的入口
        command = raw.get("command", "")
        if not command:
            logger.warning("Skipping MCP server '%s': missing command for stdio transport", name)
            return None
        return McpServerConfig(
            name=name,
            transport=transport,
            command=command,
            args=raw.get("args", []),
            env=raw.get("env", {}),
            cwd=cwd,
            headers=headers,
            enabled=enabled,
        )

    # SSE 或 HTTP 模式：需要指定服务器 URL
    url = raw.get("url", "")
    if not url:
        logger.warning("Skipping MCP server '%s': missing url for %s transport", name, transport)
        return None
    return McpServerConfig(
        name=name,
        transport=transport,
        url=url,
        cwd=cwd,
        headers=headers,
        enabled=enabled,
    )
