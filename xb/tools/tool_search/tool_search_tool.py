"""ToolSearchTool — search registered tools by name and description.

Corresponds to TS: tools/ToolSearchTool.

该工具实现了工具的"自省"能力：当模型不确定应该使用哪个工具时，
可以通过关键词搜索来发现可用工具。这在延迟加载（deferred tools）
场景下尤其重要——模型只知道工具名称，需要搜索才能获取完整定义。

扩展功能：
- 支持搜索已注册的工具
- 支持搜索可用的 MCP 服务器（懒加载）
- 显示 MCP 服务器的连接状态和可用工具数量
"""

from __future__ import annotations

import logging
from typing import Any

from xb.tools.base import Tool, ToolRegistry, ToolResult, ToolSchema

logger = logging.getLogger(__name__)

TOOL_SEARCH_TOOL_NAME = "ToolSearch"


class ToolSearchTool(Tool):
    """Search registered tools by name and description.

    Corresponds to TS: tools/ToolSearchTool.
    Accepts a ToolRegistry in the constructor to search across all registered tools.
    Also supports searching MCP servers if McpServerManager is provided.

    使用基于关键词匹配的简单评分机制，名称匹配权重高于描述匹配，
    精确名称匹配给予额外加分，最终按分数降序排列。
    """

    def __init__(self, registry: ToolRegistry, mcp_manager: Any | None = None) -> None:
        """Initialize the ToolSearchTool.

        Args:
            registry: Tool registry for searching registered tools
            mcp_manager: Optional McpServerManager for searching MCP servers
        """
        self._registry = registry
        self._mcp_manager = mcp_manager

    def get_name(self) -> str:
        return TOOL_SEARCH_TOOL_NAME

    def get_schema(self) -> ToolSchema:
        description = "Search registered tools by name and description. "
        if self._mcp_manager:
            description += "Also searches available MCP servers (lazy-loadable tools)."

        return ToolSchema(
            name=TOOL_SEARCH_TOOL_NAME,
            description=description,
            input_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query to match against tool names and descriptions",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return",
                        "default": 5,
                    },
                    "include_mcp_servers": {
                        "type": "boolean",
                        "description": "Whether to include MCP servers in search results (default: true)",
                        "default": True,
                    },
                },
                "required": ["query"],
            },
        )

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return True

    async def execute(self, tool_input: dict[str, Any]) -> ToolResult:
        query = tool_input.get("query", "")
        max_results = int(tool_input.get("max_results", 5))
        include_mcp = bool(tool_input.get("include_mcp_servers", True))

        if not query:
            return ToolResult(content="Error: query is required", is_error=True)

        query_lower = query.lower()
        query_terms = query_lower.split()

        results: list[tuple[int, str, str, str]] = []

        for tool in self._registry.list_tools():
            schema = tool.get_schema()
            name = schema.name
            description = schema.description
            name_lower = name.lower()
            desc_lower = description.lower()

            score = 0
            for term in query_terms:
                if term in name_lower:
                    score += 10
                if term in desc_lower:
                    score += 5

            if query_lower == name_lower:
                score += 50

            if score > 0:
                results.append((score, name, description, "tool"))

        if include_mcp and self._mcp_manager:
            mcp_servers = self._mcp_manager.search_servers(query)
            for server in mcp_servers:
                is_connected = self._mcp_manager.is_connected(server.name)

                score = 0
                name_lower = server.name.lower()

                if query_lower == name_lower:
                    score += 100
                elif query_lower in name_lower:
                    score += 50

                if server.command:
                    command_lower = server.command.lower()
                    if query_lower in command_lower:
                        score += 30

                if score > 0:
                    status = "CONNECTED" if is_connected else "AVAILABLE (not loaded)"
                    desc = f"[MCP SERVER - {status}] "
                    if server.transport == "stdio":
                        desc += f"command: {server.command}"
                        if server.args:
                            desc += f" {' '.join(server.args)}"
                    else:
                        desc += f"{server.transport}: {server.url}"

                    if is_connected:
                        desc += " - Tools already registered, ready to use"
                    else:
                        desc += " - Use McpLoadTools to load this server's tools"

                    results.append((score, f"MCP:{server.name}", desc, "mcp_server"))

        results.sort(key=lambda x: x[0], reverse=True)
        results = results[:max_results]

        if not results:
            msg = f"No tools or MCP servers found matching '{query}'. "
            if self._mcp_manager:
                available_servers = self._mcp_manager.get_available_servers()
                if available_servers:
                    msg += f"\nAvailable MCP servers (use McpLoadTools to load):"
                    for s in available_servers:
                        status = " (connected)" if self._mcp_manager.is_connected(s.name) else ""
                        msg += f"\n  - {s.name}{status}"
                else:
                    msg += "\nNo MCP servers configured."
            return ToolResult(content=msg)

        lines = []
        tool_count = 0
        mcp_count = 0

        for _score, name, description, result_type in results:
            if result_type == "mcp_server":
                mcp_count += 1
                lines.append(f"- {name}")
                lines.append(f"  {description}")
            else:
                tool_count += 1
                lines.append(f"- {name}: {description}")

        summary_parts = []
        if tool_count > 0:
            summary_parts.append(f"{tool_count} registered tool(s)")
        if mcp_count > 0:
            summary_parts.append(f"{mcp_count} MCP server(s)")

        summary = "Found " + " and ".join(summary_parts) + ":\n"
        return ToolResult(content=summary + "\n".join(lines))
