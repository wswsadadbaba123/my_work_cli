"""McpLoadToolsTool - load MCP server tools on demand.

This tool allows the model to load MCP server tools when needed,
implementing lazy loading to save context space.
"""

from __future__ import annotations

import logging
from typing import Any

from xb.tools.base import Tool, ToolResult, ToolSchema

logger = logging.getLogger(__name__)

MCP_LOAD_TOOLS_TOOL_NAME = "McpLoadTools"
MCP_LIST_SERVERS_TOOL_NAME = "McpListServers"


class McpLoadToolsTool(Tool):
    """Load MCP server tools on demand.

    This tool connects to an MCP server and registers all its tools
    in the tool registry. Use this when you need to use tools from
    an MCP server that hasn't been loaded yet.

    IMPORTANT: This tool is part of the lazy loading mechanism.
    - Do NOT expose all MCP server names in the schema
    - Use ToolSearch to discover available MCP servers first
    - Then use this tool to load the specific server you need
    """

    def __init__(self, mcp_manager: Any) -> None:
        """Initialize the McpLoadToolsTool.

        Args:
            mcp_manager: McpServerManager instance to manage MCP servers
        """
        self._mcp_manager = mcp_manager

    def get_name(self) -> str:
        return MCP_LOAD_TOOLS_TOOL_NAME

    def get_schema(self) -> ToolSchema:
        description = (
            "Load tools from an MCP server on demand. "
            "This is part of the lazy loading mechanism for MCP servers.\n\n"
            "How to use:\n"
            "1. First, use ToolSearch to search for tools or MCP servers you need\n"
            "2. ToolSearch will show both registered tools and available MCP servers\n"
            "3. If you find an MCP server you want to use, note its name\n"
            "4. Use this tool (McpLoadTools) with the server name to load its tools\n"
            "5. After loading, use ToolSearch again to discover the newly available tools\n\n"
            "IMPORTANT: You MUST use ToolSearch first to discover the server name. "
            "Do not guess server names - they are configured by the user."
        )

        return ToolSchema(
            name=MCP_LOAD_TOOLS_TOOL_NAME,
            description=description,
            input_schema={
                "type": "object",
                "properties": {
                    "server_name": {
                        "type": "string",
                        "description": (
                            "Name of the MCP server to load tools from. "
                            "You MUST discover this name using ToolSearch first. "
                            "ToolSearch results will show MCP servers with the format 'MCP:{server_name}'."
                        ),
                    },
                    "server_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Optional: List of MCP server names to load (for loading multiple servers at once). "
                            "Again, discover these names using ToolSearch first."
                        ),
                    },
                },
                "required": ["server_name"],
            },
        )

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return False

    async def execute(self, tool_input: dict[str, Any]) -> ToolResult:
        server_name = tool_input.get("server_name", "")
        server_names = tool_input.get("server_names", [])

        if not server_name and not server_names:
            return ToolResult(
                content="Error: server_name or server_names is required",
                is_error=True,
            )

        servers_to_load: list[str] = []
        if server_name:
            servers_to_load.append(server_name)
        servers_to_load.extend(server_names)

        available_servers = self._mcp_manager.get_available_servers()
        available_names = {s.name for s in available_servers}

        invalid_servers = [name for name in servers_to_load if name not in available_names]
        if invalid_servers:
            available_list = ", ".join(available_names) if available_names else "(none configured)"
            return ToolResult(
                content=f"Error: MCP servers not found: {', '.join(invalid_servers)}. "
                f"Available servers: {available_list}",
                is_error=True,
            )

        results: list[str] = []
        success_count = 0

        for name in servers_to_load:
            if self._mcp_manager.is_connected(name):
                results.append(f"- {name}: Already connected (tools already loaded)")
                success_count += 1
                continue

            logger.info("Loading MCP server: %s", name)
            success = await self._mcp_manager.connect_server(name)

            if success:
                results.append(f"- {name}: Successfully connected and tools loaded")
                success_count += 1
            else:
                results.append(f"- {name}: FAILED to connect (check logs for details)")

        summary = (
            f"Loaded {success_count} of {len(servers_to_load)} MCP server(s):\n"
            + "\n".join(results)
        )

        if success_count > 0:
            summary += "\n\nThe tools from these servers are now available for use. "
            summary += "You can use ToolSearch to discover the available tools."

        return ToolResult(content=summary)


class McpListServersTool(Tool):
    """List all available MCP servers and their connection status.

    This tool shows which MCP servers are configured and which are
    currently connected (tools loaded).
    """

    def __init__(self, mcp_manager: Any) -> None:
        """Initialize the McpListServersTool.

        Args:
            mcp_manager: McpServerManager instance
        """
        self._mcp_manager = mcp_manager

    def get_name(self) -> str:
        return MCP_LIST_SERVERS_TOOL_NAME

    def get_schema(self) -> ToolSchema:
        return ToolSchema(
            name=MCP_LIST_SERVERS_TOOL_NAME,
            description="List all configured MCP servers and their connection status. "
            "Shows which servers are available to load and which are already connected.",
            input_schema={
                "type": "object",
                "properties": {},
            },
        )

    def is_concurrency_safe(self, tool_input: dict[str, Any]) -> bool:
        return True

    async def execute(self, tool_input: dict[str, Any]) -> ToolResult:
        available_servers = self._mcp_manager.get_available_servers()

        if not available_servers:
            return ToolResult(
                content="No MCP servers configured. "
                "Configure MCP servers in one of these locations:\n"
                "  - ~/.mcp.json (user-level)\n"
                "  - .mcp.json or mcp.json (project-level)\n"
                "  - .vscode/mcp.json (VS Code style)\n"
                "  - ~/.xbcli/settings.json (xbcli-specific)"
            )

        connected_names = set(self._mcp_manager.get_connected_servers())

        lines = ["Configured MCP servers:"]
        connected_count = 0
        available_count = 0

        for server in available_servers:
            is_connected = server.name in connected_names
            if is_connected:
                connected_count += 1
                status = "[CONNECTED - tools loaded]"
            else:
                available_count += 1
                status = "[AVAILABLE - not loaded]"

            lines.append(f"\n  {server.name} {status}")
            if server.transport == "stdio":
                cmd_parts = [server.command]
                if server.args:
                    cmd_parts.extend(server.args)
                lines.append(f"    Command: {' '.join(cmd_parts)}")
            else:
                lines.append(f"    {server.transport}: {server.url}")

            if server.cwd:
                lines.append(f"    Working directory: {server.cwd}")
            if server.env:
                env_keys = ", ".join(server.env.keys())
                lines.append(f"    Environment variables: {env_keys}")

        lines.append(f"\nSummary: {connected_count} connected, {available_count} available to load")

        if available_count > 0:
            lines.append(
                "\nUse McpLoadTools to load tools from available servers."
            )

        return ToolResult(content="\n".join(lines))
