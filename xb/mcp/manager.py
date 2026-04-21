"""MCP Server Manager - lazy loading for MCP servers.

This module implements lazy loading for MCP servers:
1. Load MCP server configurations on startup (but don't connect)
2. Provide search functionality for MCP servers
3. Connect to MCP servers on-demand when needed
4. Track connected servers and their tools

This avoids loading all MCP tools upfront, saving context space.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from xb.tools.base import Tool, ToolRegistry

from .client import connect_mcp_server
from .config import McpServerConfig, load_mcp_configs

logger = logging.getLogger(__name__)


class McpServerManager:
    """Manages MCP servers with lazy loading support.

    This manager:
    1. Loads all MCP server configurations on initialization
    2. Does NOT connect to servers until explicitly requested
    3. Provides search functionality for available servers
    4. Connects to servers on-demand and registers their tools
    """

    def __init__(self, cwd: str, registry: ToolRegistry | None = None) -> None:
        """Initialize the MCP server manager.

        Args:
            cwd: Current working directory (for loading project-level configs)
            registry: Tool registry to register MCP tools when connected (optional, can be set later)
        """
        self._cwd = cwd
        self._registry = registry
        self._server_configs: dict[str, McpServerConfig] = {}
        self._connected_servers: dict[str, Any] = {}
        self._server_tools: dict[str, list[str]] = {}

    def load_configs(self) -> int:
        """Load all MCP server configurations (without connecting).

        Returns:
            Number of server configurations loaded
        """
        configs = load_mcp_configs(self._cwd)
        count = 0
        for config in configs:
            if config.name not in self._server_configs:
                self._server_configs[config.name] = config
                count += 1
                logger.info("Loaded MCP server config: %s (transport=%s)", config.name, config.transport)
        return count

    def get_available_servers(self) -> list[McpServerConfig]:
        """Get all available MCP server configurations.

        Returns:
            List of all loaded server configurations
        """
        return list(self._server_configs.values())

    def get_connected_servers(self) -> list[str]:
        """Get names of currently connected servers.

        Returns:
            List of server names that are currently connected
        """
        return list(self._connected_servers.keys())

    def get_server_config(self, server_name: str) -> McpServerConfig | None:
        """Get configuration for a specific server.

        Args:
            server_name: Name of the server

        Returns:
            Server config or None if not found
        """
        return self._server_configs.get(server_name)

    def is_connected(self, server_name: str) -> bool:
        """Check if a server is already connected.

        Args:
            server_name: Name of the server

        Returns:
            True if connected, False otherwise
        """
        return server_name in self._connected_servers

    async def connect_server(self, server_name: str) -> bool:
        """Connect to an MCP server and register its tools.

        Args:
            server_name: Name of the server to connect

        Returns:
            True if connected successfully, False otherwise
        """
        if server_name in self._connected_servers:
            logger.info("MCP server '%s' is already connected", server_name)
            return True

        config = self._server_configs.get(server_name)
        if config is None:
            logger.warning("MCP server '%s' not found in configurations", server_name)
            return False

        logger.info("Connecting to MCP server: %s", server_name)
        session = await connect_mcp_server(config, self._registry)

        if session is None:
            logger.warning("Failed to connect to MCP server: %s", server_name)
            return False

        self._connected_servers[server_name] = session
        logger.info("Successfully connected to MCP server: %s", server_name)
        return True

    async def connect_servers(self, server_names: list[str]) -> dict[str, bool]:
        """Connect to multiple MCP servers.

        Args:
            server_names: List of server names to connect

        Returns:
            Dictionary mapping server names to success status
        """
        results: dict[str, bool] = {}
        for name in server_names:
            results[name] = await self.connect_server(name)
        return results

    def search_servers(self, query: str) -> list[McpServerConfig]:
        """Search MCP servers by name, command, or description.

        Args:
            query: Search query

        Returns:
            List of matching server configurations, sorted by relevance
        """
        if not query:
            return list(self._server_configs.values())

        query_lower = query.lower()
        results: list[tuple[int, McpServerConfig]] = []

        for name, config in self._server_configs.items():
            score = 0
            name_lower = name.lower()

            if query_lower == name_lower:
                score += 100
            elif query_lower in name_lower:
                score += 50

            if config.command:
                command_lower = config.command.lower()
                if query_lower in command_lower:
                    score += 30

            if config.transport:
                transport_lower = config.transport.lower()
                if query_lower in transport_lower:
                    score += 10

            if score > 0:
                results.append((score, config))

        results.sort(key=lambda x: x[0], reverse=True)
        return [config for _, config in results]

    def disconnect_server(self, server_name: str) -> bool:
        """Disconnect from an MCP server.

        Note: This does NOT unregister tools from the registry.
        Tools that were registered will remain available.

        Args:
            server_name: Name of the server to disconnect

        Returns:
            True if disconnected, False if not connected
        """
        if server_name not in self._connected_servers:
            return False

        session = self._connected_servers.pop(server_name)
        try:
            if hasattr(session, "__aexit__"):
                asyncio.create_task(session.__aexit__(None, None, None))
            logger.info("Disconnected from MCP server: %s", server_name)
        except Exception as e:
            logger.warning("Error disconnecting MCP server '%s': %s", server_name, e)

        return True

    def get_all_tools(self) -> list[Tool]:
        """Get all registered MCP tools from connected servers.

        Returns:
            List of all MCP tools currently registered
        """
        from xb.mcp.client import MCP_TOOL_NAME_PREFIX

        mcp_tools: list[Tool] = []
        for tool in self._registry.list_tools():
            if tool.get_name().startswith(MCP_TOOL_NAME_PREFIX):
                mcp_tools.append(tool)
        return mcp_tools
