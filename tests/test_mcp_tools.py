"""Tests for MCP-related tools.

Tests for ToolSearchTool with MCP integration, McpLoadToolsTool, and McpListServersTool.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xb.mcp.config import McpServerConfig
from xb.tools.base import ToolRegistry


class TestToolSearchToolWithMCP:
    """Tests for ToolSearchTool with MCP server manager integration."""

    def test_get_schema_with_mcp_manager(self):
        """Test that ToolSearchTool schema mentions MCP servers when manager is available."""
        from xb.tools.tool_search.tool_search_tool import ToolSearchTool
        
        registry = MagicMock(spec=ToolRegistry)
        mcp_manager = MagicMock()
        
        tool = ToolSearchTool(registry=registry, mcp_manager=mcp_manager)
        schema = tool.get_schema()
        
        assert "MCP" in schema.description
        assert "lazy-loadable" in schema.description.lower()

    def test_get_schema_without_mcp_manager(self):
        """Test that ToolSearchTool schema doesn't mention MCP when no manager."""
        from xb.tools.tool_search.tool_search_tool import ToolSearchTool
        
        registry = MagicMock(spec=ToolRegistry)
        
        tool = ToolSearchTool(registry=registry, mcp_manager=None)
        schema = tool.get_schema()
        
        assert "MCP" not in schema.description

    @pytest.mark.asyncio
    async def test_search_includes_mcp_servers(self):
        """Test that ToolSearchTool includes MCP servers in results."""
        from xb.tools.tool_search.tool_search_tool import ToolSearchTool
        
        mock_tool = MagicMock()
        mock_tool.get_schema.return_value = MagicMock(
            name="FileRead",
            description="Read a file from the filesystem"
        )
        mock_tool.get_name.return_value = "FileRead"
        
        registry = MagicMock(spec=ToolRegistry)
        registry.list_tools.return_value = [mock_tool]
        
        mock_server_config = McpServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem"]
        )
        
        mcp_manager = MagicMock()
        mcp_manager.search_servers.return_value = [mock_server_config]
        mcp_manager.is_connected.return_value = False
        mcp_manager.get_available_servers.return_value = [mock_server_config]
        
        tool = ToolSearchTool(registry=registry, mcp_manager=mcp_manager)
        
        result = await tool.execute({"query": "file"})
        
        assert "filesystem" in result.content.lower()
        assert "mcp" in result.content.lower()
        assert "FileRead" in result.content

    @pytest.mark.asyncio
    async def test_search_excludes_mcp_servers_when_disabled(self):
        """Test that MCP servers can be excluded from search."""
        from xb.tools.tool_search.tool_search_tool import ToolSearchTool
        
        mock_tool = MagicMock()
        mock_tool.get_schema.return_value = MagicMock(
            name="FileRead",
            description="Read a file from the filesystem"
        )
        mock_tool.get_name.return_value = "FileRead"
        
        registry = MagicMock(spec=ToolRegistry)
        registry.list_tools.return_value = [mock_tool]
        
        mock_server_config = McpServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx"
        )
        
        mcp_manager = MagicMock()
        mcp_manager.search_servers.return_value = [mock_server_config]
        mcp_manager.is_connected.return_value = False
        
        tool = ToolSearchTool(registry=registry, mcp_manager=mcp_manager)
        
        result = await tool.execute({"query": "file", "include_mcp_servers": False})
        
        assert "MCP:" not in result.content
        assert "filesystem" not in result.content.lower() or "fileread" in result.content.lower()

    @pytest.mark.asyncio
    async def test_search_shows_connected_status(self):
        """Test that search results show connected status for MCP servers."""
        from xb.tools.tool_search.tool_search_tool import ToolSearchTool
        
        registry = MagicMock(spec=ToolRegistry)
        registry.list_tools.return_value = []
        
        connected_server = McpServerConfig(
            name="connected-server",
            transport="stdio",
            command="npx"
        )
        available_server = McpServerConfig(
            name="available-server",
            transport="stdio",
            command="npx"
        )
        
        mcp_manager = MagicMock()
        mcp_manager.search_servers.return_value = [connected_server, available_server]
        mcp_manager.is_connected.side_effect = lambda name: name == "connected-server"
        mcp_manager.get_available_servers.return_value = [connected_server, available_server]
        
        tool = ToolSearchTool(registry=registry, mcp_manager=mcp_manager)
        
        result = await tool.execute({"query": "server"})
        
        assert "connected" in result.content.lower()
        assert "available" in result.content.lower()
        assert "not loaded" in result.content.lower()

    @pytest.mark.asyncio
    async def test_search_no_results_with_mcp_servers_available(self):
        """Test that search shows available MCP servers when no direct match."""
        from xb.tools.tool_search.tool_search_tool import ToolSearchTool
        
        registry = MagicMock(spec=ToolRegistry)
        registry.list_tools.return_value = []
        
        mock_server = McpServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx"
        )
        
        mcp_manager = MagicMock()
        mcp_manager.search_servers.return_value = []
        mcp_manager.get_available_servers.return_value = [mock_server]
        mcp_manager.is_connected.return_value = False
        
        tool = ToolSearchTool(registry=registry, mcp_manager=mcp_manager)
        
        result = await tool.execute({"query": "nonexistent"})
        
        assert "filesystem" in result.content
        assert "Available MCP servers" in result.content

    @pytest.mark.asyncio
    async def test_search_no_results_no_mcp_servers(self):
        """Test search when no tools and no MCP servers configured."""
        from xb.tools.tool_search.tool_search_tool import ToolSearchTool
        
        registry = MagicMock(spec=ToolRegistry)
        registry.list_tools.return_value = []
        
        mcp_manager = MagicMock()
        mcp_manager.search_servers.return_value = []
        mcp_manager.get_available_servers.return_value = []
        
        tool = ToolSearchTool(registry=registry, mcp_manager=mcp_manager)
        
        result = await tool.execute({"query": "nonexistent"})
        
        assert "No MCP servers configured" in result.content


class TestMcpListServersTool:
    """Tests for McpListServersTool."""

    def test_get_schema(self):
        """Test McpListServersTool schema."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpListServersTool
        
        mcp_manager = MagicMock()
        tool = McpListServersTool(mcp_manager=mcp_manager)
        
        schema = tool.get_schema()
        
        assert schema.name == "McpListServers"
        assert "MCP servers" in schema.description

    def test_is_concurrency_safe(self):
        """Test that McpListServersTool is concurrency safe."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpListServersTool
        
        mcp_manager = MagicMock()
        tool = McpListServersTool(mcp_manager=mcp_manager)
        
        assert tool.is_concurrency_safe({}) is True

    @pytest.mark.asyncio
    async def test_execute_no_servers(self):
        """Test listing servers when none are configured."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpListServersTool
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = []
        
        tool = McpListServersTool(mcp_manager=mcp_manager)
        result = await tool.execute({})
        
        assert "No MCP servers configured" in result.content
        assert ".mcp.json" in result.content

    @pytest.mark.asyncio
    async def test_execute_with_servers(self):
        """Test listing configured servers."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpListServersTool
        
        connected_server = McpServerConfig(
            name="connected-server",
            transport="stdio",
            command="npx",
            args=["-y", "server1"]
        )
        
        available_server = McpServerConfig(
            name="available-server",
            transport="http",
            url="http://localhost:3000"
        )
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = [connected_server, available_server]
        mcp_manager.get_connected_servers.return_value = ["connected-server"]
        
        tool = McpListServersTool(mcp_manager=mcp_manager)
        result = await tool.execute({})
        
        assert "connected-server" in result.content
        assert "available-server" in result.content
        assert "CONNECTED" in result.content
        assert "AVAILABLE" in result.content
        assert "npx" in result.content
        assert "http://localhost:3000" in result.content
        assert "McpLoadTools" in result.content


class TestMcpLoadToolsTool:
    """Tests for McpLoadToolsTool."""

    def test_get_schema(self):
        """Test McpLoadToolsTool schema."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        mock_server = McpServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx"
        )
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = [mock_server]
        
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        schema = tool.get_schema()
        
        assert schema.name == "McpLoadTools"
        assert "filesystem" in schema.description
        assert "server_name" in schema.input_schema["properties"]

    def test_get_schema_no_servers(self):
        """Test schema when no servers are configured."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = []
        
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        schema = tool.get_schema()
        
        assert schema.name == "McpLoadTools"

    def test_is_concurrency_safe(self):
        """Test that McpLoadToolsTool is NOT concurrency safe."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        mcp_manager = MagicMock()
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        
        assert tool.is_concurrency_safe({}) is False

    @pytest.mark.asyncio
    async def test_execute_missing_server_name(self):
        """Test executing without server_name."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        mcp_manager = MagicMock()
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        
        result = await tool.execute({})
        
        assert result.is_error is True
        assert "server_name" in result.content

    @pytest.mark.asyncio
    async def test_execute_invalid_server(self):
        """Test loading an invalid server."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        mock_server = McpServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx"
        )
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = [mock_server]
        
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        
        result = await tool.execute({"server_name": "nonexistent"})
        
        assert result.is_error is True
        assert "nonexistent" in result.content
        assert "filesystem" in result.content

    @pytest.mark.asyncio
    async def test_execute_success(self):
        """Test successfully loading a server."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        mock_server = McpServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx"
        )
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = [mock_server]
        mcp_manager.is_connected.return_value = False
        mcp_manager.connect_server = AsyncMock(return_value=True)
        
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        
        result = await tool.execute({"server_name": "filesystem"})
        
        assert result.is_error is False
        assert "filesystem" in result.content
        assert "Successfully connected" in result.content
        assert "ToolSearch" in result.content

    @pytest.mark.asyncio
    async def test_execute_already_connected(self):
        """Test loading a server that's already connected."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        mock_server = McpServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx"
        )
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = [mock_server]
        mcp_manager.is_connected.return_value = True
        
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        
        result = await tool.execute({"server_name": "filesystem"})
        
        assert result.is_error is False
        assert "Already connected" in result.content

    @pytest.mark.asyncio
    async def test_execute_failure(self):
        """Test failing to connect to a server."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        mock_server = McpServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx"
        )
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = [mock_server]
        mcp_manager.is_connected.return_value = False
        mcp_manager.connect_server = AsyncMock(return_value=False)
        
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        
        result = await tool.execute({"server_name": "filesystem"})
        
        assert result.is_error is False
        assert "FAILED" in result.content

    @pytest.mark.asyncio
    async def test_execute_multiple_servers(self):
        """Test loading multiple servers at once."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        server1 = McpServerConfig(name="filesystem", transport="stdio", command="npx")
        server2 = McpServerConfig(name="git", transport="stdio", command="npx")
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = [server1, server2]
        mcp_manager.is_connected.return_value = False
        mcp_manager.connect_server = AsyncMock(side_effect=[True, False])
        
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        
        result = await tool.execute({
            "server_name": "filesystem",
            "server_names": ["git"]
        })
        
        assert "filesystem" in result.content
        assert "git" in result.content
        assert "Successfully" in result.content
        assert "FAILED" in result.content
