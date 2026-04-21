"""Tests for MCP-related tools.

Tests for ToolSearchTool with MCP integration and McpLoadToolsTool.

Key design principles (lazy loading):
1. McpListServersTool is NOT registered (it would expose all MCP servers)
2. McpLoadToolsTool schema does NOT list available MCP servers
3. ToolSearch is the ONLY way to discover MCP servers
4. Model must use ToolSearch first to find MCP servers, then McpLoadTools to load
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xb.mcp.config import McpServerConfig
from xb.tools.base import ToolRegistry


class TestToolSearchToolWithMCP:
    """Tests for ToolSearchTool with MCP server manager integration.
    
    ToolSearch is the ONLY way for the model to discover MCP servers.
    It should:
    - Search registered tools AND available MCP servers
    - Show MCP servers with format 'MCP:{server_name}'
    - NOT list all MCP servers when no match found (lazy loading principle)
    """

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
        """Test that ToolSearchTool includes MCP servers in results.
        
        This is the key mechanism for lazy loading:
        - Model searches for 'file'
        - ToolSearch returns both FileRead tool AND MCP:filesystem server
        - Model sees MCP:filesystem and can use McpLoadTools to load it
        """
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
        assert "MCP:filesystem" in result.content or "mcp:filesystem" in result.content.lower()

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
    async def test_search_no_results_does_not_expose_all_servers(self):
        """Test that search does NOT expose all MCP servers when no match found.
        
        This is CRITICAL for lazy loading:
        - If no match found, we should NOT list all MCP servers
        - This ensures MCP servers are only discovered through targeted search
        - Model must search with relevant terms to discover MCP servers
        """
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
        
        assert "filesystem" not in result.content
        assert "Available MCP servers" not in result.content
        assert "Tips" in result.content
        assert "broader search term" in result.content.lower()

    @pytest.mark.asyncio
    async def test_search_no_results_gives_helpful_tips(self):
        """Test that search gives helpful tips when no results found."""
        from xb.tools.tool_search.tool_search_tool import ToolSearchTool
        
        registry = MagicMock(spec=ToolRegistry)
        registry.list_tools.return_value = []
        
        mcp_manager = MagicMock()
        mcp_manager.search_servers.return_value = []
        mcp_manager.get_available_servers.return_value = []
        
        tool = ToolSearchTool(registry=registry, mcp_manager=mcp_manager)
        
        result = await tool.execute({"query": "nonexistent"})
        
        assert "Tips" in result.content
        assert "broader search term" in result.content.lower()
        assert "McpLoadTools" in result.content


class TestMcpLoadToolsTool:
    """Tests for McpLoadToolsTool.
    
    Key design principles:
    - Schema does NOT list available MCP servers (lazy loading)
    - Model must use ToolSearch first to discover server names
    - Only then use McpLoadTools to load the specific server
    """

    def test_get_schema_does_not_expose_servers(self):
        """Test that McpLoadToolsTool schema does NOT expose MCP server names.
        
        This is CRITICAL for lazy loading:
        - Schema should NOT list available MCP servers
        - Schema should instruct model to use ToolSearch first
        - This ensures MCP servers are only discovered through search
        """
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
        
        assert "filesystem" not in schema.description
        
        assert "ToolSearch" in schema.description
        assert "discover" in schema.description.lower()
        
        assert "enum" not in str(schema.input_schema.get("properties", {}).get("server_name", {}))

    def test_get_schema_emphasizes_lazy_loading_workflow(self):
        """Test that McpLoadToolsTool schema explains the lazy loading workflow."""
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        mcp_manager = MagicMock()
        mcp_manager.get_available_servers.return_value = []
        
        tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        schema = tool.get_schema()
        
        assert "lazy loading" in schema.description.lower()
        assert "ToolSearch" in schema.description
        assert "MUST" in schema.description
        assert "server_name" in schema.input_schema["properties"]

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


class TestLazyLoadingIntegration:
    """Integration tests for the complete lazy loading workflow.
    
    Expected workflow:
    1. Model needs some functionality (e.g., file system access)
    2. Model uses ToolSearch to search for relevant tools/servers
    3. ToolSearch returns both registered tools and matching MCP servers
    4. Model sees MCP:fileserver in results
    5. Model uses McpLoadTools(server_name="fileserver") to load it
    6. After loading, model can use ToolSearch again to discover new tools
    """

    @pytest.mark.asyncio
    async def test_complete_lazy_loading_workflow(self):
        """Test the complete lazy loading workflow."""
        from xb.tools.tool_search.tool_search_tool import ToolSearchTool
        from xb.tools.mcp_tool.mcp_load_tools_tool import McpLoadToolsTool
        
        registered_tool = MagicMock()
        registered_tool.get_schema.return_value = MagicMock(
            name="FileRead",
            description="Read a file from the filesystem"
        )
        registered_tool.get_name.return_value = "FileRead"
        
        registry = MagicMock(spec=ToolRegistry)
        registry.list_tools.return_value = [registered_tool]
        
        mcp_server = McpServerConfig(
            name="filesystem",
            transport="stdio",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem"]
        )
        
        mcp_manager = MagicMock()
        mcp_manager.search_servers.return_value = [mcp_server]
        mcp_manager.is_connected.return_value = False
        mcp_manager.get_available_servers.return_value = [mcp_server]
        mcp_manager.connect_server = AsyncMock(return_value=True)
        
        search_tool = ToolSearchTool(registry=registry, mcp_manager=mcp_manager)
        load_tool = McpLoadToolsTool(mcp_manager=mcp_manager)
        
        search_result = await search_tool.execute({"query": "file"})
        
        assert "FileRead" in search_result.content
        assert "MCP:filesystem" in search_result.content or "filesystem" in search_result.content.lower()
        
        load_result = await load_tool.execute({"server_name": "filesystem"})
        
        assert load_result.is_error is False
        assert "Successfully" in load_result.content
