"""Tests for McpServerManager.

Tests for the lazy loading MCP server manager.
"""

import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xb.mcp.config import McpServerConfig
from xb.tools.base import ToolRegistry


class TestMcpServerManager:
    """Tests for McpServerManager class."""

    def test_init(self):
        """Test initialization of McpServerManager."""
        from xb.mcp.manager import McpServerManager
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        
        assert manager._cwd == "/test/path"
        assert manager._registry == registry
        assert manager._server_configs == {}
        assert manager._connected_servers == {}
        assert manager._server_tools == {}

    def test_load_configs(self):
        """Test loading MCP server configurations."""
        from xb.mcp.manager import McpServerManager
        
        mock_configs = [
            McpServerConfig(name="filesystem", transport="stdio", command="npx"),
            McpServerConfig(name="git", transport="stdio", command="npx"),
        ]
        
        with patch("xb.mcp.manager.load_mcp_configs", return_value=mock_configs):
            registry = MagicMock(spec=ToolRegistry)
            manager = McpServerManager(cwd="/test/path", registry=registry)
            
            count = manager.load_configs()
            
            assert count == 2
            assert "filesystem" in manager._server_configs
            assert "git" in manager._server_configs
            assert manager._server_configs["filesystem"].name == "filesystem"

    def test_load_configs_duplicate_handling(self):
        """Test that duplicate configs are handled properly."""
        from xb.mcp.manager import McpServerManager
        
        config1 = McpServerConfig(name="filesystem", transport="stdio", command="npx")
        config2 = McpServerConfig(name="filesystem", transport="stdio", command="different")
        
        with patch("xb.mcp.manager.load_mcp_configs", return_value=[config1]):
            registry = MagicMock(spec=ToolRegistry)
            manager = McpServerManager(cwd="/test/path", registry=registry)
            
            count1 = manager.load_configs()
            assert count1 == 1
            
            with patch("xb.mcp.manager.load_mcp_configs", return_value=[config2]):
                count2 = manager.load_configs()
                assert count2 == 0
                assert manager._server_configs["filesystem"].command == "npx"

    def test_get_available_servers(self):
        """Test getting all available servers."""
        from xb.mcp.manager import McpServerManager
        
        mock_configs = [
            McpServerConfig(name="filesystem", transport="stdio", command="npx"),
            McpServerConfig(name="git", transport="stdio", command="npx"),
        ]
        
        with patch("xb.mcp.manager.load_mcp_configs", return_value=mock_configs):
            registry = MagicMock(spec=ToolRegistry)
            manager = McpServerManager(cwd="/test/path", registry=registry)
            manager.load_configs()
            
            servers = manager.get_available_servers()
            
            assert len(servers) == 2
            names = {s.name for s in servers}
            assert "filesystem" in names
            assert "git" in names

    def test_get_connected_servers(self):
        """Test getting connected servers."""
        from xb.mcp.manager import McpServerManager
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        
        assert manager.get_connected_servers() == []
        
        manager._connected_servers["filesystem"] = MagicMock()
        
        assert manager.get_connected_servers() == ["filesystem"]

    def test_get_server_config(self):
        """Test getting server config by name."""
        from xb.mcp.manager import McpServerManager
        
        mock_configs = [
            McpServerConfig(name="filesystem", transport="stdio", command="npx"),
        ]
        
        with patch("xb.mcp.manager.load_mcp_configs", return_value=mock_configs):
            registry = MagicMock(spec=ToolRegistry)
            manager = McpServerManager(cwd="/test/path", registry=registry)
            manager.load_configs()
            
            config = manager.get_server_config("filesystem")
            assert config is not None
            assert config.name == "filesystem"
            
            non_existent = manager.get_server_config("non-existent")
            assert non_existent is None

    def test_is_connected(self):
        """Test checking if a server is connected."""
        from xb.mcp.manager import McpServerManager
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        
        assert manager.is_connected("filesystem") is False
        
        manager._connected_servers["filesystem"] = MagicMock()
        
        assert manager.is_connected("filesystem") is True

    @pytest.mark.asyncio
    async def test_connect_server_already_connected(self):
        """Test connecting to a server that's already connected."""
        from xb.mcp.manager import McpServerManager
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        
        manager._connected_servers["filesystem"] = MagicMock()
        
        result = await manager.connect_server("filesystem")
        
        assert result is True

    @pytest.mark.asyncio
    async def test_connect_server_not_found(self):
        """Test connecting to a server that doesn't exist in configs."""
        from xb.mcp.manager import McpServerManager
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        
        result = await manager.connect_server("non-existent")
        
        assert result is False

    @pytest.mark.asyncio
    async def test_connect_server_success(self):
        """Test successfully connecting to a server."""
        from xb.mcp.manager import McpServerManager
        
        mock_config = McpServerConfig(name="filesystem", transport="stdio", command="npx")
        mock_session = MagicMock()
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        manager._server_configs["filesystem"] = mock_config
        
        with patch("xb.mcp.manager.connect_mcp_server", return_value=mock_session) as mock_connect:
            result = await manager.connect_server("filesystem")
            
            assert result is True
            assert "filesystem" in manager._connected_servers
            mock_connect.assert_called_once_with(mock_config, registry)

    @pytest.mark.asyncio
    async def test_connect_server_failure(self):
        """Test failing to connect to a server."""
        from xb.mcp.manager import McpServerManager
        
        mock_config = McpServerConfig(name="filesystem", transport="stdio", command="npx")
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        manager._server_configs["filesystem"] = mock_config
        
        with patch("xb.mcp.manager.connect_mcp_server", return_value=None):
            result = await manager.connect_server("filesystem")
            
            assert result is False
            assert "filesystem" not in manager._connected_servers

    @pytest.mark.asyncio
    async def test_connect_servers(self):
        """Test connecting to multiple servers."""
        from xb.mcp.manager import McpServerManager
        
        mock_config1 = McpServerConfig(name="filesystem", transport="stdio", command="npx")
        mock_config2 = McpServerConfig(name="git", transport="stdio", command="npx")
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        manager._server_configs["filesystem"] = mock_config1
        manager._server_configs["git"] = mock_config2
        
        with patch("xb.mcp.manager.connect_mcp_server") as mock_connect:
            mock_connect.side_effect = [MagicMock(), None]
            
            results = await manager.connect_servers(["filesystem", "git"])
            
            assert results == {"filesystem": True, "git": False}

    def test_search_servers_empty_query(self):
        """Test searching servers with empty query returns all."""
        from xb.mcp.manager import McpServerManager
        
        mock_configs = [
            McpServerConfig(name="filesystem", transport="stdio", command="npx"),
            McpServerConfig(name="git", transport="stdio", command="npx"),
        ]
        
        with patch("xb.mcp.manager.load_mcp_configs", return_value=mock_configs):
            registry = MagicMock(spec=ToolRegistry)
            manager = McpServerManager(cwd="/test/path", registry=registry)
            manager.load_configs()
            
            results = manager.search_servers("")
            
            assert len(results) == 2

    def test_search_servers_by_exact_name(self):
        """Test searching servers by exact name match."""
        from xb.mcp.manager import McpServerManager
        
        mock_configs = [
            McpServerConfig(name="filesystem", transport="stdio", command="npx"),
            McpServerConfig(name="git", transport="stdio", command="npx"),
        ]
        
        with patch("xb.mcp.manager.load_mcp_configs", return_value=mock_configs):
            registry = MagicMock(spec=ToolRegistry)
            manager = McpServerManager(cwd="/test/path", registry=registry)
            manager.load_configs()
            
            results = manager.search_servers("filesystem")
            
            assert len(results) == 1
            assert results[0].name == "filesystem"

    def test_search_servers_by_partial_name(self):
        """Test searching servers by partial name match."""
        from xb.mcp.manager import McpServerManager
        
        mock_configs = [
            McpServerConfig(name="filesystem", transport="stdio", command="npx"),
            McpServerConfig(name="file-search", transport="stdio", command="npx"),
            McpServerConfig(name="git", transport="stdio", command="npx"),
        ]
        
        with patch("xb.mcp.manager.load_mcp_configs", return_value=mock_configs):
            registry = MagicMock(spec=ToolRegistry)
            manager = McpServerManager(cwd="/test/path", registry=registry)
            manager.load_configs()
            
            results = manager.search_servers("file")
            
            assert len(results) == 2
            names = {r.name for r in results}
            assert "filesystem" in names
            assert "file-search" in names

    def test_search_servers_by_command(self):
        """Test searching servers by command match."""
        from xb.mcp.manager import McpServerManager
        
        mock_configs = [
            McpServerConfig(name="filesystem", transport="stdio", command="npx"),
            McpServerConfig(name="python-server", transport="stdio", command="python"),
            McpServerConfig(name="git", transport="stdio", command="npx"),
        ]
        
        with patch("xb.mcp.manager.load_mcp_configs", return_value=mock_configs):
            registry = MagicMock(spec=ToolRegistry)
            manager = McpServerManager(cwd="/test/path", registry=registry)
            manager.load_configs()
            
            results = manager.search_servers("python")
            
            assert len(results) == 1
            assert results[0].name == "python-server"

    def test_search_servers_no_match(self):
        """Test searching servers with no matching results."""
        from xb.mcp.manager import McpServerManager
        
        mock_configs = [
            McpServerConfig(name="filesystem", transport="stdio", command="npx"),
            McpServerConfig(name="git", transport="stdio", command="npx"),
        ]
        
        with patch("xb.mcp.manager.load_mcp_configs", return_value=mock_configs):
            registry = MagicMock(spec=ToolRegistry)
            manager = McpServerManager(cwd="/test/path", registry=registry)
            manager.load_configs()
            
            results = manager.search_servers("something-else")
            
            assert len(results) == 0

    def test_disconnect_server_not_connected(self):
        """Test disconnecting from a server that's not connected."""
        from xb.mcp.manager import McpServerManager
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        
        result = manager.disconnect_server("filesystem")
        
        assert result is False

    def test_disconnect_server_connected(self):
        """Test disconnecting from a connected server."""
        from xb.mcp.manager import McpServerManager
        
        registry = MagicMock(spec=ToolRegistry)
        manager = McpServerManager(cwd="/test/path", registry=registry)
        
        mock_session = MagicMock()
        manager._connected_servers["filesystem"] = mock_session
        
        result = manager.disconnect_server("filesystem")
        
        assert result is True
        assert "filesystem" not in manager._connected_servers

    def test_get_all_tools(self):
        """Test getting all registered MCP tools."""
        from xb.mcp.manager import McpServerManager
        from xb.mcp.client import MCP_TOOL_NAME_PREFIX
        
        mock_tool1 = MagicMock()
        mock_tool1.get_name.return_value = f"{MCP_TOOL_NAME_PREFIX}filesystem_read"
        
        mock_tool2 = MagicMock()
        mock_tool2.get_name.return_value = f"{MCP_TOOL_NAME_PREFIX}filesystem_write"
        
        mock_tool3 = MagicMock()
        mock_tool3.get_name.return_value = "normal_tool"
        
        registry = MagicMock(spec=ToolRegistry)
        registry.list_tools.return_value = [mock_tool1, mock_tool2, mock_tool3]
        
        manager = McpServerManager(cwd="/test/path", registry=registry)
        
        tools = manager.get_all_tools()
        
        assert len(tools) == 2
        names = {t.get_name() for t in tools}
        assert f"{MCP_TOOL_NAME_PREFIX}filesystem_read" in names
        assert f"{MCP_TOOL_NAME_PREFIX}filesystem_write" in names
