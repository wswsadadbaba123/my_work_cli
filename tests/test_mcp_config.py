"""Test MCP configuration parsing.

Tests for MCP config.py module to ensure it supports standard MCP JSON format.
"""

import json
import tempfile
from pathlib import Path

import pytest

from xb.mcp.config import McpServerConfig, _parse_server_config, load_mcp_configs


class TestParseServerConfig:
    """Tests for _parse_server_config function."""

    def test_parse_stdio_with_explicit_type(self):
        """Test parsing stdio server with explicit type field."""
        raw = {
            "type": "stdio",
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem"],
        }
        
        config = _parse_server_config("filesystem", raw)
        
        assert config is not None
        assert config.name == "filesystem"
        assert config.transport == "stdio"
        assert config.command == "npx"
        assert config.args == ["-y", "@modelcontextprotocol/server-filesystem"]

    def test_parse_stdio_auto_detect(self):
        """Test parsing stdio server without explicit type (auto-detect).
        
        This is the standard MCP format used by Claude Desktop, VS Code, etc.
        """
        raw = {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem"],
        }
        
        config = _parse_server_config("filesystem", raw)
        
        assert config is not None
        assert config.name == "filesystem"
        assert config.transport == "stdio"
        assert config.command == "npx"

    def test_parse_http_with_explicit_type(self):
        """Test parsing HTTP server with explicit type field."""
        raw = {
            "type": "http",
            "url": "http://localhost:3000/sse",
        }
        
        config = _parse_server_config("remote-server", raw)
        
        assert config is not None
        assert config.name == "remote-server"
        assert config.transport == "http"
        assert config.url == "http://localhost:3000/sse"

    def test_parse_http_auto_detect(self):
        """Test parsing HTTP server without explicit type (auto-detect)."""
        raw = {
            "url": "http://localhost:3000/sse",
        }
        
        config = _parse_server_config("remote-server", raw)
        
        assert config is not None
        assert config.transport == "http"

    def test_parse_sse_type(self):
        """Test parsing SSE server type."""
        raw = {
            "type": "sse",
            "url": "http://localhost:3000/sse",
        }
        
        config = _parse_server_config("remote-server", raw)
        
        assert config is not None
        assert config.transport == "sse"

    def test_parse_with_cwd(self):
        """Test parsing server with cwd field."""
        raw = {
            "command": "python",
            "args": ["-m", "my_mcp_server"],
            "cwd": "/path/to/project",
        }
        
        config = _parse_server_config("my-server", raw)
        
        assert config is not None
        assert config.cwd == "/path/to/project"

    def test_parse_with_headers(self):
        """Test parsing server with headers field."""
        raw = {
            "url": "http://localhost:3000/sse",
            "headers": {"Authorization": "Bearer token123"},
        }
        
        config = _parse_server_config("remote-server", raw)
        
        assert config is not None
        assert config.headers == {"Authorization": "Bearer token123"}

    def test_parse_with_requestInit_headers(self):
        """Test parsing server with requestInit.headers (Tabnine/FastMCP style)."""
        raw = {
            "url": "http://localhost:3000/sse",
            "requestInit": {"headers": {"Authorization": "Bearer token123"}},
        }
        
        config = _parse_server_config("remote-server", raw)
        
        assert config is not None
        assert config.headers == {"Authorization": "Bearer token123"}

    def test_parse_enabled_false(self):
        """Test parsing disabled server (enabled: false)."""
        raw = {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem"],
            "enabled": False,
        }
        
        config = _parse_server_config("filesystem", raw)
        
        assert config is None

    def test_parse_enabled_true(self):
        """Test parsing server with enabled: true (should work normally)."""
        raw = {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-filesystem"],
            "enabled": True,
        }
        
        config = _parse_server_config("filesystem", raw)
        
        assert config is not None

    def test_parse_missing_command_and_url(self):
        """Test parsing server without command or url (should fail)."""
        raw = {
            "args": ["-y", "@modelcontextprotocol/server-filesystem"],
        }
        
        config = _parse_server_config("broken-server", raw)
        
        assert config is None

    def test_parse_stdio_missing_command(self):
        """Test parsing stdio server without command (should fail)."""
        raw = {
            "type": "stdio",
            "args": ["-y", "@modelcontextprotocol/server-filesystem"],
        }
        
        config = _parse_server_config("broken-server", raw)
        
        assert config is None

    def test_parse_http_missing_url(self):
        """Test parsing http server without url (should fail)."""
        raw = {
            "type": "http",
        }
        
        config = _parse_server_config("broken-server", raw)
        
        assert config is None

    def test_parse_unknown_type(self):
        """Test parsing server with unknown transport type (should fail)."""
        raw = {
            "type": "websocket",
            "command": "npx",
        }
        
        config = _parse_server_config("broken-server", raw)
        
        assert config is None

    def test_transport_alias(self):
        """Test that 'transport' field is also accepted (alias for 'type')."""
        raw = {
            "transport": "stdio",
            "command": "npx",
        }
        
        config = _parse_server_config("filesystem", raw)
        
        assert config is not None
        assert config.transport == "stdio"


class TestLoadMcpConfigs:
    """Tests for load_mcp_configs function."""

    def test_load_from_project_mcp_json(self):
        """Test loading from project-level .mcp.json file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mcp_json = temp_path / ".mcp.json"
            
            config_data = {
                "mcpServers": {
                    "filesystem": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-filesystem"],
                    },
                    "git": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-git"],
                    },
                }
            }
            
            mcp_json.write_text(json.dumps(config_data), encoding="utf-8")
            
            configs = load_mcp_configs(str(temp_path))
            
            assert len(configs) == 2
            
            names = {c.name for c in configs}
            assert "filesystem" in names
            assert "git" in names
            
            filesystem = next(c for c in configs if c.name == "filesystem")
            assert filesystem.transport == "stdio"
            assert filesystem.command == "npx"

    def test_load_from_vscode_mcp_json(self):
        """Test loading from VS Code style .vscode/mcp.json file."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            vscode_dir = temp_path / ".vscode"
            vscode_dir.mkdir()
            
            mcp_json = vscode_dir / "mcp.json"
            
            config_data = {
                "servers": {
                    "filesystem": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-filesystem"],
                    },
                }
            }
            
            mcp_json.write_text(json.dumps(config_data), encoding="utf-8")
            
            configs = load_mcp_configs(str(temp_path))
            
            assert len(configs) == 1
            assert configs[0].name == "filesystem"

    def test_load_multiple_sources_no_duplicates(self):
        """Test that later configs don't override earlier ones (no duplicates)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            project_mcp = temp_path / ".mcp.json"
            project_data = {
                "mcpServers": {
                    "filesystem": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-filesystem"],
                    },
                }
            }
            project_mcp.write_text(json.dumps(project_data), encoding="utf-8")
            
            alt_mcp = temp_path / "mcp.json"
            alt_data = {
                "mcpServers": {
                    "filesystem": {
                        "command": "different-command",
                    },
                    "git": {
                        "command": "npx",
                        "args": ["-y", "@modelcontextprotocol/server-git"],
                    },
                }
            }
            alt_mcp.write_text(json.dumps(alt_data), encoding="utf-8")
            
            configs = load_mcp_configs(str(temp_path))
            
            assert len(configs) == 2
            
            filesystem = next(c for c in configs if c.name == "filesystem")
            assert filesystem.command == "npx"

    def test_empty_config(self):
        """Test loading from empty directory (no config files)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            configs = load_mcp_configs(temp_dir)
            assert len(configs) == 0

    def test_invalid_json(self):
        """Test loading from invalid JSON file (should not crash)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mcp_json = temp_path / ".mcp.json"
            mcp_json.write_text("not valid json{", encoding="utf-8")
            
            configs = load_mcp_configs(str(temp_path))
            assert len(configs) == 0

    def test_mcp_servers_not_dict(self):
        """Test loading from config where mcpServers is not a dict."""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            mcp_json = temp_path / ".mcp.json"
            
            config_data = {
                "mcpServers": "not a dict",
            }
            
            mcp_json.write_text(json.dumps(config_data), encoding="utf-8")
            
            configs = load_mcp_configs(str(temp_path))
            assert len(configs) == 0


class TestMcpServerConfigDataclass:
    """Tests for McpServerConfig dataclass."""

    def test_default_values(self):
        """Test that dataclass has correct default values."""
        config = McpServerConfig(
            name="test",
            transport="stdio",
            command="npx",
        )
        
        assert config.args == []
        assert config.env == {}
        assert config.url == ""
        assert config.cwd == ""
        assert config.headers == {}
        assert config.enabled is True

    def test_full_config(self):
        """Test creating a fully configured McpServerConfig."""
        config = McpServerConfig(
            name="my-server",
            transport="stdio",
            command="python",
            args=["-m", "my_module"],
            env={"MY_VAR": "value"},
            cwd="/path/to/cwd",
            headers={"X-Custom": "value"},
            enabled=True,
        )
        
        assert config.name == "my-server"
        assert config.transport == "stdio"
        assert config.command == "python"
        assert config.args == ["-m", "my_module"]
        assert config.env == {"MY_VAR": "value"}
        assert config.cwd == "/path/to/cwd"
        assert config.headers == {"X-Custom": "value"}
        assert config.enabled is True
