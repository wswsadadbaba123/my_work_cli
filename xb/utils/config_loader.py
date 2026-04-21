"""Simple configuration loader using JSON files.

This module provides a singleton class for loading and accessing
hyperparameters from JSON configuration files organized in three layers:
L1 (entry/model interaction), L2 (business logic), and L3 (system/IO).

JSON is used instead of YAML for better compatibility without external dependencies.

Configuration loading priority (highest to lowest):
1. Current working directory: ./.xbcli/config/ or ./config/
2. User home directory: ~/.xbcli/config/ or ~/.config/xbcli/
3. Installation package directory: xb/config/ (fallback)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


def _deep_merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge two configuration dictionaries.
    
    Override values take precedence over base values.
    For nested dictionaries, merge recursively.
    For lists, override replaces the base list entirely.
    """
    result = base.copy()
    
    for key, value in override.items():
        if key in result:
            if isinstance(result[key], dict) and isinstance(value, dict):
                # Recursively merge nested dictionaries
                result[key] = _deep_merge_configs(result[key], value)
            else:
                # For non-dict values (including lists), override replaces base
                result[key] = value
        else:
            # New key, add it
            result[key] = value
    
    return result


class ConfigLoader:
    """Singleton configuration loader for hyperparameter management.
    
    Loads configuration from three JSON files (preferred) or YAML files (fallback):
    - config/l1_entry_config.json: API endpoints, model selection, authentication
    - config/l2_business_config.json: Conversation logic, compaction, error recovery
    - config/l3_system_config.json: File paths, logging, caching, system settings
    
    Configuration is loaded from multiple locations with priority:
    1. Current working directory (highest priority)
    2. User home directory
    3. Installation package directory (lowest priority, fallback)
    """
    
    _instance: Optional[ConfigLoader] = None
    _initialized: bool = False
    
    def __new__(cls) -> ConfigLoader:
        """Ensure singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self) -> None:
        """Initialize configuration loader (only once)."""
        if self._initialized:
            return
        
        self._l1_config: Dict[str, Any] = {}
        self._l2_config: Dict[str, Any] = {}
        self._l3_config: Dict[str, Any] = {}
        self._merged_config: Dict[str, Any] = {}
        
        self._load_configs()
        self._merge_configs()
        
        self._initialized = True
    
    def _get_config_directories(self) -> list[Path]:
        """Get list of configuration directories in priority order (highest to lowest)."""
        dirs: list[Path] = []
        
        # Priority 1: Current working directory
        cwd = Path.cwd()
        dirs.append(cwd / ".xbcli" / "config")
        dirs.append(cwd / "config")
        
        # Priority 2: User home directory
        home = Path.home()
        dirs.append(home / ".xbcli" / "config")
        dirs.append(home / ".config" / "xbcli")
        
        # Priority 3: Installation package directory (fallback)
        # Use the directory of this file to find the package config
        package_dir = Path(__file__).parent.parent
        dirs.append(package_dir / "config")
        
        return dirs
    
    def _load_json_file(self, file_path: Path) -> Dict[str, Any]:
        """Load JSON configuration file."""
        if not file_path.exists():
            return {}
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f) or {}
        except Exception:
            # Silently fail and return empty config
            return {}
    
    def _load_yaml_file(self, file_path: Path) -> Dict[str, Any]:
        """Load YAML configuration file (fallback)."""
        if not file_path.exists():
            return {}
        
        try:
            # Try to import yaml
            import yaml
            with open(file_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except ImportError:
            # PyYAML not available
            return {}
        except Exception:
            # Silently fail and return empty config
            return {}
    
    def _load_config_file_from_dir(self, config_dir: Path, base_name: str) -> Dict[str, Any]:
        """Load configuration file from a specific directory, preferring JSON over YAML."""
        json_path = config_dir / f"{base_name}.json"
        yaml_path = config_dir / f"{base_name}.yaml"
        
        # Try JSON first
        if json_path.exists():
            return self._load_json_file(json_path)
        
        # Fallback to YAML
        if yaml_path.exists():
            return self._load_yaml_file(yaml_path)
        
        # No config file found
        return {}
    
    def _load_configs(self) -> None:
        """Load configuration from multiple directories with priority.
        
        Configuration is loaded from directories in priority order (highest to lowest):
        1. Current working directory
        2. User home directory
        3. Installation package directory (fallback)
        
        Higher priority configurations are deep-merged over lower priority ones.
        """
        config_dirs = self._get_config_directories()
        
        # Initialize with empty configs
        l1_configs: list[Dict[str, Any]] = []
        l2_configs: list[Dict[str, Any]] = []
        l3_configs: list[Dict[str, Any]] = []
        
        # Load configs from all directories (in priority order, highest to lowest)
        for config_dir in config_dirs:
            l1 = self._load_config_file_from_dir(config_dir, "l1_entry_config")
            l2 = self._load_config_file_from_dir(config_dir, "l2_business_config")
            l3 = self._load_config_file_from_dir(config_dir, "l3_system_config")
            
            if l1:
                l1_configs.append(l1)
            if l2:
                l2_configs.append(l2)
            if l3:
                l3_configs.append(l3)
        
        # Merge configurations (lowest priority first, so higher priority overrides)
        # Note: config_dirs are in highest-to-lowest order, but we need to merge lowest-to-highest
        # So we reverse the list and merge in that order
        
        # Merge L1 configs
        self._l1_config = {}
        for l1 in reversed(l1_configs):
            self._l1_config = _deep_merge_configs(self._l1_config, l1)
        
        # Merge L2 configs
        self._l2_config = {}
        for l2 in reversed(l2_configs):
            self._l2_config = _deep_merge_configs(self._l2_config, l2)
        
        # Merge L3 configs
        self._l3_config = {}
        for l3 in reversed(l3_configs):
            self._l3_config = _deep_merge_configs(self._l3_config, l3)
    
    def _merge_configs(self) -> None:
        """Merge all configuration layers into a single dictionary."""
        self._merged_config = {
            "l1": self._l1_config,
            "l2": self._l2_config,
            "l3": self._l3_config,
        }
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """Get configuration value by dot-separated path.
        
        Args:
            key_path: Dot-separated path like "l1.models.default" or "l2.compaction.auto_compact_buffer"
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key_path.split('.')
        current = self._merged_config
        
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        
        return current
    
    def get_l1(self, key_path: str = "", default: Any = None) -> Any:
        """Get L1 configuration value."""
        if not key_path:
            return self._l1_config
        
        keys = key_path.split('.')
        current = self._l1_config
        
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        
        return current
    
    def get_l2(self, key_path: str = "", default: Any = None) -> Any:
        """Get L2 configuration value."""
        if not key_path:
            return self._l2_config
        
        keys = key_path.split('.')
        current = self._l2_config
        
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        
        return current
    
    def get_l3(self, key_path: str = "", default: Any = None) -> Any:
        """Get L3 configuration value."""
        if not key_path:
            return self._l3_config
        
        keys = key_path.split('.')
        current = self._l3_config
        
        for key in keys:
            if isinstance(current, dict) and key in current:
                current = current[key]
            else:
                return default
        
        return current
    
    def reload(self) -> None:
        """Reload configuration from files."""
        self._load_configs()
        self._merge_configs()
    
    @property
    def config(self) -> Dict[str, Any]:
        """Get the entire merged configuration."""
        return self._merged_config
    
    @property
    def l1(self) -> Dict[str, Any]:
        """Get L1 configuration."""
        return self._l1_config
    
    @property
    def l2(self) -> Dict[str, Any]:
        """Get L2 configuration."""
        return self._l2_config
    
    @property
    def l3(self) -> Dict[str, Any]:
        """Get L3 configuration."""
        return self._l3_config


# Global singleton instance
config = ConfigLoader()


# Convenience functions for backward compatibility
def get_config() -> ConfigLoader:
    """Get the global configuration loader instance."""
    return config


def get_value(key_path: str, default: Any = None) -> Any:
    """Get configuration value by dot-separated path.
    
    Convenience function for direct access without instantiating ConfigLoader.
    """
    return config.get(key_path, default)