"""Simple configuration loader using JSON files.

This module provides a singleton class for loading and accessing
hyperparameters from JSON configuration files organized in three layers:
L1 (entry/model interaction), L2 (business logic), and L3 (system/IO).

JSON is used instead of YAML for better compatibility without external dependencies.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional


class ConfigLoader:
    """Singleton configuration loader for hyperparameter management.
    
    Loads configuration from three JSON files (preferred) or YAML files (fallback):
    - config/l1_entry_config.json: API endpoints, model selection, authentication
    - config/l2_business_config.json: Conversation logic, compaction, error recovery
    - config/l3_system_config.json: File paths, logging, caching, system settings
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
        
        self._config_dir = Path("xb/config")
        self._l1_config: Dict[str, Any] = {}
        self._l2_config: Dict[str, Any] = {}
        self._l3_config: Dict[str, Any] = {}
        self._merged_config: Dict[str, Any] = {}
        
        self._load_configs()
        self._merge_configs()
        
        self._initialized = True
    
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
    
    def _load_config_file(self, base_name: str) -> Dict[str, Any]:
        """Load configuration file, preferring JSON over YAML."""
        json_path = self._config_dir / f"{base_name}.json"
        yaml_path = self._config_dir / f"{base_name}.yaml"
        
        # Try JSON first
        if json_path.exists():
            return self._load_json_file(json_path)
        
        # Fallback to YAML
        if yaml_path.exists():
            return self._load_yaml_file(yaml_path)
        
        # No config file found
        return {}
    
    def _load_configs(self) -> None:
        """Load configuration from files."""
        # Load L1 configuration
        self._l1_config = self._load_config_file("l1_entry_config")
        
        # Load L2 configuration
        self._l2_config = self._load_config_file("l2_business_config")
        
        # Load L3 configuration
        self._l3_config = self._load_config_file("l3_system_config")
    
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