"""LLM Provider abstraction for multi-provider support.

This module provides a unified interface for different LLM APIs (Anthropic, OpenAI, etc.),
allowing the system to support multiple providers dynamically configured in l1_entry_config.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Protocol

from xb.utils.config_loader import config
from xb.utils.errors import ConfigError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from xb.core.events import QueryEvent

logger = logging.getLogger(__name__)


class LLMProvider(Protocol):
    """Protocol defining the interface for all LLM providers."""
    
    async def stream_response(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str,
        max_tokens: int,
        thinking: dict[str, Any] | None = None,
        **kwargs: Any
    ) -> AsyncIterator[QueryEvent]:
        """Stream a response from the LLM provider and yield QueryEvents."""
        ...


class AnthropicProvider:
    """Provider implementation for Anthropic and Anthropic-compatible APIs (like DashScope, DeepSeek)."""
    
    def __init__(self, api_key: str, base_url: str | None = None) -> None:
        import anthropic
        self._client = anthropic.AsyncAnthropic(api_key=api_key, base_url=base_url)

    async def stream_response(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str,
        max_tokens: int,
        thinking: dict[str, Any] | None = None,
        **kwargs: Any
    ) -> AsyncIterator[QueryEvent]:
        # Import dynamically to avoid circular dependencies if any
        from xb.api.xbcli import stream_response as claude_stream
        
        async for event in claude_stream(
            self._client,
            messages=messages,
            system=system,
            tools=tools,
            model=model,
            max_tokens=max_tokens,
            thinking=thinking,
            **kwargs
        ):
            yield event


class OpenAIProvider:
    """Provider implementation for OpenAI APIs (Placeholder for future implementation)."""
    
    def __init__(self, api_key: str, base_url: str | None = None) -> None:
        # Here you would initialize openai client.
        self.api_key = api_key
        self.base_url = base_url

    async def stream_response(
        self,
        *,
        messages: list[dict[str, Any]],
        system: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        model: str,
        max_tokens: int,
        thinking: dict[str, Any] | None = None,
        **kwargs: Any
    ) -> AsyncIterator[QueryEvent]:
        # Implement OpenAI streaming to QueryEvent translation
        raise NotImplementedError("OpenAI provider streaming is not yet fully implemented.")


def get_provider_for_model(model: str) -> LLMProvider:
    """Get the appropriate LLM provider for the given model dynamically based on configuration.
    
    Reads from config.get("l1.providers") to find which provider owns the model.
    """
    providers_config = config.get("l1.providers", {})
    
    # 查找模型所属的 provider 配置
    target_provider_name = None
    target_provider_config = None
    
    for name, p_config in providers_config.items():
        models = p_config.get("models", [])
        if model in models:
            target_provider_name = name
            target_provider_config = p_config
            break
            
    if not target_provider_config:
        # Fallback or error if model isn't mapped in any provider
        raise ConfigError(f"Model '{model}' is not configured in any provider in l1_entry_config.")
        
    # 读取环境变量中的 API Key
    api_key_env = target_provider_config.get("api_key_env")
    if not api_key_env:
        raise ConfigError(f"Provider '{target_provider_name}' is missing 'api_key_env' configuration.")
        
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise ConfigError(f"API key not found. Please set the {api_key_env} environment variable.")
        
    base_url = target_provider_config.get("base_url")
    provider_type = target_provider_config.get("type", "anthropic")
    
    if provider_type == "anthropic":
        return AnthropicProvider(api_key=api_key, base_url=base_url)
    elif provider_type == "openai":
        return OpenAIProvider(api_key=api_key, base_url=base_url)
    else:
        raise ConfigError(f"Unsupported provider type: {provider_type}")
