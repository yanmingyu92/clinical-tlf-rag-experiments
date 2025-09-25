#!/usr/bin/env python3
"""
Multi-LLM Client for Cross-Provider Experiments
"""

import json
import logging
import os
import time
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass

# Import LLM clients
import openai
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False
    anthropic = None

logger = logging.getLogger(__name__)

@dataclass
class LLMResponse:
    """Standardized LLM response format"""
    content: str
    usage: Dict[str, int]
    model: str
    provider: str
    success: bool
    error_message: Optional[str] = None

class MultiLLMClient:
    """Unified client for multiple LLM providers"""
    
    def __init__(self, config: Union[str, Dict[str, Any]] = "config/llm_configs.json"):
        """Initialize multi-LLM client"""
        if isinstance(config, dict):
            self.config = config
        else:
            self.config = self._load_config(config)
        self.clients = {}
        self._init_clients()
        
        logger.info(f"Multi-LLM client initialized with providers: {list(self.clients.keys())}")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load LLM configuration"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return {}
    
    def _init_clients(self):
        """Initialize all available LLM clients"""
        providers = self.config.get("llm_providers", {})
        
        for provider_name, provider_config in providers.items():
            if not provider_config.get("enabled", False):
                continue
                
            try:
                if provider_name == "deepseek":
                    self._init_deepseek_client(provider_config)
                elif provider_name == "openai":
                    self._init_openai_client(provider_config)
                elif provider_name == "anthropic":
                    self._init_anthropic_client(provider_config)
                    
            except Exception as e:
                logger.error(f"Failed to initialize {provider_name}: {e}")
    
    def _init_deepseek_client(self, config: Dict[str, Any]):
        """Initialize DeepSeek client (OpenAI-compatible)"""
        # Try direct API key first, then environment variable
        api_key = config.get("api_key")
        if not api_key or api_key == "PUT_YOUR_DEEPSEEK_API_KEY_HERE":
            api_key_env = config.get("api_key_env", "DEEPSEEK_API_KEY")
            api_key = os.getenv(api_key_env)

        if not api_key:
            logger.warning(f"DeepSeek API key not found in config or {config.get('api_key_env', 'DEEPSEEK_API_KEY')}")
            return
        
        client = openai.OpenAI(
            api_key=api_key,
            base_url=config["base_url"]
        )
        self.clients["deepseek"] = {
            "client": client,
            "config": config,
            "type": "openai_compatible"
        }
        logger.info("DeepSeek client initialized")
    
    def _init_openai_client(self, config: Dict[str, Any]):
        """Initialize OpenAI client"""
        # Try direct API key first, then environment variable
        api_key = config.get("api_key")
        if not api_key:
            api_key_env = config.get("api_key_env", "OPENAI_API_KEY")
            api_key = os.getenv(api_key_env)

        if not api_key:
            logger.warning(f"OpenAI API key not found in config or {config.get('api_key_env', 'OPENAI_API_KEY')}")
            return
        
        client = openai.OpenAI(api_key=api_key)
        self.clients["openai"] = {
            "client": client,
            "config": config,
            "type": "openai"
        }
        logger.info("OpenAI client initialized")
    
    def _init_anthropic_client(self, config: Dict[str, Any]):
        """Initialize Anthropic client"""
        if not ANTHROPIC_AVAILABLE:
            logger.warning("Anthropic library not available")
            return

        # Try direct API key first, then environment variable
        api_key = config.get("api_key")
        if not api_key:
            api_key_env = config.get("api_key_env", "ANTHROPIC_API_KEY")
            api_key = os.getenv(api_key_env)

        if not api_key:
            logger.warning(f"Anthropic API key not found in config or {config.get('api_key_env', 'ANTHROPIC_API_KEY')}")
            return
        
        client = anthropic.Anthropic(api_key=api_key)
        self.clients["anthropic"] = {
            "client": client,
            "config": config,
            "type": "anthropic"
        }
        logger.info("Anthropic client initialized")
    
    def generate_response(self, provider: str, prompt: str, **kwargs) -> LLMResponse:
        """Generate response from specified provider"""
        if provider not in self.clients:
            return LLMResponse(
                content="",
                usage={"prompt_tokens": 0, "completion_tokens": 0},
                model="",
                provider=provider,
                success=False,
                error_message=f"Provider {provider} not available"
            )
        
        client_info = self.clients[provider]
        client_type = client_info["type"]
        
        try:
            if client_type in ["openai_compatible", "openai"]:
                return self._generate_openai_response(provider, prompt, **kwargs)
            elif client_type == "anthropic":
                return self._generate_anthropic_response(provider, prompt, **kwargs)
            else:
                raise ValueError(f"Unknown client type: {client_type}")
                
        except Exception as e:
            logger.error(f"Error generating response from {provider}: {e}")
            return LLMResponse(
                content="",
                usage={"prompt_tokens": 0, "completion_tokens": 0},
                model="",
                provider=provider,
                success=False,
                error_message=str(e)
            )
    
    def _generate_openai_response(self, provider: str, prompt: str, **kwargs) -> LLMResponse:
        """Generate response using OpenAI-compatible API"""
        client_info = self.clients[provider]
        client = client_info["client"]
        config = client_info["config"]
        
        # Prepare parameters
        params = {
            "model": config["models"]["chat"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", config["parameters"]["temperature"]),
            "max_tokens": kwargs.get("max_tokens", config["parameters"]["max_tokens"]),
            "top_p": kwargs.get("top_p", config["parameters"]["top_p"])
        }
        
        # Make API call
        response = client.chat.completions.create(**params)
        
        return LLMResponse(
            content=response.choices[0].message.content,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens
            },
            model=response.model,
            provider=provider,
            success=True
        )
    
    def _generate_anthropic_response(self, provider: str, prompt: str, **kwargs) -> LLMResponse:
        """Generate response using Anthropic API"""
        client_info = self.clients[provider]
        client = client_info["client"]
        config = client_info["config"]
        
        # Prepare parameters
        params = {
            "model": config["models"]["chat"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": kwargs.get("temperature", config["parameters"]["temperature"]),
            "max_tokens": kwargs.get("max_tokens", config["parameters"]["max_tokens"]),
            "top_p": kwargs.get("top_p", config["parameters"]["top_p"])
        }
        
        # Make API call
        response = client.messages.create(**params)
        
        return LLMResponse(
            content=response.content[0].text,
            usage={
                "prompt_tokens": response.usage.input_tokens,
                "completion_tokens": response.usage.output_tokens
            },
            model=response.model,
            provider=provider,
            success=True
        )
    
    def get_available_providers(self) -> List[str]:
        """Get list of available providers"""
        return list(self.clients.keys())
    
    def is_provider_available(self, provider: str) -> bool:
        """Check if provider is available"""
        return provider in self.clients
    
    def get_provider_config(self, provider: str) -> Optional[Dict[str, Any]]:
        """Get configuration for specific provider"""
        if provider in self.clients:
            return self.clients[provider]["config"]
        return None
