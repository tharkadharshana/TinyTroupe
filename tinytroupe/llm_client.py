"""
Modular LLM Client for TinyTroupe

This module provides a unified interface for different LLM providers (DeepSeek, OpenAI)
with proper error handling, logging, caching, and scalability features.
"""

import os
import time
import pickle
import logging
import requests
from typing import Union, List, Dict, Optional, Any
from abc import ABC, abstractmethod
import functools
from tinytroupe import utils, default, config_manager

logger = logging.getLogger("tinytroupe")

class LLMClient(ABC):
    """
    Abstract base class for LLM clients.
    Provides a unified interface for different LLM providers.
    """
    
    def __init__(self, cache_api_calls: bool = default["cache_api_calls"], 
                 cache_file_name: str = default["cache_file_name"]) -> None:
        """
        Initialize the LLM client.
        
        Args:
            cache_api_calls: Whether to cache API calls
            cache_file_name: Name of the cache file
        """
        logger.debug(f"Initializing {self.__class__.__name__}")
        self.set_api_cache(cache_api_calls, cache_file_name)
    
    def set_api_cache(self, cache_api_calls: bool, cache_file_name: str = default["cache_file_name"]) -> None:
        """
        Enable or disable API call caching.
        
        Args:
            cache_api_calls: Whether to cache API calls
            cache_file_name: Name of the cache file
        """
        self.cache_api_calls = cache_api_calls
        self.cache_file_name = cache_file_name
        if self.cache_api_calls:
            self.api_cache = self._load_cache()
    
    @abstractmethod
    def _setup_client(self) -> None:
        """Set up the client for the specific LLM provider."""
        pass
    
    @abstractmethod
    def _raw_model_call(self, model: str, chat_api_params: Dict[str, Any]) -> Any:
        """Make the actual API call to the LLM provider."""
        pass
    
    @abstractmethod
    def _raw_model_response_extractor(self, response: Any) -> Dict[str, Any]:
        """Extract the response from the API response."""
        pass
    
    @abstractmethod
    def _raw_embedding_model_call(self, text: str, model: str) -> Any:
        """Make the actual API call for embeddings."""
        pass
    
    @abstractmethod
    def _raw_embedding_model_response_extractor(self, response: Any) -> List[float]:
        """Extract the embedding from the API response."""
        pass
    
    def _count_tokens(self, messages: List[Dict[str, str]], model: str) -> Optional[int]:
        """
        Count tokens in messages. This is a simplified implementation.
        For production use, consider using the provider's tokenizer.
        
        Args:
            messages: List of message dictionaries
            model: Model name for token counting
            
        Returns:
            Approximate token count or None if not available
        """
        try:
            # Simple approximation: 1 token ≈ 4 characters for English text
            total_chars = sum(len(msg.get("content", "")) for msg in messages)
            return total_chars // 4
        except Exception as e:
            logger.error(f"Error counting tokens: {e}")
            return None
    
    def _save_cache(self) -> None:
        """Save the API cache to disk."""
        try:
            pickle.dump(self.api_cache, open(self.cache_file_name, "wb"))
        except Exception as e:
            logger.error(f"Error saving cache: {e}")
    
    def _load_cache(self) -> Dict[str, Any]:
        """Load the API cache from disk."""
        try:
            if os.path.exists(self.cache_file_name):
                return pickle.load(open(self.cache_file_name, "rb"))
        except Exception as e:
            logger.error(f"Error loading cache: {e}")
        return {}
    
    @config_manager.config_defaults(
        model="model",
        temperature="temperature",
        max_tokens="max_tokens",
        top_p="top_p",
        frequency_penalty="frequency_penalty",
        presence_penalty="presence_penalty",
        timeout="timeout",
        max_attempts="max_attempts",
        waiting_time="waiting_time",
        exponential_backoff_factor="exponential_backoff_factor",
        response_format=None,
        echo=None
    )
    def send_message(self,
                    current_messages: List[Dict[str, str]],
                    dedent_messages: bool = True,
                    model: Optional[str] = None,
                    temperature: Optional[float] = None,
                    max_tokens: Optional[int] = None,
                    top_p: Optional[float] = None,
                    frequency_penalty: Optional[float] = None,
                    presence_penalty: Optional[float] = None,
                    stop: List[str] = None,
                    timeout: Optional[int] = None,
                    max_attempts: Optional[int] = None,
                    waiting_time: Optional[int] = None,
                    exponential_backoff_factor: Optional[int] = None,
                    n: int = 1,
                    response_format: Optional[str] = None,
                    enable_pydantic_model_return: bool = False,
                    echo: bool = False) -> Optional[Dict[str, Any]]:
        """
        Send a message to the LLM API and return the response.
        
        Args:
            current_messages: List of message dictionaries
            dedent_messages: Whether to dedent messages
            model: Model to use
            temperature: Controls creativity (0.0-2.0)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            frequency_penalty: Frequency penalty
            presence_penalty: Presence penalty
            stop: Stop sequences
            timeout: Request timeout
            max_attempts: Maximum retry attempts
            waiting_time: Initial wait time between retries
            exponential_backoff_factor: Backoff multiplier
            n: Number of completions
            response_format: Response format
            enable_pydantic_model_return: Whether to return Pydantic models
            echo: Whether to echo input
            
        Returns:
            API response or None if failed
        """
        if stop is None:
            stop = []
            
        def aux_exponential_backoff():
            nonlocal waiting_time
            if waiting_time <= 0:
                waiting_time = 2
            logger.info(f"Request failed. Waiting {waiting_time} seconds between requests...")
            time.sleep(waiting_time)
            waiting_time = waiting_time * exponential_backoff_factor
        
        # Set up the client
        self._setup_client()
        
        # Dedent messages if needed
        if dedent_messages:
            for message in current_messages:
                if "content" in message:
                    message["content"] = utils.dedent(message["content"])
        
        # Prepare API parameters
        chat_api_params = {
            "model": model,
            "messages": current_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "frequency_penalty": frequency_penalty,
            "presence_penalty": presence_penalty,
            "stop": stop,
            "timeout": timeout,
            "stream": False,
            "n": n,
        }
        
        if response_format is not None:
            chat_api_params["response_format"] = response_format
        
        # Retry logic
        i = 0
        while i < max_attempts:
            try:
                i += 1
                
                try:
                    token_count = self._count_tokens(current_messages, model)
                    if token_count:
                        logger.debug(f"Sending messages to LLM API. Token count={token_count}.")
                    else:
                        logger.debug(f"Token count not available for model {model}.")
                except Exception:
                    logger.debug(f"Token count not implemented for model {model}.")
                
                start_time = time.monotonic()
                logger.debug(f"Calling model with client class {self.__class__.__name__}.")
                
                # Check cache or make API call
                cache_key = str((model, chat_api_params))
                if self.cache_api_calls and (cache_key in self.api_cache):
                    response = self.api_cache[cache_key]
                    logger.debug("Using cached response")
                else:
                    if waiting_time > 0:
                        logger.info(f"Waiting {waiting_time} seconds before next API request...")
                        time.sleep(waiting_time)
                    
                    response = self._raw_model_call(model, chat_api_params)
                    if self.cache_api_calls:
                        self.api_cache[cache_key] = response
                        self._save_cache()
                
                logger.debug(f"Got response from API: {response}")
                end_time = time.monotonic()
                logger.debug(f"Got response in {end_time - start_time:.2f} seconds after {i} attempts.")
                
                if enable_pydantic_model_return:
                    return utils.to_pydantic_or_sanitized_dict(
                        self._raw_model_response_extractor(response), 
                        model=response_format
                    )
                else:
                    return utils.sanitize_dict(self._raw_model_response_extractor(response))
                    
            except Exception as e:
                logger.error(f"[{i}] {type(e).__name__} Error: {e}")
                if i < max_attempts:
                    aux_exponential_backoff()
                else:
                    logger.error(f"Failed to get response after {max_attempts} attempts.")
                    return None
        
        return None
    
    def get_embedding(self, text: str, model: str = default["embedding_model"]) -> Optional[List[float]]:
        """
        Get embedding for the given text.
        
        Args:
            text: Text to embed
            model: Embedding model to use
            
        Returns:
            Embedding vector or None if failed
        """
        try:
            self._setup_client()
            response = self._raw_embedding_model_call(text, model)
            return self._raw_embedding_model_response_extractor(response)
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return None


class DeepSeekClient(LLMClient):
    """
    DeepSeek API client implementation.
    """
    
    def __init__(self, cache_api_calls: bool = default["cache_api_calls"], 
                 cache_file_name: str = default["cache_file_name"]) -> None:
        """Initialize DeepSeek client."""
        super().__init__(cache_api_calls, cache_file_name)
        self.api_key = None
        self.base_url = "https://api.deepseek.com/v1"
    
    def _setup_client(self) -> None:
        """Set up DeepSeek API client."""
        self.api_key = os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY environment variable not set")
        
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
    
    def _raw_model_call(self, model: str, chat_api_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make API call to DeepSeek.
        
        Args:
            model: Model to use
            chat_api_params: API parameters
            
        Returns:
            API response
        """
        # Clean up parameters for DeepSeek
        deepseek_params = {
            "model": model,
            "messages": chat_api_params["messages"],
            "temperature": chat_api_params.get("temperature", 0.7),
            "max_tokens": chat_api_params.get("max_tokens", 1000),
            "top_p": chat_api_params.get("top_p", 1.0),
            "frequency_penalty": chat_api_params.get("frequency_penalty", 0.0),
            "presence_penalty": chat_api_params.get("presence_penalty", 0.0),
            "stop": chat_api_params.get("stop", []),
            "stream": False,
            "n": chat_api_params.get("n", 1)
        }
        
        # Ensure top_p is valid for DeepSeek (must be > 0)
        if deepseek_params["top_p"] == 0:
            deepseek_params["top_p"] = 1.0
        
        # Remove None values
        deepseek_params = {k: v for k, v in deepseek_params.items() if v is not None}
        
        url = f"{self.base_url}/chat/completions"
        
        logger.debug(f"Calling DeepSeek API with parameters: {deepseek_params}")
        
        response = requests.post(
            url,
            headers=self.headers,
            json=deepseek_params,
            timeout=chat_api_params.get("timeout", 30)
        )
        
        if response.status_code == 429:
            raise Exception("Rate limit exceeded")
        elif response.status_code != 200:
            raise Exception(f"API call failed with status {response.status_code}: {response.text}")
        
        return response.json()
    
    def _raw_model_response_extractor(self, response: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract response from DeepSeek API response.
        
        Args:
            response: Raw API response
            
        Returns:
            Extracted message content
        """
        try:
            return {
                "content": response["choices"][0]["message"]["content"],
                "role": "assistant",
                "usage": response.get("usage", {})
            }
        except (KeyError, IndexError) as e:
            logger.error(f"Error extracting response: {e}")
            raise Exception("Invalid response format from DeepSeek API")
    
    def _raw_embedding_model_call(self, text: str, model: str) -> Dict[str, Any]:
        """
        Make embedding API call to DeepSeek.
        
        Args:
            text: Text to embed
            model: Embedding model
            
        Returns:
            API response
        """
        url = f"{self.base_url}/embeddings"
        
        embedding_params = {
            "input": [text],
            "model": model
        }
        
        response = requests.post(
            url,
            headers=self.headers,
            json=embedding_params,
            timeout=30
        )
        
        if response.status_code != 200:
            raise Exception(f"Embedding API call failed with status {response.status_code}: {response.text}")
        
        return response.json()
    
    def _raw_embedding_model_response_extractor(self, response: Dict[str, Any]) -> List[float]:
        """
        Extract embedding from DeepSeek API response.
        
        Args:
            response: Raw API response
            
        Returns:
            Embedding vector
        """
        try:
            return response["data"][0]["embedding"]
        except (KeyError, IndexError) as e:
            logger.error(f"Error extracting embedding: {e}")
            raise Exception("Invalid embedding response format from DeepSeek API")


class OpenAIClient(LLMClient):
    """
    OpenAI API client implementation (maintained for backward compatibility).
    """
    
    def __init__(self, cache_api_calls: bool = default["cache_api_calls"], 
                 cache_file_name: str = default["cache_file_name"]) -> None:
        """Initialize OpenAI client."""
        super().__init__(cache_api_calls, cache_file_name)
        self.client = None
    
    def _setup_client(self) -> None:
        """Set up OpenAI API client."""
        try:
            import openai
            from openai import OpenAI
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        except ImportError:
            raise ImportError("OpenAI package not installed. Install with: pip install openai")
        except Exception as e:
            raise Exception(f"Failed to initialize OpenAI client: {e}")
    
    def _raw_model_call(self, model: str, chat_api_params: Dict[str, Any]) -> Any:
        """Make API call to OpenAI."""
        # Clean up parameters for OpenAI
        openai_params = {k: v for k, v in chat_api_params.items() if v is not None}
        
        if "timeout" in openai_params:
            del openai_params["timeout"]
        
        return self.client.chat.completions.create(**openai_params)
    
    def _raw_model_response_extractor(self, response: Any) -> Dict[str, Any]:
        """Extract response from OpenAI API response."""
        return response.choices[0].message.to_dict()
    
    def _raw_embedding_model_call(self, text: str, model: str) -> Any:
        """Make embedding API call to OpenAI."""
        return self.client.embeddings.create(
            input=[text],
            model=model
        )
    
    def _raw_embedding_model_response_extractor(self, response: Any) -> List[float]:
        """Extract embedding from OpenAI API response."""
        return response.data[0].embedding


# Client registry and factory functions
_api_type_to_client = {}
_api_type_override = None

def register_client(api_type: str, client: LLMClient) -> None:
    """
    Register a client for the given API type.
    
    Args:
        api_type: API type identifier
        client: Client instance
    """
    _api_type_to_client[api_type] = client

def _get_client_for_api_type(api_type: str) -> LLMClient:
    """
    Get client for the given API type.
    
    Args:
        api_type: API type identifier
        
    Returns:
        Client instance
        
    Raises:
        ValueError: If API type not supported
    """
    try:
        return _api_type_to_client[api_type]
    except KeyError:
        raise ValueError(f"API type {api_type} is not supported. Please check the configuration.")

def client() -> LLMClient:
    """
    Get the configured client.
    
    Returns:
        Configured LLM client
    """
    from tinytroupe import utils
    config = utils.read_config_file()
    api_type = config["OpenAI"]["API_TYPE"] if _api_type_override is None else _api_type_override
    
    logger.debug(f"Using API type {api_type}.")
    return _get_client_for_api_type(api_type)

def force_api_type(api_type: str) -> None:
    """
    Force the use of a specific API type.
    
    Args:
        api_type: API type to force
    """
    global _api_type_override
    _api_type_override = api_type
    logger.debug(f"Forced API type to: {api_type}")

def reset_api_type_override() -> None:
    """
    Reset the API type override to None.
    Useful for testing.
    """
    global _api_type_override
    _api_type_override = None
    logger.debug("Reset API type override")

def force_api_cache(cache_api_calls: bool, cache_file_name: str = default["cache_file_name"]) -> None:
    """
    Force API cache configuration for all clients.
    
    Args:
        cache_api_calls: Whether to cache API calls
        cache_file_name: Cache file name
    """
    for client in _api_type_to_client.values():
        client.set_api_cache(cache_api_calls, cache_file_name)

# Register default clients
register_client("deepseek", DeepSeekClient())
register_client("openai", OpenAIClient())
