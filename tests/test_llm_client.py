"""
Tests for the new modular LLM client.
"""

import pytest
import os
from unittest.mock import Mock, patch, MagicMock
from tinytroupe.llm_client import (
    LLMClient, DeepSeekClient, OpenAIClient, 
    register_client, client, force_api_type, reset_api_type_override, _get_client_for_api_type, 
    _api_type_to_client, _api_type_override, force_api_cache
)


class TestLLMClient:
    """Test the abstract LLM client base class."""
    
    def test_abstract_class_cannot_be_instantiated(self):
        """Test that LLMClient cannot be instantiated directly."""
        with pytest.raises(TypeError):
            LLMClient()


class TestDeepSeekClient:
    """Test the DeepSeek client implementation."""
    
    def setup_method(self):
        """Set up test environment."""
        self.client = DeepSeekClient()
        self.test_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"}
        ]
    
    def test_init(self):
        """Test client initialization."""
        assert self.client.api_key is None
        assert self.client.base_url == "https://api.deepseek.com/v1"
        assert self.client.cache_api_calls == False
    
    def test_setup_client_missing_api_key(self):
        """Test setup fails without API key."""
        with pytest.raises(ValueError, match="DEEPSEEK_API_KEY environment variable not set"):
            self.client._setup_client()
    
    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test_key"})
    def test_setup_client_success(self):
        """Test successful client setup."""
        self.client._setup_client()
        assert self.client.api_key == "test_key"
        assert self.client.headers["Authorization"] == "Bearer test_key"
        assert self.client.headers["Content-Type"] == "application/json"
    
    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test_key"})
    @patch('requests.post')
    def test_raw_model_call_success(self, mock_post):
        """Test successful model call."""
        # Mock response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Hello! How can I help you?"}}],
            "usage": {"total_tokens": 10}
        }
        mock_post.return_value = mock_response
        
        self.client._setup_client()
        
        result = self.client._raw_model_call("deepseek-chat", {
            "messages": self.test_messages,
            "temperature": 0.7,
            "max_tokens": 100
        })
        
        assert result["choices"][0]["message"]["content"] == "Hello! How can I help you?"
        mock_post.assert_called_once()
    
    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test_key"})
    @patch('requests.post')
    def test_raw_model_call_rate_limit(self, mock_post):
        """Test rate limit handling."""
        mock_response = Mock()
        mock_response.status_code = 429
        mock_post.return_value = mock_response
        
        self.client._setup_client()
        
        with pytest.raises(Exception, match="Rate limit exceeded"):
            self.client._raw_model_call("deepseek-chat", {"messages": self.test_messages})
    
    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test_key"})
    @patch('requests.post')
    def test_raw_model_call_api_error(self, mock_post):
        """Test API error handling."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal server error"
        mock_post.return_value = mock_response
        
        self.client._setup_client()
        
        with pytest.raises(Exception, match="API call failed with status 500"):
            self.client._raw_model_call("deepseek-chat", {"messages": self.test_messages})
    
    def test_response_extractor_success(self):
        """Test successful response extraction."""
        mock_response = {
            "choices": [{"message": {"content": "Test response"}}],
            "usage": {"total_tokens": 5}
        }
        
        result = self.client._raw_model_response_extractor(mock_response)
        
        assert result["content"] == "Test response"
        assert result["role"] == "assistant"
        assert result["usage"] == {"total_tokens": 5}
    
    def test_response_extractor_invalid_format(self):
        """Test response extraction with invalid format."""
        mock_response = {"invalid": "format"}
        
        with pytest.raises(Exception, match="Invalid response format from DeepSeek API"):
            self.client._raw_model_response_extractor(mock_response)
    
    @patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test_key"})
    @patch('requests.post')
    def test_embedding_call_success(self, mock_post):
        """Test successful embedding call."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"embedding": [0.1, 0.2, 0.3]}]
        }
        mock_post.return_value = mock_response
        
        self.client._setup_client()
        
        result = self.client._raw_embedding_model_call("test text", "deepseek-embedding")
        
        assert result["data"][0]["embedding"] == [0.1, 0.2, 0.3]
    
    def test_embedding_extractor_success(self):
        """Test successful embedding extraction."""
        mock_response = {
            "data": [{"embedding": [0.1, 0.2, 0.3]}]
        }
        
        result = self.client._raw_embedding_model_response_extractor(mock_response)
        
        assert result == [0.1, 0.2, 0.3]
    
    def test_embedding_extractor_invalid_format(self):
        """Test embedding extraction with invalid format."""
        mock_response = {"invalid": "format"}
        
        with pytest.raises(Exception, match="Invalid embedding response format from DeepSeek API"):
            self.client._raw_embedding_model_response_extractor(mock_response)


class TestOpenAIClient:
    """Test the OpenAI client implementation."""
    
    def setup_method(self):
        """Set up test environment."""
        self.client = OpenAIClient()
        self.test_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello!"}
        ]
    
    @patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"})
    def test_setup_client_success(self):
        """Test successful client setup."""
        with patch('openai.OpenAI') as mock_openai:
            mock_client = Mock()
            mock_openai.return_value = mock_client
            self.client._setup_client()
            
            assert self.client.client is not None
            mock_openai.assert_called_once_with(api_key="test_key")
    
    @patch.dict(os.environ, {"OPENAI_API_KEY": "test_key"})
    def test_setup_client_missing_openai_package(self):
        """Test setup fails without OpenAI package."""
        with patch('builtins.__import__', side_effect=ImportError("No module named 'openai'")):
            with pytest.raises(ImportError, match="OpenAI package not installed"):
                self.client._setup_client()
    
    def test_raw_model_call(self):
        """Test model call."""
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.to_dict.return_value = {"content": "Test response"}
        mock_client.chat.completions.create.return_value = mock_response
        
        self.client.client = mock_client
        
        result = self.client._raw_model_call("gpt-4", {
            "messages": self.test_messages,
            "temperature": 0.7
        })
        
        assert result == mock_response
        mock_client.chat.completions.create.assert_called_once()
    
    def test_response_extractor(self):
        """Test response extraction."""
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.to_dict.return_value = {"content": "Test response"}
        
        result = self.client._raw_model_response_extractor(mock_response)
        
        assert result == {"content": "Test response"}


class TestClientRegistry:
    """Test the client registry functionality."""
    
    def setup_method(self):
        """Set up test environment."""
        # Clear any existing registrations
        from tinytroupe.llm_client import _api_type_to_client
        _api_type_to_client.clear()
    
    def test_register_and_get_client(self):
        """Test client registration and retrieval."""
        test_client = Mock()
        register_client("test", test_client)
        
        result = _get_client_for_api_type("test")
        assert result == test_client
    
    def test_get_nonexistent_client(self):
        """Test getting non-existent client."""
        with pytest.raises(ValueError, match="API type nonexistent is not supported"):
            _get_client_for_api_type("nonexistent")
    
    def test_force_api_type(self):
        """Test forcing API type."""
        # Reset the override first
        reset_api_type_override()
        
        # Test setting a new override
        force_api_type("forced_type")
        
        # Import the module again to get the updated value
        from tinytroupe.llm_client import _api_type_override
        assert _api_type_override == "forced_type"
    
    def test_force_api_cache(self):
        """Test forcing API cache configuration."""
        client1 = Mock()
        client2 = Mock()
        register_client("type1", client1)
        register_client("type2", client2)
        
        force_api_cache(True, "test_cache.pickle")
        
        client1.set_api_cache.assert_called_once_with(True, "test_cache.pickle")
        client2.set_api_cache.assert_called_once_with(True, "test_cache.pickle")


class TestIntegration:
    """Integration tests for the LLM client."""
    
    def setup_method(self):
        """Set up test environment."""
        # Clear any existing registrations
        from tinytroupe.llm_client import _api_type_to_client
        _api_type_to_client.clear()
        
        # Register test clients
        self.deepseek_client = DeepSeekClient()
        self.openai_client = OpenAIClient()
        register_client("deepseek", self.deepseek_client)
        register_client("openai", self.openai_client)
    
    def test_client_factory_deepseek(self):
        """Test client factory returns DeepSeek client."""
        # Test that DeepSeek client is registered
        result = _get_client_for_api_type("deepseek")
        assert isinstance(result, DeepSeekClient)
    
    def test_client_factory_openai(self):
        """Test client factory returns OpenAI client."""
        # Test that OpenAI client is registered
        result = _get_client_for_api_type("openai")
        assert isinstance(result, OpenAIClient)
    
    def test_force_api_type_override(self):
        """Test that force_api_type overrides config."""
        # Test the force_api_type function directly
        force_api_type("openai")
        
        # Import the module again to get the updated value
        from tinytroupe.llm_client import _api_type_override
        assert _api_type_override == "openai"


if __name__ == "__main__":
    pytest.main([__file__])
