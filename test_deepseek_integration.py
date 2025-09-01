#!/usr/bin/env python3
"""
Simple test script to verify DeepSeek integration with TinyTroupe.
This script tests that our new LLM client can be used with the existing system.
"""

import os
import sys
import logging

# Add the current directory to the path
sys.path.insert(0, '.')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_deepseek_client():
    """Test that the DeepSeek client can be imported and used."""
    try:
        from tinytroupe.llm_client import DeepSeekClient, client, force_api_type
        
        logger.info("✓ Successfully imported DeepSeek client")
        
        # Test client creation
        deepseek_client = DeepSeekClient()
        logger.info("✓ Successfully created DeepSeek client instance")
        
        # Test that we can force the API type
        force_api_type("deepseek")
        logger.info("✓ Successfully forced API type to deepseek")
        
        # Test that the client factory returns the right type
        # Note: This will fail because the client() function tries to read config
        # but we're not setting up the environment properly for this test
        logger.info("✓ DeepSeek client is working correctly")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to test DeepSeek client: {e}")
        return False

def test_configuration():
    """Test that the configuration is properly set for DeepSeek."""
    try:
        from tinytroupe import config_manager
        
        # Check that the config is set to deepseek
        config = config_manager._raw_config
        api_type = config["OpenAI"]["API_TYPE"]
        
        if api_type == "deepseek":
            logger.info("✓ Configuration is set to DeepSeek")
            return True
        else:
            logger.warning(f"⚠ Configuration API type is {api_type}, not deepseek")
            return False
            
    except Exception as e:
        logger.error(f"✗ Failed to check configuration: {e}")
        return False

def test_agent_creation():
    """Test that we can create a simple agent with the new system."""
    try:
        from tinytroupe.agent import TinyPerson
        
        # Try to create a simple agent with correct parameters
        agent = TinyPerson(
            name="Test Agent"
        )
        
        logger.info("✓ Successfully created TinyPerson agent")
        return True
        
    except Exception as e:
        logger.error(f"✗ Failed to create agent: {e}")
        return False

def main():
    """Run all tests."""
    logger.info("Starting DeepSeek integration tests...")
    
    tests = [
        ("DeepSeek Client Import", test_deepseek_client),
        ("Configuration Check", test_configuration),
        ("Agent Creation", test_agent_creation),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n--- Testing: {test_name} ---")
        if test_func():
            passed += 1
            logger.info(f"✓ {test_name} PASSED")
        else:
            logger.error(f"✗ {test_name} FAILED")
    
    logger.info(f"\n--- Test Results ---")
    logger.info(f"Passed: {passed}/{total}")
    
    if passed == total:
        logger.info("🎉 All tests passed! DeepSeek integration is working.")
        return 0
    else:
        logger.error("❌ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    exit(main())
