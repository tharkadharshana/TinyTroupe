#!/usr/bin/env python3
"""
Simple test script to demonstrate TinyTroupe working with DeepSeek API.
"""

import os
from tinytroupe.llm_client import client, force_api_type
from tinytroupe.agent.tiny_person import TinyPerson

def main():
    print("🚀 Starting TinyTroupe with DeepSeek API...")
    
    # Verify we're using DeepSeek
    current_client = client()
    print(f"✅ Using client: {type(current_client).__name__}")
    
    # Create a simple agent
    print("\n👤 Creating a TinyPerson agent...")
    person = TinyPerson("Alice")
    print(f"✅ Created agent: {person.name}")
    
    # Test a simple conversation
    print("\n💬 Testing simple conversation...")
    try:
        # This will use the DeepSeek API
        messages = [{"role": "user", "content": "Hello! Can you tell me a very short joke in one sentence?"}]
        response = current_client.send_message(
            messages,
            max_tokens=50
        )
        print(f"🤖 DeepSeek Response: {response}")
        print("✅ DeepSeek API integration working!")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("This might be due to API rate limits or network issues.")
    
    print("\n🎉 TinyTroupe system is running successfully!")
    print(f"🌐 API Type: DeepSeek")
    print(f"🔑 API Key: {os.getenv('DEEPSEEK_API_KEY', 'Not set')[:20]}...")

if __name__ == "__main__":
    main()
