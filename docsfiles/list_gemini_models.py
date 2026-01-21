#!/usr/bin/env python3
"""
列出可用的Gemini模型
"""
import os
from google import genai

GEMINI_API_KEY = "AIzaSyArLkUI4nXvEue30YmhM5bT_E3FvFNw9_Q"

client = genai.Client(api_key=GEMINI_API_KEY)

print("可用的Gemini模型:")
print("=" * 60)

try:
    for model in client.models.list():
        print(f"- {model.name}")
        if hasattr(model, 'display_name'):
            print(f"  显示名: {model.display_name}")
        if hasattr(model, 'supported_generation_methods'):
            print(f"  支持方法: {model.supported_generation_methods}")
        print()
except Exception as e:
    print(f"错误: {e}")
