#!/usr/bin/env python3
"""
测试Gemini API - 询问上下文窗口大小
"""
import os
from google import genai

GEMINI_API_KEY = "AIzaSyArLkUI4nXvEue30YmhM5bT_E3FvFNw9_Q"

client = genai.Client(api_key=GEMINI_API_KEY)

question = "作为 Gemini 模型，你感知到的最大上下文窗口（Context Window）是多少？请用中文简短回答，包括具体的token数量。"

print("🤖 正在调用 Gemini 2.5 Pro...")
print(f"问题: {question}\n")
print("=" * 60)

try:
    response = client.models.generate_content(
        model='gemini-2.5-pro',
        contents=question
    )

    print("Gemini 2.5 Pro 的回答:")
    print("=" * 60)
    print(response.text)
    print("=" * 60)

    # 对比信息
    print("\n📊 上下文窗口对比:")
    print("-" * 60)
    print("Gemini 2.5 Pro:      官方文档显示 1,000,000 - 2,000,000 tokens")
    print("Claude Sonnet 4.5:   200,000 tokens")
    print("比例:                Gemini 是 Claude 的 5-10倍")
    print("-" * 60)

    print("\n✅ Gemini API 测试成功!")
    print("您的API密钥工作正常,可以在PAL MCP中使用。")

except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()
