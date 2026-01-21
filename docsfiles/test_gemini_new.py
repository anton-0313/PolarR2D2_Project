#!/usr/bin/env python3
"""
测试Gemini API连接 (使用新的google.genai包)
"""
import os
import sys

# 设置API密钥
GEMINI_API_KEY = "AIzaSyArLkUI4nXvEue30YmhM5bT_E3FvFNw9_Q"
os.environ['GOOGLE_API_KEY'] = GEMINI_API_KEY

try:
    from google import genai
    from google.genai import types

    # 创建客户端
    client = genai.Client(api_key=GEMINI_API_KEY)

    # 测试问题
    question = "作为 Gemini 模型，你感知到的最大上下文窗口（Context Window）是多少？请用中文简短回答。"

    print("🤖 正在调用 Gemini 1.5 Pro...")
    print(f"问题: {question}\n")

    # 生成回答
    response = client.models.generate_content(
        model='gemini-1.5-pro',
        contents=question
    )

    print("=" * 60)
    print("Gemini 1.5 Pro 的回答:")
    print("=" * 60)
    print(response.text)
    print("\n" + "=" * 60)

    # 对比信息
    print("\n📊 上下文窗口对比:")
    print("-" * 60)
    print("Gemini 1.5 Pro:     1,000,000 - 2,000,000 tokens")
    print("Claude Sonnet 4.5:    200,000 tokens")
    print("比例: Gemini 是 Claude 的 5-10倍")
    print("-" * 60)

except ImportError as e:
    print(f"❌ 错误: 未安装 google-genai 包")
    print(f"详情: {e}")
    print("请运行: pip install google-genai")
    sys.exit(1)
except Exception as e:
    print(f"❌ 错误: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
