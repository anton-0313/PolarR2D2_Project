#!/usr/bin/env python3
"""
测试Gemini API连接
"""
import os
import sys

# 设置API密钥
GEMINI_API_KEY = "AIzaSyArLkUI4nXvEue30YmhM5bT_E3FvFNw9_Q"

try:
    import google.generativeai as genai

    # 配置API
    genai.configure(api_key=GEMINI_API_KEY)

    # 创建模型
    model = genai.GenerativeModel('gemini-1.5-pro')

    # 测试问题
    question = "作为 Gemini 模型，你感知到的最大上下文窗口（Context Window）是多少？请用中文简短回答。"

    print("🤖 正在调用 Gemini 1.5 Pro...")
    print(f"问题: {question}\n")

    # 生成回答
    response = model.generate_content(question)

    print("=" * 60)
    print("Gemini 1.5 Pro 的回答:")
    print("=" * 60)
    print(response.text)
    print("\n" + "=" * 60)

    # 对比信息
    print("\n📊 上下文窗口对比:")
    print("-" * 60)
    print("Gemini 1.5 Pro:  1,000,000 - 2,000,000 tokens")
    print("Claude Sonnet 4.5:  200,000 tokens")
    print("比例: Gemini 是 Claude 的 5-10倍")
    print("-" * 60)

except ImportError:
    print("❌ 错误: 未安装 google-generativeai 包")
    print("请运行: pip install google-generativeai")
    sys.exit(1)
except Exception as e:
    print(f"❌ 错误: {e}")
    sys.exit(1)
