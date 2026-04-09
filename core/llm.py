from __future__ import annotations
import json
from openai import OpenAI

from config.settings import (
    LLM_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
)
from prompts.summary_prompt import SYSTEM_PROMPT
from utils.rule_summary import generate_rule_summary


def _call_openai_summary(eda_result: dict) -> str:
    client = OpenAI(api_key=OPENAI_API_KEY)

    user_prompt = f"""
下面是一个数据集的结构化 EDA 结果（JSON）：
{json.dumps(eda_result, ensure_ascii=False, indent=2)}

请严格按照要求输出。
"""

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )

    return response.choices[0].message.content.strip()


def _call_deepseek_summary(eda_result: dict) -> str:
    client = OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
    )

    user_prompt = f"""
下面是一个数据集的结构化 EDA 结果（JSON）：
{json.dumps(eda_result, ensure_ascii=False, indent=2)}

请严格按照要求输出。
"""

    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        stream=False,
    )

    return response.choices[0].message.content.strip()


def generate_ai_summary(eda_result: dict) -> str:
    """
    有配置模型时走 LLM，没有则走规则版摘要。
    支持 openai / deepseek / none
    """
    try:
        if LLM_PROVIDER == "openai" and OPENAI_API_KEY:
            return _call_openai_summary(eda_result)

        if LLM_PROVIDER == "deepseek" and DEEPSEEK_API_KEY:
            return _call_deepseek_summary(eda_result)

        return generate_rule_summary(eda_result)

    except Exception as e:
        return (
            "AI 摘要生成失败，已自动退回规则版摘要。\n\n"
            f"错误信息：{str(e)}\n\n"
            f"{generate_rule_summary(eda_result)}"
        )