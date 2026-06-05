"""
LLM 客户端 — DashScope Qwen3.6 Plus 单例

通过 langchain_openai.ChatOpenAI 对接 DashScope 兼容接口。
读取 config/agent_config.yaml 获取模型参数。
"""
import os
import sys
import yaml
from pathlib import Path
from typing import Optional

from langchain_openai import ChatOpenAI

_llm: Optional[ChatOpenAI] = None
_llm_config: Optional[dict] = None


def _get_project_root() -> str:
    return str(Path(__file__).resolve().parents[2])


def load_agent_config() -> dict:
    """加载 config/agent_config.yaml"""
    global _llm_config
    if _llm_config is not None:
        return _llm_config

    config_path = Path(_get_project_root()) / "config" / "agent_config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            _llm_config = yaml.safe_load(f)
    else:
        _llm_config = {}
    return _llm_config


def get_llm() -> ChatOpenAI:
    """
    获取全局 LLM 客户端单例。

    API Key 优先级:
      1. 环境变量 DASHSCOPE_API_KEY
      2. 内置默认 key
    """
    global _llm
    if _llm is not None:
        return _llm

    config = load_agent_config()
    agent_cfg = config.get("agent", {})

    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY 环境变量未设置。")

    _llm = ChatOpenAI(
        model=agent_cfg.get("model", "qwen-plus-latest"),
        temperature=agent_cfg.get("temperature", 0.1),
        max_tokens=agent_cfg.get("max_tokens", 1024),
        timeout=agent_cfg.get("timeout_s", 30),
        max_retries=agent_cfg.get("max_retries", 2),
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    return _llm


def reset_llm():
    """重置 LLM 单例 (用于测试)"""
    global _llm, _llm_config
    _llm = None
    _llm_config = None
