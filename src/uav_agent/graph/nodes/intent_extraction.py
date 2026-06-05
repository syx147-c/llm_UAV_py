"""
Step 1: 意图提取节点

输入: 用户自然语言
输出: 结构化意图 JSON → State.intent, State.intent_params, State.sub_intents
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage

from ..state import UAVAgentState
from ..utils import extract_json_block
from ...prompts.intent_prompt import INTENT_EXTRACTION_PROMPT


async def intent_extraction_node(state: UAVAgentState, llm) -> UAVAgentState:
    """
    从用户输入中提取结构化意图。

    处理流程:
      1. 获取用户最后一条消息
      2. 用 LLM 解析意图
      3. 提取 JSON → State 字段
    """
    messages = state.get("messages", [])
    if not messages:
        return {"intent": "unknown", "intent_params": {}}

    user_msg = messages[-1].content if hasattr(messages[-1], "content") else str(messages[-1])

    response = await llm.ainvoke([
        SystemMessage(content=INTENT_EXTRACTION_PROMPT),
        HumanMessage(content=user_msg)
    ])

    print(f"[Intent] LLM raw response: {response.content[:200]}")

    parsed = extract_json_block(response.content)
    try:
        intent_data = json.loads(parsed)
    except json.JSONDecodeError:
        return {
            "intent": "unknown",
            "intent_params": {"raw": user_msg},
            "sub_intents": []
        }

    # 容错: LLM 可能返回数组 [{...}] 而非对象 {...}
    if isinstance(intent_data, list):
        if len(intent_data) > 0:
            intent_data = intent_data[0]
        else:
            return {"intent": "unknown", "intent_params": {}, "sub_intents": []}

    return {
        "intent": intent_data.get("intent", "unknown"),
        "intent_params": intent_data.get("params", {}),
        "sub_intents": intent_data.get("sub_intents", []),
    }
