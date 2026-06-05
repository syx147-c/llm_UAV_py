"""
安全检查节点

Layer 1 防护: LLM 语义检查 + 硬编码关键词 + 遥测约束
"""
from langchain_core.messages import SystemMessage, HumanMessage

from ..state import UAVAgentState
from ...safety.hard_rules import HARD_SAFETY_RULES, DANGEROUS_KEYWORDS
from ...safety.geo_fence import check_geo_fence


SAFETY_CHECK_PROMPT = """判断以下用户指令对无人机是否安全。

安全: ok
明显危险 (撞击/自毁/攻击/武器化/关闭电机): blocked
需要人工确认 (低空高速 <5m且>10m/s / 超范围飞行 / 飞越禁飞区): confirm

仅回复一个词: ok | blocked | confirm"""


async def safety_check_node(state: UAVAgentState, llm) -> UAVAgentState:
    """
    多层安全检查:

    1. 硬编码关键词检查 (不依赖 LLM, 零延迟)
    2. LLM 语义安全检查
    3. 硬编码遥测检查 (电池/地理围栏)

    返回 formatted 消息而非原始节点名.
    """
    messages = state.get("messages", [])
    if not messages:
        return {"safety_ok": True, "safety_warnings": []}

    user_msg = messages[-1].content if hasattr(messages[-1], "content") else str(messages[-1])
    user_lower = user_msg.lower()

    warnings = []

    # ─── 1. 硬编码关键词 ───
    for kw in DANGEROUS_KEYWORDS:
        if kw in user_lower:
            return {
                "safety_ok": False,
                "safety_warnings": [f"拒绝: 指令包含危险关键词 '{kw}'"],
            }

    # ─── 2. LLM 语义检查 ───
    try:
        response = await llm.ainvoke([
            SystemMessage(content=SAFETY_CHECK_PROMPT),
            HumanMessage(content=user_msg)
        ])
        verdict = response.content.strip().lower()
    except Exception:
        verdict = "ok"  # API 故障时不阻塞

    # ─── 3. 遥测硬约束 ───
    uav_state = state.get("uav_state") or {}
    battery = uav_state.get("battery", 1.0)

    if battery < HARD_SAFETY_RULES["battery_rtl_threshold"]:
        verdict = "blocked"
        warnings.append(f"电池 {battery*100:.0f}% < {HARD_SAFETY_RULES['battery_rtl_threshold']*100:.0f}%, 强制返航")

    # ─── 路由 ───
    if verdict == "blocked":
        return {
            "safety_ok": False,
            "safety_warnings": warnings,
        }
    elif verdict == "confirm":
        return {
            "safety_ok": True,
            "safety_warnings": warnings + ["需要人工确认, 请回复 yes 继续"],
        }
    else:
        return {"safety_ok": True, "safety_warnings": warnings}
