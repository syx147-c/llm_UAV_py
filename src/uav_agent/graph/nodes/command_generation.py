"""
Step 4: 指令生成节点 (支持视觉闭环)

输入: 验证通过的工具调用序列 + 任务计划 + 视觉状态
输出: 标准化 MAVSDK 指令 + 用户可见一句话回复 → State.final_commands

在视觉闭环中, 此节点可能被多次调用 (每个子任务一次, 或 retry 重试时)。
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from ..state import UAVAgentState
from ..utils import parse_agent_response
from ...prompts.command_gen_prompt import COMMAND_GENERATION_PROMPT


async def command_generation_node(state: UAVAgentState, llm) -> UAVAgentState:
    """
    为当前待执行的子任务生成标准化 MAVSDK JSON 指令序列。

    在闭环模式下, 会自动跳过已完成的任务,
    只为第一个未完成的任务生成指令。
    """
    tool_results = state.get("tool_results", [])
    task_plan = state.get("task_plan", [])
    completed_ids = state.get("completed_task_ids", []) or []
    uav_state = state.get("uav_state", {}) or {}
    vision_status = uav_state.get("vision_status", {}) or {}
    mission_eval = uav_state.get("mission_eval", {}) or {}
    safety_ok = state.get("safety_ok", True)

    # 找到第一个未完成的任务
    current_task = None
    for task in task_plan:
        if task.get("task_id") not in completed_ids:
            current_task = task
            break

    if current_task is None:
        return {
            "final_commands": [],
            "messages": [AIMessage(content="全部任务已完成")]
        }

    # 构建上下文 (包含视觉状态, 供视觉引导指令使用)
    context = {
        "current_task": current_task,
        "remaining_tasks": len([t for t in task_plan if t.get("task_id") not in completed_ids]),
        "uav_state": {
            "alt_m": uav_state.get("alt_m"),
            "lat": uav_state.get("lat"),
            "lon": uav_state.get("lon"),
            "mode": uav_state.get("mode"),
            "armed": uav_state.get("armed"),
            "battery": uav_state.get("battery"),
        },
        "vision_status": {
            "detection_count": vision_status.get("detection_count", 0),
            "target_found": vision_status.get("target_found", False),
            "target_color": vision_status.get("target_color"),
            "target_class": vision_status.get("target_class"),
            "target_depth_m": vision_status.get("target_depth_m"),
            "target_gps": vision_status.get("target_gps"),
            "target_offset_px": vision_status.get("target_offset_px"),
        },
        "last_eval": mission_eval.get("reason", ""),
        "safety_ok": safety_ok,
    }

    prompt_input = f"""
工具验证结果: {json.dumps(tool_results, ensure_ascii=False)}
当前任务+视觉上下文: {json.dumps(context, ensure_ascii=False, default=str)}

生成当前子任务的指令序列和给用户的一句话回复:
"""
    response = await llm.ainvoke([
        SystemMessage(content=COMMAND_GENERATION_PROMPT),
        HumanMessage(content=prompt_input)
    ])

    parsed = parse_agent_response(response.content)

    return {
        "final_commands": parsed["commands"],
        "messages": [AIMessage(content=parsed["user_message"])]
    }
