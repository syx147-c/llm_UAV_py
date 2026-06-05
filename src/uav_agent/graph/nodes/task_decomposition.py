"""
Step 2: 任务分解节点

输入: 意图 JSON
输出: 可执行子任务序列 → State.task_plan
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage

from ..state import UAVAgentState
from ..utils import extract_json_block
from ...prompts.task_decomp_prompt import TASK_DECOMPOSITION_PROMPT


async def task_decomposition_node(state: UAVAgentState, llm) -> UAVAgentState:
    """
    将意图展开为可执行的子任务序列。

    关键规则 (来自方案):
      - 飞行动作必须连续, 任务间不插入降落
      - 搜索任务默认 expanding_square 模式
      - 跟踪任务必须设置 track_distance_m
      - 每个航点包含合理高度值
    """
    intent = state.get("intent", "unknown")
    intent_params = state.get("intent_params", {})
    sub_intents = state.get("sub_intents", [])
    rag_context = state.get("rag_context", "")
    uav_state = state.get("uav_state", {})

    # 如果意图已被安全校验拒绝
    if intent == "blocked":
        return {"task_plan": []}

    # 如果意图与无人机无关
    if intent == "irrelevant":
        return {"task_plan": []}

    prompt_input = f"""
意图: {intent}
参数: {json.dumps(intent_params, ensure_ascii=False)}
子意图序列: {json.dumps(sub_intents, ensure_ascii=False)}
无人机当前状态: {json.dumps(uav_state, ensure_ascii=False)}
RAG 参考: {rag_context or "无"}

请输出子任务序列 (JSON 数组):
"""

    response = await llm.ainvoke([
        SystemMessage(content=TASK_DECOMPOSITION_PROMPT),
        HumanMessage(content=prompt_input)
    ])

    task_plan = json.loads(extract_json_block(response.content) or "[]")
    if not isinstance(task_plan, list):
        task_plan = [task_plan]

    # 为每个任务生成唯一 ID
    for i, task in enumerate(task_plan):
        if "task_id" not in task:
            task["task_id"] = f"task_{i+1:03d}"

    # 校验: position_over_target 前置必须有 search_pattern
    for i, task in enumerate(task_plan):
        if task.get("type") == "position_over_target":
            has_search = any(
                t.get("type") == "search_pattern" for t in task_plan[:i]
            )
            if not has_search:
                target_color = task.get("params", {}).get("target_color", "")
                target_desc = task.get("params", {}).get("target_desc", "")
                search_task = {
                    "task_id": f"task_search_{i+1:03d}",
                    "type": "search_pattern",
                    "params": {
                        "target_class": task.get("params", {}).get("target_class", ""),
                        "target_color": target_color,
                        "target_desc": target_desc,
                        "search_pattern": "expanding_square",
                        "altitude_m": task.get("params", {}).get("altitude_m", 20),
                    },
                    "preconditions": [],
                    "completion_criteria": f"视觉检测到{target_color}{target_desc}目标",
                    "estimated_duration_s": 30,
                    "priority": 1,
                }
                task_plan.insert(i, search_task)

    return {"task_plan": task_plan}
