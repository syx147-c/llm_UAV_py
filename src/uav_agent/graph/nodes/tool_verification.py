"""
Step 3: 工具验证节点

输入: 子任务序列
输出: 每个子任务的工具映射 + 参数合法性校验 → State.tool_results
"""
import json
from langchain_core.messages import SystemMessage, HumanMessage

from ..state import UAVAgentState
from ..utils import extract_json_block
from ...prompts.tool_verify_prompt import TOOL_VERIFICATION_PROMPT


async def tool_verification_node(state: UAVAgentState, llm) -> UAVAgentState:
    """
    验证每个子任务对应的工具是否可用、参数是否合法。

    关键验证规则:
      - 降落 (land) 只能出现在任务序列的最后一个
      - 航点必须通过 geo_fence_check
      - 高度 [2, 120]m, 速度 [0, 15]m/s
    """
    task_plan = state.get("task_plan", [])
    if not task_plan:
        return {"tool_results": []}

    prompt_input = json.dumps(task_plan, ensure_ascii=False, indent=2)

    response = await llm.ainvoke([
        SystemMessage(content=TOOL_VERIFICATION_PROMPT),
        HumanMessage(content=prompt_input)
    ])

    tool_results = json.loads(extract_json_block(response.content) or "[]")
    if not isinstance(tool_results, list):
        tool_results = [tool_results]

    # 硬编码补充校验: land 不能出现在非末尾位置
    land_indices = []
    for i, tr in enumerate(tool_results):
        if tr.get("tool") == "mavsdk_land":
            land_indices.append(i)

    for idx in land_indices:
        if idx < len(tool_results) - 1:
            tool_results[idx]["validation"] = "fail"
            tool_results[idx]["issue"] = "降落不能在任务序列中间, 任务必须连续飞行"

    return {"tool_results": tool_results}
