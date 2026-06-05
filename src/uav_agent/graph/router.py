"""
条件路由函数

LangGraph 使用条件边 (conditional edges) 控制流程分支。
每个 router 函数检查 State 中的特定字段，返回分支名。
"""
from .state import UAVAgentState


def safety_router(state: UAVAgentState) -> str:
    """
    安全检查路由

    Returns:
        "ok" → 继续执行意图提取
        "blocked" → 拒绝执行, 终止
    """
    if state.get("safety_ok", False):
        return "ok"
    return "blocked"


def verification_router(state: UAVAgentState) -> str:
    """
    工具验证路由

    Returns:
        "ok" → 验证通过, 进入指令生成
        "retry" → 验证失败, 返回任务分解重新规划
    """
    tool_results = state.get("tool_results", [])
    if not tool_results:
        return "ok"

    failures = [t for t in tool_results if t.get("validation") == "fail"]
    if failures:
        return "retry"
    return "ok"


def mission_router(state: UAVAgentState) -> str:
    """
    任务评估路由 —— 视觉闭环的决策点

    Returns:
        "all_done"  → 所有任务完成, 终止
        "next_task" → 当前任务完成, 推进到下一个任务
        "retry"     → 任务未完成, 重新规划/调整
    """
    status = state.get("mission_status", "all_done")
    if status == "all_done":
        return "all_done"
    elif status == "task_done":
        return "next_task"
    else:
        return "retry"
