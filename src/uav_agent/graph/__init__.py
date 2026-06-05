"""
LangGraph StateGraph — UAV Agent 图定义

完整的 ReAct 流水线 + 视觉闭环:
  rag_retrieve → safety_check → intent_extraction → task_decomposition
  → tool_verification → command_generation → execute_commands
  → telemetry_update → vision_feedback → mission_evaluator
       ↑                                    ↓ retry/next_task
       └────────────────────────────────────┘  (视觉闭环)
"""
from functools import partial

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from ..llm_client import get_llm
from .state import UAVAgentState
from .nodes.intent_extraction import intent_extraction_node
from .nodes.task_decomposition import task_decomposition_node
from .nodes.tool_verification import tool_verification_node
from .nodes.command_generation import command_generation_node
from .nodes.execute_commands import execute_commands_node
from .nodes.telemetry_update import telemetry_update_node
from .nodes.vision_feedback import vision_feedback_node
from .nodes.mission_evaluator import mission_evaluator_node
from .nodes.safety_check import safety_check_node
from .nodes.rag_retrieve import rag_retrieve_node
from .router import safety_router, verification_router, mission_router


def build_uav_agent_graph(enable_interrupt: bool = True):
    """
    构建 UAV Agent 图

    通过 functools.partial 将 LLM 客户端注入到各节点。
    可在测试时传入自定义 llm 实例覆盖。

    Args:
        enable_interrupt: 是否在 execute_commands 前暂停 (人工介入)
    """
    llm = get_llm()

    workflow = StateGraph(UAVAgentState)

    # ══════════════════════════════════════════
    # 添加所有节点 (LLM 通过 partial 注入)
    # ══════════════════════════════════════════
    workflow.add_node("rag_retrieve", rag_retrieve_node)
    workflow.add_node("safety_check", partial(safety_check_node, llm=llm))
    workflow.add_node("intent_extraction", partial(intent_extraction_node, llm=llm))
    workflow.add_node("task_decomposition", partial(task_decomposition_node, llm=llm))
    workflow.add_node("tool_verification", partial(tool_verification_node, llm=llm))
    workflow.add_node("command_generation", partial(command_generation_node, llm=llm))
    workflow.add_node("telemetry_update", telemetry_update_node)
    workflow.add_node("vision_feedback", vision_feedback_node)
    workflow.add_node("mission_evaluator", mission_evaluator_node)
    workflow.add_node("execute_commands", execute_commands_node)

    # ══════════════════════════════════════════
    # 编排边 (数据流 — 带视觉闭环)
    # ══════════════════════════════════════════
    workflow.set_entry_point("rag_retrieve")

    # RAG → 安全检查
    workflow.add_edge("rag_retrieve", "safety_check")

    # 安全路由: ok → 意图提取, blocked → END
    workflow.add_conditional_edges(
        "safety_check",
        safety_router,
        {"ok": "intent_extraction", "blocked": END}
    )

    # Step 1 → Step 2 → Step 3
    workflow.add_edge("intent_extraction", "task_decomposition")
    workflow.add_edge("task_decomposition", "tool_verification")

    # 工具验证路由: ok → 指令生成, retry → 重新任务分解
    workflow.add_conditional_edges(
        "tool_verification",
        verification_router,
        {"ok": "command_generation", "retry": "task_decomposition"}
    )

    # Step 4 → 执行 → 遥测 → 视觉 → 任务评估 (闭环)
    workflow.add_edge("command_generation", "execute_commands")
    workflow.add_edge("execute_commands", "telemetry_update")
    workflow.add_edge("telemetry_update", "vision_feedback")
    workflow.add_edge("vision_feedback", "mission_evaluator")

    # ★ 视觉闭环路由 ★
    #   all_done  → END         (全部任务完成)
    #   next_task → command_generation  (推进到下一个子任务)
    #   retry     → command_generation  (当前任务未完成, 重新生成指令执行 — 不复规划)
    workflow.add_conditional_edges(
        "mission_evaluator",
        mission_router,
        {
            "all_done": END,
            "next_task": "command_generation",
            "retry": "command_generation",
        }
    )

    # ══════════════════════════════════════════
    # 编译 (带记忆持久化)
    # ══════════════════════════════════════════
    checkpointer = MemorySaver()

    interrupt_list = ["execute_commands"] if enable_interrupt else []

    app = workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=interrupt_list
    )
    return app
