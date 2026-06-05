"""
UAVAgentState — LangGraph 状态定义

UAVAgentState 是整个 Agent 图的数据载体。
每个节点读取/修改此 State 中的字段。
"""
from typing import TypedDict, Annotated, Sequence, List, Optional
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class UAVAgentState(TypedDict):
    # ═══ 对话历史 ═══
    # LangGraph 原生消息列表, add_messages 自动追加而非覆盖
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # ═══ ReAct 四步流水线输出 ═══
    intent: Optional[str]                     # Step 1: 用户意图分类
    intent_params: Optional[dict]             # Step 1: 意图参数
    sub_intents: Optional[List[dict]]         # Step 1: 复合任务的子意图序列
    task_plan: Optional[List[dict]]           # Step 2: 子任务序列
    tool_results: Optional[List[dict]]        # Step 3: 工具校验结果
    final_commands: Optional[List[dict]]      # Step 4: MAVSDK 指令序列

    # ═══ 无人机实时状态 ═══
    # uav_state dict fields:
    #   lat, lon, alt_m, battery, mode, armed, connected
    #   vision_status:
    #     detection_count: int         -- 当前帧检测到的目标数
    #     tracking_state: str          -- "tracking" | "searching" | "N/A"
    #     depth_available: bool        -- 深度图是否可用
    #     target_found: bool           -- 是否发现匹配目标
    #     target_bbox: [x1,y1,x2,y2]   -- 目标边界框
    #     target_depth_m: float | None -- 目标深度(米)
    #     target_track_id: int | None  -- ByteTrack 跟踪ID
    #     target_confidence: float     -- 检测置信度
    #     target_color: str            -- HSV 颜色分类结果
    #     target_class: str            -- YOLO 类别名
    #     target_gps: {lat, lon, alt}  -- 投影后的大地坐标
    #     target_offset_px: {dx, dy}   -- 目标中心相对画面中心的像素偏移
    uav_state: Optional[dict]

    # ═══ 安全状态 ═══
    safety_ok: bool
    safety_warnings: Optional[List[str]]

    # ═══ 任务队列 ═══
    mission_queue: Optional[List[str]]        # 待执行任务 (自然语言)
    current_mission_done: bool                # 当前任务是否完成
    mission_status: Optional[str]             # "all_done"|"task_done"|"retry" (视觉闭环路由)
    completed_task_ids: Optional[List[str]]   # 已完成的任务ID列表
    retry_count: Optional[int]                # 当前任务重试次数 (防止无限循环)

    # ═══ RAG 检索上下文 ═══
    rag_context: Optional[str]
    rag_sources: Optional[List[str]]
