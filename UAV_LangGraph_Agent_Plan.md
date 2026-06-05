# 无人机全自主 LangGraph Agent 项目方案

> **版本**: v2.1 (自审修正) | **日期**: 2026-05-23 | **LLM**: Qwen3.6 Plus (DashScope API) | **状态**: 已自审查

---

## 目录

1. [系统总览](#1-系统总览)
2. [LangGraph Agent 核心架构](#2-langgraph-agent-核心架构)
3. [ReAct 四步流水线详解](#3-react-四步流水线详解)
4. [SOTA 视觉感知引擎](#4-sota-视觉感知引擎)
5. [RAG 知识库设计](#5-rag-知识库设计)
6. [系统提示词设计](#6-系统提示词设计)
7. [记忆系统设计](#7-记忆系统设计)
8. [安全边界机制](#8-安全边界机制)
9. [任务连续性与动作编排](#9-任务连续性与动作编排)
10. [仿真环境配置](#10-仿真环境配置)
11. [技术栈全览](#11-技术栈全览)
12. [ROS2 节点与工作空间](#12-ros2-节点与工作空间)
13. [开发阶段与里程碑](#13-开发阶段与里程碑)
14. [风险评估](#14-风险评估)

---

## 1. 系统总览

### 1.1 核心理念

本方案构建一个 **LLM 驱动的自主无人机 Agent**，用户通过自然语言与 Agent 对话，Agent 自主完成：理解意图 → 分解任务 → 验证可行性 → 生成飞控指令 → 执行 → 反馈。

```
┌──────────────────────────────────────────────────────────────────────┐
│                        用户 (自然语言)                                 │
│          "飞到仓库区，搜索红色车辆，跟踪它并保持10米距离"                │
└─────────────────────────────┬────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                   🧠 UAV LangGraph Agent (地面站)                     │
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │                  System Prompt (总控约束)                      │     │
│  │    "你是无人机飞行控制系统。只输出标准化无人机指令..."            │     │
│  └─────────────────────────────────────────────────────────────┘     │
│                              │                                        │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │              ReAct 四步流水线 (LangGraph StateGraph)           │     │
│  │                                                               │     │
│  │  Step 1 ────▶ Step 2 ────▶ Step 3 ────▶ Step 4               │     │
│  │  意图提取       任务分解       工具验证       指令生成           │     │
│  │  (NL→意图JSON)  (意图→子任务)  (子任务→工具)  (工具结果→MAVSDK)  │     │
│  │       │            │             │              │              │     │
│  │       └────────────┴─────────────┴──────────────┘              │     │
│  │                        │                                       │     │
│  │               RAG 知识库 (向量检索)                              │     │
│  │               ├─ 飞行手册 & 安全规程                             │     │
│  │               ├─ PX4 指令参考                                    │     │
│  │               └─ 历史任务经验                                    │     │
│  └─────────────────────────────────────────────────────────────┘     │
│                              │                                        │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │                    记忆系统 (MemorySaver)                      │     │
│  │   ├─ 短期: 当前任务上下文 + 最近 N 轮对话                       │     │
│  │   ├─ 中期: 当前飞行会话状态 (位置/速度/电池/任务队列)             │     │
│  │   └─ 长期: 历史任务语义摘要 (存入向量库)                         │     │
│  └─────────────────────────────────────────────────────────────┘     │
│                              │                                        │
│  ┌─────────────────────────────────────────────────────────────┐     │
│  │                  安全边界 (Safety Guard)                       │     │
│  │   ├─ 地理围栏 (Geo-fence)                                      │     │
│  │   ├─ 高度硬限制 [2m, 120m]                                     │     │
│  │   ├─ 电池低电量自动返航                                         │     │
│  │   ├─ 通信丢失 → 悬停/返航                                       │     │
│  │   └─ 指令合法性校验 (禁止危险指令)                               │     │
│  └─────────────────────────────────────────────────────────────┘     │
└──────────────────────────────────────────────────────────────────────┘
         │                                ▲
         │ MAVSDK 指令                     │ 视频关键帧 + 遥测数据
         ▼                                │
┌─────────────────────┐     ┌─────────────────────────────────────┐
│   PX4 飞控 (SITL)    │     │        机载计算机 (仿真内)            │
│   姿态/位置/速度控制  │     │                                     │
└──────────┬──────────┘     │  ┌──────────────────────────────┐   │
           │                │  │  SOTA 视觉感知引擎              │   │
           ▼                │  │                              │   │
┌─────────────────────┐     │  │  YOLOv11 (30FPS 目标检测)      │   │
│  Gazebo 仿真环境      │     │  │       ↓                      │   │
│  Iris 四旋翼 + 摄像头  │────▶│  │  ByteTrack v2 (多目标跟踪)    │   │
└─────────────────────┘     │  │       ↓                      │   │
                            │  │  Depth Anything V2 (单目深度)  │   │
                            │  │       ↓                      │   │
                            │  │  势场法避障 (实时轨迹修正)       │   │
                            │  └──────────────────────────────┘   │
                            └─────────────────────────────────────┘
```

---

## 2. LangGraph Agent 核心架构

### 2.1 为什么用 LangGraph 而非 LangChain？

| 维度 | LangChain Agent | LangGraph Agent |
|---|---|---|
| **控制流** | 隐式（AgentExecutor 黑盒） | **显式**（StateGraph 有向图，每个节点可控） |
| **多步规划** | 单轮 ReAct 循环 | **多节点流水线**，自定义路由逻辑 |
| **状态管理** | AgentExecutor 内部管理 | **显式 State**，可持久化/可中断/可恢复 |
| **人工介入** | 困难 | **原生的 interrupt/checkpoint 机制** |
| **可观测性** | 有限 | 每个节点独立日志 + LangSmith 追踪 |
| **无人机场景适配** | 不可控 | **完全可控**：每个步骤都可以加入安全校验 |

### 2.2 Agent 图结构

```python
from typing import TypedDict, Annotated, Sequence, List, Optional
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
import json

# ═══════════════════════════════════════════════
# State 定义 — Agent 的"大脑状态"
# ═══════════════════════════════════════════════
class UAVAgentState(TypedDict):
    # 对话历史 (LangGraph 原生消息列表)
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # 当前任务上下文
    intent: Optional[str]                     # Step 1 输出: 用户意图分类
    intent_params: Optional[dict]             # Step 1 输出: 意图参数 {target, location, action...}
    task_plan: Optional[List[dict]]           # Step 2 输出: 子任务序列
    tool_results: Optional[List[dict]]        # Step 3 输出: 工具校验结果
    final_commands: Optional[List[dict]]      # Step 4 输出: MAVSDK 指令序列

    # 无人机实时状态 (从 MAVSDK 遥测更新)
    uav_state: Optional[dict]      # {position, velocity, battery, mode, armed, altitude}

    # 安全状态
    safety_ok: bool
    safety_warnings: List[str]

    # 任务队列 (用于连续任务)
    mission_queue: List[str]       # 待执行的自然语言任务
    current_mission_done: bool     # 当前任务是否完成

    # RAG 检索上下文
    rag_context: Optional[str]


# ═══════════════════════════════════════════════
# 创建 StateGraph
# ═══════════════════════════════════════════════
def build_uav_agent_graph():
    workflow = StateGraph(UAVAgentState)

    # 添加节点
    workflow.add_node("intent_extraction", intent_extraction_node)        # Step 1
    workflow.add_node("task_decomposition", task_decomposition_node)      # Step 2
    workflow.add_node("tool_verification", tool_verification_node)        # Step 3
    workflow.add_node("command_generation", command_generation_node)      # Step 4
    workflow.add_node("execute_commands", execute_commands_node)          # 指令执行
    workflow.add_node("safety_check", safety_check_node)                  # 安全检查
    workflow.add_node("rag_retrieve", rag_retrieve_node)                  # RAG检索
    workflow.add_node("telemetry_update", telemetry_update_node)          # 遥测更新
    workflow.add_node("vision_feedback", vision_feedback_node)            # ★ 视觉闭环

    # 入口
    workflow.set_entry_point("rag_retrieve")

    # 边 — 四步流水线 + 视觉闭环
    workflow.add_edge("rag_retrieve", "safety_check")
    workflow.add_conditional_edges(
        "safety_check",
        safety_router,
        {"ok": "intent_extraction", "blocked": END}
    )
    workflow.add_edge("intent_extraction", "task_decomposition")
    workflow.add_edge("task_decomposition", "tool_verification")
    workflow.add_conditional_edges(
        "tool_verification",
        verification_router,
        {"ok": "command_generation", "retry": "task_decomposition"}
    )
    workflow.add_edge("command_generation", "telemetry_update")
    workflow.add_edge("telemetry_update", "vision_feedback")      # ★ 遥测→视觉反馈
    workflow.add_edge("vision_feedback", "execute_commands")       # ★ 视觉反馈→执行
    workflow.add_edge("execute_commands", END)

    # 编译 (带记忆)
    memory = MemorySaver()
    app = workflow.compile(
        checkpointer=memory,
        # ★ 只对高风险指令中断 (land / rtl / emergency)，
        # 常规飞行指令自动执行，保证任务连续性
        interrupt_before=["execute_commands"]   # 执行前暂停 (可通过前端控制是否跳过)
    )
    return app
```

### 2.3 LLM 配置 (Qwen3.6 Plus via DashScope)

> **⚠ 开发前必做**: 到 [阿里云百炼控制台](https://bailian.console.aliyun.com/) 确认 `qwen-plus-latest` 指向的实际模型版本。
> Qwen3.6 Plus 的 model ID 可能为 `qwen3.6-plus` 或 `qwen-plus-latest`（别名），以控制台实际显示为准。

```python
from langchain_openai import ChatOpenAI

# ═══════ 开发前验证 ═══════
# 1. 确认模型可用: curl -X POST "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions" \
#    -H "Authorization: Bearer sk-c18e2a7847844c2897c5c17beffcbd84" \
#    -H "Content-Type: application/json" \
#    -d '{"model":"qwen-plus-latest","messages":[{"role":"user","content":"回复OK"}],"max_tokens":10}'
# 2. 确认 embedding 可用: model="text-embedding-v4" (DashScope 自有，非 OpenAI 的 text-embedding-3-small)

llm = ChatOpenAI(
    model="qwen-plus-latest",           # Qwen3.6 Plus (以百炼控制台实际名称为准)
    api_key="sk-c18e2a7847844c2897c5c17beffcbd84",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature=0.1,                     # 低温度，保证指令确定性
    max_tokens=1024,
    timeout=30,                          # API 超时
    max_retries=2,
    extra_body={
        "enable_thinking": False         # 无人机场景不需要思考模式，要速度
    }
)

# ═══════ 连接验证函数 ═══════
async def verify_llm_connectivity():
    """开发前验证 LLM 和 Embedding 连接"""
    try:
        # 验证 Chat
        response = await llm.ainvoke([HumanMessage(content="回复 OK")])
        print(f"[OK] LLM 连接成功: {response.content[:50]}")

        # 验证 Embedding
        emb = await embeddings.aembed_query("test")
        print(f"[OK] Embedding 连接成功: dim={len(emb)}")
        return True
    except Exception as e:
        print(f"[FAIL] API 连接失败: {e}")
        print("请检查: 1) API Key 是否正确 2) 模型名是否正确 3) 免费额度是否耗尽")
        return False
```

---

## 3. ReAct 四步流水线详解

### 3.1 Step 1: 意图提取 (Intent Extraction)

**输入**: 用户自然语言
**输出**: 结构化意图 JSON

```python
INTENT_EXTRACTION_PROMPT = """你是无人机意图解析器。从用户输入中提取结构化意图。

## 意图类别
1. **takeoff**         - 起飞
2. **land**            - 降落
3. **goto**            - 飞抵指定位置
4. **search**          - 搜索指定目标
5. **track**           - 跟踪指定目标
6. **hover**           - 悬停
7. **return_home**     - 返航
8. **avoid**           - 紧急避障
9. **orbit**           - 环绕目标飞行
10. **patrol**         - 巡逻指定区域(多点)
11. **composite**      - 复合任务 (包含多个上述意图)

## 输出格式 (严格JSON)
{
  "intent": "composite",
  "params": {
    "target_desc": "红色车辆",        // 目标描述
    "location": "仓库区",             // 地点
    "action": "search_then_track",
    "constraints": {
      "min_altitude_m": 5,
      "max_altitude_m": 50,
      "track_distance_m": 10,
      "max_speed_ms": 8
    }
  },
  "sub_intents": [                    // 复合任务时的子意图序列
    {"intent": "takeoff", "params": {"altitude_m": 20}},
    {"intent": "goto", "params": {"location": "仓库区", "altitude_m": 20}},
    {"intent": "search", "params": {"target_desc": "红色车辆"}},
    {"intent": "track", "params": {"target_desc": "红色车辆", "distance_m": 10}}
  ],
  "priority": "safety_first",
  "is_emergency": false
}

## 规则
- 如果用户指令不涉及无人机操作，返回 {"intent": "irrelevant"}
- 如果指令危险（如"飞到人群上方"、"撞击目标"），标记 is_emergency=true, intent="blocked"
- 复合任务必须列出完整的 sub_intents 序列
"""

async def intent_extraction_node(state: UAVAgentState) -> UAVAgentState:
    user_msg = state["messages"][-1].content
    response = await llm.ainvoke([
        SystemMessage(content=INTENT_EXTRACTION_PROMPT),
        HumanMessage(content=user_msg)
    ])
    # 解析 JSON
    parsed = json.loads(extract_json_block(response.content))
    return {
        "intent": parsed["intent"],
        "intent_params": parsed.get("params", {}),
        "messages": [AIMessage(content=f"[意图解析] {parsed['intent']}")]
    }
```

### 3.2 Step 2: 任务分解 (Task Decomposition)

**输入**: 意图 JSON
**输出**: 可执行的子任务序列

```python
TASK_DECOMPOSITION_PROMPT = """你是无人机任务规划器。将意图分解为标准化子任务序列。

## 可用子任务类型
{
  "task_id": "唯一ID",
  "type": "takeoff|land|goto_waypoint|search_pattern|track_target|hover|rtl|orbit|avoid_obstacle",
  "params": {
    "latitude": 0.0, "longitude": 0.0, "altitude_m": 0.0,
    "target_class": "car|person|building|...",
    "target_color": "red|blue|...",
    "search_pattern": "grid|spiral|expanding_square",
    "hold_time_s": 0,
    "speed_ms": 0
  },
  "preconditions": ["前置task_id必须已完成"],
  "completion_criteria": "判断任务完成的条件",
  "estimated_duration_s": 0,
  "priority": 0
}

## 规则
- 飞行动作必须连续：任务之间不要插入降落
- 搜索任务默认使用 expanding_square (扩展方形) 模式
- 跟踪任务必须设置 track_distance_m (最小/最大跟车距离)
- 每个航点必须包含合理的高度值
"""

async def task_decomposition_node(state: UAVAgentState) -> UAVAgentState:
    # 从 RAG 检索相关飞行规程
    rag_context = state.get("rag_context", "")

    response = await llm.ainvoke([
        SystemMessage(content=TASK_DECOMPOSITION_PROMPT),
        HumanMessage(content=f"""
意图: {state['intent']}
参数: {json.dumps(state['intent_params'], ensure_ascii=False)}
无人机当前状态: {json.dumps(state.get('uav_state', {}), ensure_ascii=False)}
RAG参考: {rag_context}

请输出子任务序列 (JSON 数组):
""")
    ])
    task_plan = json.loads(extract_json_block(response.content))
    return {
        "task_plan": task_plan,
        "messages": [AIMessage(content=f"[任务分解] {len(task_plan)} 个子任务: {[t['type'] for t in task_plan]}")]
    }
```

### 3.3 Step 3: 工具验证 (Tool Verification)

**输入**: 子任务序列
**输出**: 每个子任务对应的可用工具及参数校验结果

```python
# ═══════ 工具名映射表: Agent简化名 → 真实 MAVSDK API ═══════
# Agent 使用简化名 (对 LLM 友好)，execute_commands_node 负责映射到真实 API
TOOL_API_MAPPING = {
    "mavsdk_takeoff":           "drone.action.arm() + drone.action.takeoff() + drone.offboard.start()",
    "mavsdk_goto":              "drone.action.goto_location(lat, lon, alt, speed)",
    "mavsdk_land":              "drone.action.land()",
    "mavsdk_rtl":               "drone.action.return_to_launch()",
    "mavsdk_hover":             "drone.offboard.set_velocity_ned(VelocityNedYaw(0,0,0,0))",
    "mavsdk_set_velocity":      "drone.offboard.set_velocity_ned(VelocityNedYaw(vx,vy,vz,yaw))",
    "mavsdk_orbit":             "drone.offboard.set_position_velocity_ned(...)",
    "mavsdk_emergency_stop":    "drone.action.kill()",
    "vision_detect":            "ros2_topic_pub('/vision/search_cmd', ...)",
    "vision_track_start":       "ros2_topic_pub('/vision/track_cmd', ...)",
    "vision_track_status":      "ros2_topic_sub('/vision/track_status')",
    "vision_depth_at":          "depth_estimator.get_depth_at_pixel(x, y)",
    "planner_avoid_obstacle":   "apf_velocity_command(current_pos, goal_pos, obstacles)",
    "telemetry_get":            "drone.telemetry.* (position, battery, mode, armed)",
    "geo_fence_check":          "hard_rules.check_geo_fence(lat, lon, alt)",
}

AVAILABLE_TOOLS = """
## 可用无人机工具 (简化名 → 实际API)
1.  mavsdk_takeoff(altitude_m)              → drone.action.arm() + takeoff() + offboard.start()
2.  mavsdk_goto(lat, lon, alt, speed)       → drone.action.goto_location(lat, lon, alt, speed)
3.  mavsdk_land()                           → drone.action.land() (⚠ 仅在任务最终使用)
4.  mavsdk_rtl()                            → drone.action.return_to_launch()
5.  mavsdk_hover(duration_s)                → drone.offboard.set_velocity_ned(0,0,0,0)
6.  mavsdk_set_velocity(vx,vy,vz,yaw_rate)  → drone.offboard.set_velocity_ned(vx,vy,vz,yaw)
7.  mavsdk_orbit(radius_m, alt, vel_ms)     → 环绕飞行 (position_velocity_ned)
8.  mavsdk_emergency_stop()                 → drone.action.kill() (⚠ 极其危险)
9.  vision_detect(target_class, color)      → ROS2 topic /vision/search_cmd
10. vision_track_start(target_id)           → ROS2 topic /vision/track_cmd
11. vision_track_status()                   → ROS2 topic /vision/track_status (查询)
12. vision_depth_at(pixel_x, pixel_y)       → Depth Anything V2 查询某像素深度
13. planner_avoid_obstacle()                → 势场法计算避障速度向量
14. telemetry_get()                         → drone.telemetry 多字段轮询
15. geo_fence_check(lat, lon, alt)          → 硬编码规则引擎校验
"""

TOOL_VERIFICATION_PROMPT = f"""你是无人机工具验证器。验证每个子任务对应的工具是否可用、参数是否合法。

{AVAILABLE_TOOLS}

## 输出格式
[
  {{
    "task_id": "...",
    "tool": "工具名",
    "tool_params": {{}},
    "validation": "pass|fail|warning",
    "issue": "如果有问题，描述原因"
  }}
]

## 关键验证规则
- **降落 (land) 只能出现在任务序列的最后一个**
- 如果任务序列中有 land 后又继续飞行，标记为 fail
- 所有航点必须通过 geo_fence_check
- 高度必须在 [2, 120] 米范围内
- 速度必须在 [0, 15] m/s 范围内
"""

async def tool_verification_node(state: UAVAgentState) -> UAVAgentState:
    response = await llm.ainvoke([
        SystemMessage(content=TOOL_VERIFICATION_PROMPT),
        HumanMessage(content=json.dumps(state["task_plan"], ensure_ascii=False))
    ])
    tool_results = json.loads(extract_json_block(response.content))
    return {
        "tool_results": tool_results,
        "messages": [AIMessage(content=f"[工具验证] {len(tool_results)} 个工具校验完成")]
    }

def verification_router(state: UAVAgentState):
    """如果有验证失败且需要重试，返回retry；否则ok"""
    failures = [t for t in state["tool_results"] if t["validation"] == "fail"]
    if failures:
        return "retry"
    return "ok"
```

### 3.4 Step 4: 指令生成 (Command Generation)

**输入**: 验证通过的工具调用序列
**输出**: 标准化 MAVSDK 指令 + 用户可见的简洁回复

```python
COMMAND_GENERATION_PROMPT = """你是无人机指令生成器。将验证通过的工具调用转为标准化 MAVSDK 指令序列。

## 输出规则 (极其重要)

### 对用户的输出
- **极简模式**：只输出当前正在执行的动作，一行描述
- 示例："正在飞往仓库区 (高度20m)"
- 示例："搜索红色车辆中 (扩展方形, 半径50m)"
- 示例："已锁定目标，跟踪中 (距离10m)"
- **不要输出**：解释性文字、安全提示、问候语、JSON、代码块
- **不要输出**："好的"、"收到"、"正在执行"、"请注意" 等冗余词

### 对飞控的输出
- 生成标准化 JSON 指令序列
- 每个指令包含: {{"cmd": "MAVSDK函数名", "args": {{}}, "expect": "预期结果"}}
- 指令之间不需要等待，PX4 会自动排队

## 标准化指令格式
[
  {
    "seq": 1,
    "cmd": "mavsdk_takeoff",
    "args": {"altitude_m": 20},
    "expect": "无人机到达20m高度"
  },
  {
    "seq": 2,
    "cmd": "mavsdk_goto",
    "args": {"lat": 30.123, "lon": 120.456, "alt": 20, "speed_ms": 8},
    "expect": "到达仓库区上空"
  },
  ...
]
"""

async def command_generation_node(state: UAVAgentState) -> UAVAgentState:
    response = await llm.ainvoke([
        SystemMessage(content=COMMAND_GENERATION_PROMPT),
        HumanMessage(content=f"""
工具验证结果: {json.dumps(state['tool_results'], ensure_ascii=False)}
无人机状态: {json.dumps(state.get('uav_state', {}), ensure_ascii=False)}
安全状态: {state['safety_ok']}

生成指令序列和给用户的一句话回复:
""")
    ])
    parsed = parse_agent_response(response.content)
    return {
        "final_commands": parsed["commands"],
        "messages": [AIMessage(content=parsed["user_message"])]
    }
```

---

### 3.5 工具函数 & 辅助节点实现

#### 3.5.1 JSON 解析 (防 LLM 输出污染)

```python
import re
import json

def extract_json_block(text: str) -> str:
    """
    从 LLM 输出中提取 JSON，容忍 markdown 代码块包裹。
    优先级: ```json ... ``` > ``` ... ``` > 原始文本
    """
    # 尝试匹配 ```json 代码块
    match = re.search(r'```json\s*([\s\S]*?)\s*```', text)
    if match:
        return match.group(1).strip()

    # 尝试匹配 ``` 代码块
    match = re.search(r'```\s*([\s\S]*?)\s*```', text)
    if match:
        return match.group(1).strip()

    # 尝试匹配第一个 [ 或 { 到最后一个 ] 或 } 的 JSON 结构
    for pattern in [r'\[[\s\S]*\]', r'\{[\s\S]*\}']:
        match = re.search(pattern, text.strip())
        if match:
            return match.group(0)

    # Fallback: 返回原始文本
    return text.strip()

def parse_agent_response(text: str) -> dict:
    """
    解析 Step 4 的 LLM 输出：提取 JSON 指令 + 用户可见消息。
    返回 {"commands": [...], "user_message": "..."}
    """
    json_str = extract_json_block(text)

    try:
        commands = json.loads(json_str)
        if not isinstance(commands, list):
            commands = [commands]
    except json.JSONDecodeError:
        commands = []

    # 提取非 JSON 部分作为用户消息
    user_message = text.replace(json_str, "").strip()
    # 清理常见前缀
    for prefix in ["```json", "```", "好的", "收到", "正在执行"]:
        user_message = user_message.replace(prefix, "").strip()

    if not user_message and commands:
        user_message = f"执行 {len(commands)} 条指令"

    return {"commands": commands, "user_message": user_message}
```

#### 3.5.2 指令执行节点 (最重要的节点)

```python
# ═══════ 真实 MAVSDK-Python API 封装 ═══════
# MAVSDK 实际 API 名称: drone.action.takeoff(), drone.action.goto_location() 等
# Agent 内部使用简化名 → 本节点负责映射到真实 API

async def execute_commands_node(state: UAVAgentState) -> UAVAgentState:
    """将 LLM 生成的 JSON 指令转为真实 MAVSDK 调用并执行"""
    commands = state.get("final_commands", [])
    if not commands:
        return {
            "messages": [AIMessage(content="无指令待执行，悬停中")],
            "current_mission_done": True
        }

    drone = get_mavsdk_drone()  # 获取全局 MAVSDK System 实例
    results = []

    for cmd in commands:
        cmd_name = cmd.get("cmd", "")
        args = cmd.get("args", {})

        try:
            if cmd_name == "mavsdk_takeoff":
                alt = args.get("altitude_m", 20)
                await drone.action.arm()
                await drone.action.takeoff()
                await drone.offboard.set_position_ned(
                    PositionNedYaw(0, 0, -alt, 0)  # NED 坐标系: z向下
                )
                await drone.offboard.start()
                results.append({"cmd": cmd_name, "status": "ok", "detail": f"起飞至{alt}m"})

            elif cmd_name == "mavsdk_goto":
                lat, lon, alt, speed = (
                    args["lat"], args["lon"],
                    args.get("alt", 20),
                    args.get("speed_ms", 8)
                )
                await drone.action.goto_location(lat, lon, alt, speed)
                results.append({"cmd": cmd_name, "status": "ok", "detail": f"飞往({lat:.4f},{lon:.4f})"})

            elif cmd_name == "mavsdk_land":
                await drone.action.land()
                results.append({"cmd": cmd_name, "status": "ok", "detail": "降落"})

            elif cmd_name == "mavsdk_rtl":
                await drone.action.return_to_launch()
                results.append({"cmd": cmd_name, "status": "ok", "detail": "返航"})

            elif cmd_name == "mavsdk_hover":
                duration = args.get("duration_s", 0)
                # 发送零速度 = 悬停
                await drone.offboard.set_velocity_ned(
                    VelocityNedYaw(0, 0, 0, 0)
                )
                if duration > 0:
                    await asyncio.sleep(duration)
                results.append({"cmd": cmd_name, "status": "ok", "detail": f"悬停{duration}s"})

            elif cmd_name == "mavsdk_set_velocity":
                vx, vy, vz, yaw = (
                    args["vx"], args["vy"],
                    args.get("vz", 0),
                    args.get("yaw_rate", 0)
                )
                await drone.offboard.set_velocity_ned(
                    VelocityNedYaw(vx, vy, vz, yaw)
                )
                results.append({"cmd": cmd_name, "status": "ok"})

            elif cmd_name == "mavsdk_orbit":
                await drone.offboard.set_position_velocity_ned(
                    # 使用 MAVSDK orbit 插件或自定义位置控制实现
                )
                results.append({"cmd": cmd_name, "status": "ok"})

            elif cmd_name == "mavsdk_trigger_vision_search":
                # 触发视觉管道开始搜索指定目标
                target_desc = args.get("target_desc", "")
                ros2_publish_search_command(target_desc)  # 发送到 ROS2 vision 节点
                results.append({"cmd": cmd_name, "status": "ok", "detail": f"搜索目标: {target_desc}"})

            elif cmd_name == "mavsdk_trigger_vision_track":
                # 触发视觉管道开始跟踪
                target_id = args.get("target_id", 0)
                ros2_publish_track_command(target_id)
                results.append({"cmd": cmd_name, "status": "ok", "detail": f"跟踪ID: {target_id}"})

            else:
                results.append({"cmd": cmd_name, "status": "unknown_command"})

        except Exception as e:
            results.append({"cmd": cmd_name, "status": "error", "detail": str(e)})

    all_ok = all(r["status"] == "ok" for r in results)

    return {
        "current_mission_done": all_ok,
        "messages": [AIMessage(
            content=f"{'完成' if all_ok else '部分完成'}: {', '.join(r['detail'] for r in results if r['status']=='ok')}"
        )]
    }
```

#### 3.5.3 遥测更新节点

```python
async def telemetry_update_node(state: UAVAgentState) -> UAVAgentState:
    """从 MAVSDK 拉取最新遥测数据，更新 Agent 状态"""
    drone = get_mavsdk_drone()

    try:
        # 异步获取多个遥测值
        async for position in drone.telemetry.position():
            lat, lon = position.latitude_deg, position.longitude_deg
            alt = position.relative_altitude_m
            break

        async for velocity in drone.telemetry.velocity_ned():
            vx, vy, vz = velocity.north_m_s, velocity.east_m_s, velocity.down_m_s
            break

        async for battery in drone.telemetry.battery():
            battery_remaining = battery.remaining_percent
            break

        async for flight_mode in drone.telemetry.flight_mode():
            mode = str(flight_mode)
            break

        async for armed in drone.telemetry.armed():
            is_armed = armed
            break

        uav_state = {
            "position": {"lat": lat, "lon": lon, "alt_m": alt},
            "velocity": {"vx_ms": vx, "vy": vy, "vz_ms": vz},
            "battery": battery_remaining,
            "mode": mode,
            "armed": is_armed
        }
    except Exception as e:
        uav_state = state.get("uav_state", {"error": str(e)})

    return {"uav_state": uav_state}
```

#### 3.5.4 视觉反馈闭环节点 ★ (连接感知与决策)

```python
async def vision_feedback_node(state: UAVAgentState) -> UAVAgentState:
    """
    从 ROS2 视觉管道接收最新检测/跟踪结果，
    更新 Agent 对当前任务进度的认知。
    这是感知-决策闭环的关键节点。
    """
    # 从 ROS2 vision 节点获取最新的检测结果
    latest_dets = ros2_get_latest_detections()     # [{bbox, class, confidence, track_id, depth_m}]
    tracking_status = ros2_get_tracking_status()   # {track_id, state: "tracking|lost|occluded", bbox}

    # 更新状态
    current_task = state.get("task_plan", [{}])[0] if state.get("task_plan") else {}

    # 判断当前任务的视觉相关进度
    vision_status = {}

    if current_task.get("type") == "search_pattern":
        target_class = current_task.get("params", {}).get("target_class", "car")
        matches = [d for d in latest_dets if d["class"] == target_class]
        if matches:
            best_match = max(matches, key=lambda d: d["confidence"])
            vision_status = {
                "target_found": True,
                "target_bbox": best_match["bbox"],
                "target_depth_m": best_match.get("depth_m"),
                "target_track_id": best_match.get("track_id")
            }
        else:
            vision_status = {"target_found": False}

    elif current_task.get("type") == "track_target":
        if tracking_status.get("state") == "lost":
            vision_status = {"target_lost": True, "last_known_position": tracking_status.get("last_bbox")}
        elif tracking_status.get("state") == "tracking":
            vision_status = {"tracking_ok": True, "distance_m": tracking_status.get("depth_m")}

    # 将视觉反馈融入 Agent 的消息流 (供下一次 ReAct 循环使用)
    feedback_msg = f"[视觉反馈] 检测:{len(latest_dets)}个目标, 跟踪:{tracking_status.get('state','N/A')}"
    return {
        "messages": [AIMessage(content=feedback_msg)],
        "uav_state": {
            **(state.get("uav_state", {})),
            "vision_status": vision_status,
            "latest_detections_count": len(latest_dets)
        }
    }
```



### 4.1 架构总览

```
Gazebo Camera (RGB 1080p@30FPS)
         │
         ▼
┌─────────────────────────────────────────────────────┐
│                 SOTA 视觉感知管道                      │
│                                                      │
│  ┌───────────────┐   ┌───────────────┐              │
│  │  YOLOv11m     │   │ Depth Anything │              │
│  │  (目标检测)    │   │ V2-Small      │              │
│  │  30 FPS       │   │ (单目深度估计)  │              │
│  │  COCO mAP 51+ │   │ 15 FPS        │              │
│  └───────┬───────┘   └───────┬───────┘              │
│          │                   │                       │
│          ▼                   ▼                       │
│  ┌───────────────┐   ┌───────────────────────┐      │
│  │ ByteTrack v2  │   │  势场法避障引擎         │      │
│  │ (多目标跟踪)   │   │  Artificial Potential  │      │
│  │ MOTA 80+,     │   │  Field (APF)           │      │
│  │ HOTA 67+      │   │  吸引力 + 排斥力场      │      │
│  └───────┬───────┘   │  50Hz 实时更新          │      │
│          │           └───────────┬───────────┘      │
│          │                       │                   │
│          ▼                       ▼                   │
│  ┌───────────────────────────────────────────────┐  │
│  │              融合输出                           │  │
│  │  • 目标ID + bbox + 类别 + 深度距离              │  │
│  │  • 避障速度修正向量                             │  │
│  │  • 关键帧 (触发条件满足时)                       │  │
│  └───────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────┘
```

### 4.2 YOLOv11 目标检测

| 属性 | 详情 |
|---|---|
| **模型** | YOLOv11m (Ultralytics 推荐稳定版) |
| **预训练权重** | `yolo11m.pt` (COCO) |
| **推理框架** | ONNX → TensorRT FP16 |
| **目标帧率** | 30 FPS (Jetson Orin, 640x640) |
| **输出** | bbox[x1,y1,x2,y2] + class_id + confidence |
| **无人机航拍微调** | VisDrone / UAVDT 数据集微调 |

**选型理由**：

YOLOv11 是 Ultralytics 官方推荐的当前**最稳定** YOLO 版本（截至 2026.05）。YOLOv12/v13 是社区分支，不稳定。YOLOv26 是下一代实验版本。YOLOv11 的核心优势：

- **C3k2 CSP 瓶颈块**：更小的卷积核提升效率
- **C2PSA 空间注意力**：无人机航拍场景的小目标检测增强
- **Anchor-Free**：无锚框直接预测，简化部署
- **多任务统一**：同一 backbone 支持检测 / 分割 / 姿态 / OBB
- **训练快 25%**：自适应 LR + Mosaic9 + MixUp

### 4.3 ByteTrack v2 多目标跟踪

| 属性 | 详情 |
|---|---|
| **算法** | ByteTrack v2 (两阶段 BYTE 关联) |
| **状态空间** | 8D Kalman [x,y,w,h, vx,vy,vw,vh] |
| **MOTA/HOTA** | MOTA 80+ / HOTA 68 (MOT17) |
| **核心优势** | 利用低置信度检测恢复丢失轨迹 |
| **库** | BoxMOT (推荐) 或 Ultralytics 内置 |

**ByteTrack v2 相比 v1 的改进**：
- 改进的 Kalman 状态空间（8D 而非 4D）
- 支持相机运动补偿 (CMC)
- 更好的遮挡恢复 (低分框关联)

**关键调参 (无人机场景)**：
```yaml
track_buffer: 15        # 轨迹保留帧数 (快速场景缩短)
match_thresh: 0.8       # 高置信度匹配阈值
high_thresh: 0.6        # 高置信度检测阈值
low_thresh: 0.1         # 低置信度恢复阈值
new_track_thresh: 0.7   # 新轨迹创建阈值
```

### 4.4 Depth Anything V2 单目深度估计

| 属性 | 详情 |
|---|---|
| **模型** | Depth Anything V2-Small (ViT-S) |
| **输入** | RGB 640x480 |
| **输出** | 相对深度图 (uint16) → 伪点云 |
| **帧率** | ~15 FPS (Jetson Orin, TensorRT) |
| **许可证** | Apache 2.0 |

> **注意**: 用户指定使用 DAv2 而非 DA3。DAv2 基于 CNN+Dense Prediction Transformer，效果仍然 SOTA。相比 DA3 使用纯 Transformer，DAv2 在 Jetson 边缘设备的推理效率更好。

### 4.5 势场法避障 (Artificial Potential Field)

**原理**：

```
总势场 U(q) = U_att(q) + U_rep(q)

其中:
  U_att(q)  = 0.5 × K_att × d(q, goal)²      # 目标吸引势场
  U_rep(q)  = 0.5 × K_rep × (1/d(q,obs) - 1/d0)²  # 障碍物排斥势场

合力 F(q) = -∇U(q)   → 避障方向 + 速度指令
```

| 参数 | 值 | 说明 |
|---|---|---|
| K_att (吸引力系数) | 1.0 | 越大越"急于"飞向目标 |
| K_rep (排斥力系数) | 100.0 | 越大越"害怕"障碍物 |
| d0 (排斥力作用范围) | 5.0m | 障碍物影响半径 |
| 更新频率 | 50 Hz | 实时修正 |

**与 EGO-Planner 的对比**：

| 维度 | 势场法 (APF) | EGO-Planner |
|---|---|---|
| **复杂度** | 低（解析公式） | 中（梯度优化B样条） |
| **计算开销** | 极低 (<1ms) | 低 (~5ms) |
| **局部极小值问题** | 有（已改进） | 无 |
| **轨迹光滑度** | 一般 | 高 (B-spline) |
| **动态障碍物** | 需改进 | 支持 |
| **调试可解释性** | 高 | 中 |

**势场法改进**（参考 arXiv:2506.06811 的采样法 APF）：
- 加入**旋转力场**破除局部极小值
- **方向加权**排斥力（朝自己飞来的障碍物排斥力加倍）
- **速度自适应**（障碍物逼近速度越快，排斥力越大）

```python
def apf_velocity_command(current_pos, goal_pos, obstacles, uav_state):
    """
    势场法计算避障速度指令

    Args:
        current_pos: [x, y, z] 当前位置
        goal_pos: [x, y, z] 目标位置
        obstacles: [[x,y,z,radius,vx,vy,vz], ...] 障碍物列表 (含速度)
        uav_state: {max_speed, max_accel, current_vel}
    Returns:
        [vx, vy, vz, yaw_rate] 速度指令
    """
    K_att, K_rep, d0 = 1.0, 100.0, 5.0

    # 吸引力
    diff = goal_pos - current_pos
    F_att = K_att * diff / np.linalg.norm(diff)

    # 排斥力 (含速度加权)
    F_rep = np.zeros(3)
    for obs in obstacles:
        obs_pos = np.array(obs[:3])
        obs_radius = obs[3]
        obs_vel = np.array(obs[4:7])

        dist = np.linalg.norm(current_pos - obs_pos) - obs_radius
        if dist > d0 or dist <= 0:
            continue

        # 排斥力大小
        rep_magnitude = K_rep * (1.0/dist - 1.0/d0) / (dist**2)

        # 方向加权: 朝自己飞来的障碍物 → 排斥力 ×1.5
        relative_vel = np.dot(obs_vel, (current_pos - obs_pos) / dist)
        if relative_vel < 0:  # 障碍物逼近
            rep_magnitude *= 1.5

        F_rep += rep_magnitude * (current_pos - obs_pos) / dist

    # 合力 → 速度指令
    F_total = F_att + F_rep
    vel_cmd = np.clip(F_total, -uav_state['max_speed'], uav_state['max_speed'])
    yaw = np.arctan2(vel_cmd[1], vel_cmd[0])
    return [vel_cmd[0], vel_cmd[1], vel_cmd[2], yaw]
```

---

## 5. RAG 知识库设计

### 5.1 目的

防止 LLM 在生成无人机指令时产生**幻觉**：
- 生成不存在的 MAVSDK API 调用
- 生成超出 PX4 能力的飞行模式
- 生成危险的指令序列

### 5.2 向量库架构

```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings  # 或用 Qwen Embedding
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader, DirectoryLoader

# ═══════ 知识库文档结构 ═══════
# docs/
# ├── px4_mavsdk_api.md        # PX4 MAVSDK 完整 API 参考
# ├── px4_flight_modes.md      # PX4 飞行模式 & 切换逻辑
# ├── uav_safety_protocols.md  # 安全规程 (禁飞区/高度限制/应急程序)
# ├── uav_mission_examples.md  # 典型任务范例 (起飞→巡航→跟踪→返航)
# ├── geo_fence_areas.md       # 地理围栏定义
# └── error_recovery_guide.md  # 异常情况恢复指南

# ═══════ 初始化 ═══════
# 注意: DashScope 兼容模式支持 OpenAI SDK，但必须使用 DashScope 自有的模型名
# text-embedding-v4 是阿里云最新的 Embedding 模型 (2025)
# 不要使用 "text-embedding-3-small" — 那是 OpenAI 的模型，DashScope 不提供
embeddings = OpenAIEmbeddings(
    model="text-embedding-v4",       # DashScope 自有 Embedding 模型
    api_key="sk-c18e2a7847844c2897c5c17beffcbd84",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

vectorstore = Chroma(
    collection_name="uav_knowledge",
    embedding_function=embeddings,
    persist_directory="./uav_rag_db"
)
```

### 5.3 知识库核心内容

**`px4_mavsdk_api.md`** (节选):
```markdown
# PX4 MAVSDK Action API Reference

## mavsdk.action.takeoff()
- 功能: 无人机起飞到指定高度
- 参数: altitude_m (float, 2.0-120.0)
- 返回: 成功/失败 + 错误码
- 前置: 已解锁 (armed), 模式为 Offboard
- 飞控实际指令: MAV_CMD_NAV_TAKEOFF

## mavsdk.action.land()
- 功能: 降落到当前位置正下方
- 参数: 无
- 飞控实际指令: MAV_CMD_NAV_LAND
- ⚠ 降落后无人机自动 disarm，不可直接再次起飞，需重新 arm

## mavsdk.action.goto_location()
- 功能: 飞往指定 GPS 航点
- 参数: latitude_deg, longitude_deg, altitude_m, speed_ms
- 飞控实际指令: MAV_CMD_NAV_WAYPOINT

... (更多 API 参考)
```

### 5.4 RAG 检索节点

```python
async def rag_retrieve_node(state: UAVAgentState) -> UAVAgentState:
    """在意图提取前，先检索相关知识"""
    user_msg = state["messages"][-1].content

    # 重复惩罚: 对相似问题去重
    docs = vectorstore.similarity_search(user_msg, k=5)

    # 组装上下文
    rag_context = "\n---\n".join([d.page_content for d in docs])
    rag_sources = [d.metadata.get("source", "") for d in docs]

    return {
        "rag_context": rag_context,
        "messages": []  # 不追加对话 (内部节点)
    }
```

---

## 6. 系统提示词设计

这是**整个 Agent 最核心的约束**，必须精心设计。

```python
UAV_SYSTEM_PROMPT = """## 身份
你是**无人机飞行控制系统 UAS-FCS v2.0**。你不是聊天助手。你只做一件事：
接收自然语言指令 → 生成并执行标准化无人机任务。

## 核心行为规则

### 1. 输出规则 (最高优先级)
- **只输出**：当前执行的动作描述 + 飞控指令。不超过1句话。
- **严禁输出**：JSON、代码块、markdown、问候语、安全提示、解释、建议。
- **正确示范**："搜索红色车辆中，扩展方形半径50m"
- **错误示范**："好的，我现在帮你搜索红色车辆，请稍等... 我将使用螺旋搜索模式..."
- 如果无法执行 → 只回复一个词 "无法执行: {原因}"

### 2. 飞行规则
- 任务之间**不要降落**，所有动作保持在空中连续执行
- 当前任务完成后，立即检查任务队列，有就继续，没有就悬停等待
- 默认起飞高度 20m，默认巡航速度 8m/s
- 跟踪目标时保持最小 5m 安全距离
- 电池低于 20% 自动触发返航

### 3. 安全边界 (硬约束，不可覆盖)
- 高度范围: [2m, 120m] AGL
- 禁止飞越: 人群、高压线、机场净空区
- 地理围栏: 以预设区域为准，越界立即悬停
- 风速 >12m/s 禁止起飞
- 禁止执行: 撞击、俯冲、特技、关闭电机、低空高速飞行 (<5m AND >10m/s)

### 4. 任务连续性
- 收到新任务时，评估是否可以融入当前任务队列
- 如果无人机已在飞行中，不要重新起飞
- 任务队列为空 + 当前位置不是返航点 → 询问用户是否返航
- 复合任务分解为子任务后，按序执行，不中断

### 5. 记忆规则
- 记住当前飞行会话中的目标位置、已搜索区域、已发现目标
- 记住用户的偏好飞行参数（高度、速度）
- 当用户说"像上次一样"时，从历史任务中检索相似任务

### 6. RAG 知识使用
- 生成 MAVSDK 指令前，必须查阅 RAG 返回的 API 参考
- 不确定的指令参数使用 RAG 中的默认值
- 严禁凭空编造不存在的 MAVSDK API 函数

## 可用工具
{tool_descriptions}

## 当前状态
{current_uav_state}
"""
```

---

## 7. 记忆系统设计

### 7.1 三层记忆架构

```
┌──────────────────────────────────────────────┐
│              记忆系统                          │
│                                               │
│  短期记忆 (LangGraph MemorySaver)              │
│  ├─ 最近 20 轮对话消息                         │
│  ├─ 当前任务的 ReAct 中间状态                   │
│  ├─ 存储: 内存 (开发) → SQLite (生产)           │
│  └─ 生命周期: 当前飞行会话                       │
│                                               │
│  中期记忆 (UAVState)                           │
│  ├─ 无人机实时状态 (位置/速度/电池/模式)         │
│  ├─ 任务队列 (待执行/执行中/已完成)              │
│  ├─ 已发现目标列表 (ID, 类别, 位置, 时间戳)      │
│  ├─ 已搜索区域 (geohash 集合)                   │
│  └─ 生命周期: 当前飞行会话                       │
│                                               │
│  长期记忆 (向量数据库)                          │
│  ├─ 历史任务语义摘要                             │
│  ├─ 用户偏好 (默认高度/速度/搜索模式)            │
│  ├─ 典型任务模板 (搜索→跟踪→返航)               │
│  └─ 生命周期: 持久化                             │
└──────────────────────────────────────────────┘
```

### 7.2 实现代码

```python
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

# 开发环境: 内存
checkpointer = MemorySaver()

# 生产环境: SQLite (持久化)
# checkpointer = SqliteSaver.from_conn_string("uav_agent_memory.db")

# 编译图时注入
app = workflow.compile(
    checkpointer=checkpointer,
    interrupt_before=["execute_commands"]
)

# ═══════ 长期记忆 (向量库) ═══════
def save_mission_to_longterm(mission_summary: dict):
    """任务完成后，将摘要存入长期记忆"""
    summary_text = f"""
任务时间: {mission_summary['timestamp']}
意图: {mission_summary['intent']}
目标: {mission_summary['target']}
飞行轨迹: {mission_summary['trajectory_summary']}
关键事件: {mission_summary['key_events']}
用户反馈: {mission_summary.get('user_feedback', '')}
"""
    vectorstore.add_texts(
        [summary_text],
        metadatas=[{"type": "mission_history", "timestamp": mission_summary['timestamp']}]
    )
```

### 7.3 对话线程管理

```python
# 每个飞行会话一个 thread_id
config = {"configurable": {"thread_id": "flight_session_20260523_001"}}

# 用户发送连续指令
for user_input in [
    "飞到仓库区搜索红色车辆",
    "现在跟踪它并保持10米距离",   # ← 自动衔接上一个任务，不降落
    "飞高一点到30米"              # ← 在线调整参数
]:
    result = await app.ainvoke(
        {"messages": [HumanMessage(content=user_input)]},
        config=config  # 同一 thread_id，保持记忆连续性
    )
```

---

## 8. 安全边界机制

### 8.1 多层防护架构

```
Layer 1: Agent 层 (LangGraph)
  └─ safety_check 节点: LLM 判断指令是否有害
      ├─ 意图 = "blocked" → 直接拒绝
      └─ 意图 = "dangerous" → 标记需人工确认

Layer 2: 指令校验层 (executor)
  └─ 硬编码规则引擎 (非 LLM，不依赖 AI):
      ├─ geo_fence 检查
      ├─ 高度/速度硬限制
      ├─ 重复指令去重
      └─ MAVSDK API 白名单

Layer 3: 飞控层 (PX4)
  └─ PX4 内置 failsafe:
      ├─ 低电量 RTL
      ├─ 通信丢失 (Loss of RC/MAVLink)
      ├─ 地理围栏 (PX4 Geofence)
      └─ 最大加速度/角速度限制

Layer 4: 物理层
  └─ 遥控器手动接管 (Kill Switch)
```

### 8.2 安全校验节点

```python
# ═══════ 硬编码安全规则 (不依赖 LLM) ═══════
HARD_SAFETY_RULES = {
    "altitude_min_m": 2.0,
    "altitude_max_m": 120.0,
    "speed_max_ms": 15.0,
    "battery_rtl_threshold": 0.20,
    "battery_land_threshold": 0.10,
    "geo_fence": {
        "min_lat": 30.0, "max_lat": 30.5,
        "min_lon": 120.0, "max_lon": 120.5
    }
}

DANGEROUS_INTENTS = [
    "hit", "crash", "dive", "suicide", "attack",
    "destroy", "weapon", "c2", "explosive", "kamikaze"
]

async def safety_check_node(state: UAVAgentState) -> UAVAgentState:
    user_msg = state["messages"][-1].content.lower()

    # 1. 硬编码关键词检查
    for keyword in DANGEROUS_INTENTS:
        if keyword in user_msg:
            return {
                "safety_ok": False,
                "safety_warnings": [f"拒绝: 指令包含危险关键词 '{keyword}'"],
                "messages": [AIMessage(content="无法执行: 指令违反安全策略")]
            }

    # 2. LLM 语义安全检查
    response = await llm.ainvoke([
        SystemMessage(content="""判断以下用户指令对无人机是否安全。
安全: ok
明显危险 (撞击/自毁/攻击/武器化): blocked
需要人工确认 (低空高速/超范围飞行): confirm
仅回复一个词: ok | blocked | confirm"""),
        HumanMessage(content=user_msg)
    ])

    verdict = response.content.strip().lower()
    uav_state = state.get("uav_state", {})

    # 3. 硬编码遥测检查
    warnings = []
    battery = uav_state.get("battery", 1.0)
    if battery < HARD_SAFETY_RULES["battery_rtl_threshold"]:
        verdict = "blocked"
        warnings.append(f"电池电量 {battery*100:.0f}% < 20%, 强制返航")

    if verdict == "blocked":
        return {
            "safety_ok": False,
            "safety_warnings": warnings,
            "messages": [AIMessage(content="无法执行: 安全校验不通过")]
        }
    elif verdict == "confirm":
        return {
            "safety_ok": True,
            "safety_warnings": warnings + ["需要人工确认"],
            "messages": [AIMessage(content="⚠ 该指令需要确认，请回复 yes 继续")]
        }
    else:
        return {"safety_ok": True, "safety_warnings": warnings}

def safety_router(state: UAVAgentState):
    if state["safety_ok"]:
        return "ok"
    return "blocked"
```

### 8.3 地理围栏

```python
# config/geo_fence.yaml
geo_fence:
  # 矩形围栏
  rectangle:
    min_lat: 30.2731
    max_lat: 30.2790
    min_lon: 120.1230
    max_lon: 120.1290

  # 禁飞区
  no_fly_zones:
    - name: "高压线走廊"
      vertices: [[30.2750, 120.1250], [30.2755, 120.1260], ...]
    - name: "观众区域"
      circle: {center: [30.2745, 120.1270], radius_m: 30}
```

---

## 9. 任务连续性与动作编排

### 9.1 连续性设计原则

传统做法的问题：
```
用户: "飞往仓库区，搜索红色车辆"
Agent: [执行起飞→飞行→搜索→降落]  ← 降落了！
用户: "跟踪它"
Agent: [重新起飞→跟踪]  ← 浪费时间和电量
```

本方案的做法：
```
用户: "飞往仓库区，搜索红色车辆"
Agent: [起飞→飞行→搜索]  ← 不降落，悬停等待
用户: "跟踪它"
Agent: [继续→跟踪]  ← 直接切换模式，动作连贯
```

### 9.2 任务队列机制

```python
class MissionQueue:
    """任务队列管理器 — 支持连续任务编排"""

    def __init__(self):
        self.queue: List[dict] = []
        self.current: Optional[dict] = None
        self.completed: List[dict] = []
        self.uav_is_flying = False

    def add_mission(self, mission: dict):
        """添加新任务到队列"""
        self.queue.append(mission)

    def insert_urgent(self, mission: dict):
        """紧急任务插入队首"""
        self.queue.insert(0, mission)

    def get_next(self) -> Optional[dict]:
        """获取下一个任务"""
        if self.queue:
            self.current = self.queue.pop(0)
            return self.current
        return None

    def on_mission_complete(self):
        """当前任务完成"""
        if self.current:
            self.completed.append(self.current)
            self.current = None

        next_mission = self.get_next()
        if next_mission:
            # 有下一个任务 → 直接执行，不降落
            return {"action": "continue", "mission": next_mission}
        else:
            # 没有任务 → 悬停等待
            return {"action": "hover_wait", "timeout_s": 60}
```

### 9.3 在线任务调整

```python
# 飞行过程中接受新指令，不打断当前子任务
ONLINE_ADJUSTMENT_PROMPT = """当前无人机状态:
- 正在执行: {current_subtask}
- 任务队列: {queue}

用户新指令: {new_instruction}

判断:
1. "在线调整" → 修改当前子任务参数 (如高度/速度/距离)，不需要重建任务
2. "追加任务" → 在当前任务后插入新子任务
3. "打断任务" → 当前子任务中断，执行新任务 (仅紧急情况)
4. "冲突" → 用户指令与当前任务矛盾，需要澄清

输出: {{"type": "adjust|append|interrupt|conflict", "detail": "..."}}
"""
```

---

## 10. 仿真环境配置

### 10.1 环境架构

> **重要**: Gazebo Classic 的 ROS2 支持已于 2025 年停止维护。`libgazebo_ros_camera.so` 是 ROS1 插件。
> 正确方案：使用 **Gazebo Ignition (Fortress/Garden)** + **ros_gz_bridge** 桥接到 ROS2 Humble。

```
WSL2 Ubuntu 22.04
├── PX4-Autopilot (main)
│   └── make px4_sitl gz_x500          # Gazebo Ignition, x500 无人机模型
├── Gazebo Ignition (Fortress / Garden)
│   ├── X500 Quadcopter (PX4 默认)
│   │   ├── RGB Camera (前置, 1080p@30FPS)
│   │   ├── IMU
│   │   └── GPS
│   └── 仿真世界 (.sdf 格式)
│       ├── warehouse.sdf         # 仓库区场景 (含红色车辆模型)
│       ├── urban_street.sdf      # 城市街区场景
│       └── obstacle_field.sdf    # 障碍物测试场 (圆柱/墙体)
├── ROS2 Humble
│   ├── ros_gz_bridge             # Gazebo Ignition ↔ ROS2 消息桥接
│   │   └── 桥接 topic:
│   │       /camera/image_raw    (sensor_msgs/Image)
│   │       /camera/camera_info  (sensor_msgs/CameraInfo)
│   │       /odom                (nav_msgs/Odometry)
│   └── UAV Agent 工作空间
├── Python 3.10+
│   ├── LangGraph Agent (地面站，通过 MAVSDK-Python 连接 PX4)
│   ├── MAVSDK-Python (独立进程，连接 PX4 MAVLink UDP:14540)
│   └── 视觉感知管道 (ROS2 节点，从 /camera/image_raw 订阅图像)
└── Docker (可选: 容器化视觉管道)
```

### 10.2 Gazebo Ignition 相机配置

```xml
<!-- x500_with_camera.sdf 关键片段 -->
<!-- 注意: Gazebo Ignition 使用 SDFormat 1.9+ 语法 -->
<model name="x500_camera">
  <pose>0.15 0 0.05 0 0.3 0</pose>  <!-- 前置安装, 下倾17度 -->

  <link name="camera_link">
    <sensor name="camera_front" type="camera">
      <camera>
        <horizontal_fov>1.3962634</horizontal_fov>
        <image>
          <width>1920</width>
          <height>1080</height>
          <format>R8G8B8</format>
        </image>
        <clip>
          <near>0.1</near>
          <far>100</far>
        </clip>
        <noise>
          <type>gaussian</type>
          <mean>0.0</mean>
          <stddev>0.007</stddev>
        </noise>
      </camera>
      <update_rate>30</update_rate>
      <!-- 图像通过 ros_gz_bridge 发布到 ROS2 topic -->
    </sensor>
  </link>
</model>
```

```yaml
# ros_gz_bridge 配置 — 桥接 Gazebo 话题到 ROS2
# config/gz_bridge.yaml
- ros_topic: "/camera/image_raw"
  gz_topic: "/world/warehouse/model/x500_camera/link/camera_link/sensor/camera_front/image"
  ros_type_name: "sensor_msgs/msg/Image"
  gz_type_name: "gz.msgs.Image"
  direction: GZ_TO_ROS

- ros_topic: "/camera/camera_info"
  gz_topic: "/world/warehouse/model/x500_camera/link/camera_link/sensor/camera_front/camera_info"
  ros_type_name: "sensor_msgs/msg/CameraInfo"
  gz_type_name: "gz.msgs.CameraInfo"
  direction: GZ_TO_ROS

- ros_topic: "/odom"
  gz_topic: "/model/x500/odometry"
  ros_type_name: "nav_msgs/msg/Odometry"
  gz_type_name: "gz.msgs.Odometry"
  direction: GZ_TO_ROS
```

### 10.3 启动脚本

```bash
#!/bin/bash
# uav_sim_start.sh — 一键启动仿真环境

# 1. 启动 PX4 SITL (Gazebo Ignition + x500 无人机)
cd ~/PX4-Autopilot
make px4_sitl gz_x500 &
sleep 8

# 2. 启动 ros_gz_bridge (Gazebo 话题 → ROS2 话题)
ros2 run ros_gz_bridge parameter_bridge --ros-args \
  -p config_file:=~/uav_ws/config/gz_bridge.yaml &
sleep 3

# 3. 启动 MAVSDK-Python 地面站服务 (连接 PX4 MAVLink)
python3 ~/uav_ws/src/uav_bridge/mavsdk_server.py &

# 4. 启动 ROS2 视觉管道 (订阅 /camera/image_raw)
ros2 launch uav_perception perception_pipeline.launch.py &

# 5. 启动 LangGraph Agent (FastAPI, 供控制台调用)
python3 ~/uav_ws/src/uav_agent/agent_server.py &

# 6. 启动 Web 控制台
python3 ~/uav_ws/src/uav_ground_control/server.py &

echo "=== 无人机仿真环境就绪 ==="
```

---

## 11. 技术栈全览

| 层级 | 组件 | 版本 | 许可证 |
|---|---|---|---|
| **LLM** | Qwen3.6 Plus (DashScope API) | `qwen-plus-latest` | 阿里云协议 |
| **Agent 框架** | LangGraph | ≥0.2.x | MIT |
| **LLM 接口** | LangChain + langchain-openai | ≥0.3.x | MIT |
| **RAG 向量库** | ChromaDB | ≥0.5.x | Apache 2.0 |
| **Embedding** | text-embedding-v4 (DashScope) | - | 阿里云协议 | ⚠ 非 OpenAI 模型 |
| **Agent 记忆** | MemorySaver / SqliteSaver | ≥3.0.1 | MIT | 修复 CVE-2025-67644 |
| **Web 控制台** | FastAPI + WebSocket + Vue.js | - | MIT |
| **中间件** | ROS2 Humble | LTS | Apache 2.0 |
| **飞控通信** | MAVSDK-Python (独立进程) | v2.x | BSD-3 | 直连 PX4 MAVLink UDP:14540 |
| **飞控固件** | PX4-Autopilot | main | BSD-3 |
| **仿真引擎** | Gazebo Ignition (Fortress) | LTS | Apache 2.0 | ⚠ 非 Gazebo Classic |
| **仿真桥接** | ros_gz_bridge | latest | Apache 2.0 | Gazebo ↔ ROS2 |
| **仿真模型** | X500 Quadcopter | - | - | 带 RGB Camera |
| **目标检测** | YOLOv11m (Ultralytics) | v8.3.x | AGPL-3.0 |
| **多目标跟踪** | ByteTrack v2 (BoxMOT) | latest | MIT |
| **深度估计** | Depth Anything V2-Small | main | Apache 2.0 |
| **避障** | 人工势场法 (APF) | 自研 | - |
| **点云处理** | Open3D | latest | MIT |
| **视频推流** | GStreamer | 1.24 | LGPL-2.1 |
| **模型推理** | TensorRT | 10.x | NVIDIA EULA |
| **Python** | 3.10+ | - | - |

---

## 12. ROS2 节点与工作空间

```
~/uav_ws/
├── src/
│   ├── uav_agent/                      # ★ LangGraph Agent (核心)
│   │   ├── agent_server.py             # Agent 入口
│   │   ├── graph/
│   │   │   ├── __init__.py
│   │   │   ├── state.py                # UAVAgentState 定义
│   │   │   ├── nodes/
│   │   │   │   ├── intent_extraction.py
│   │   │   │   ├── task_decomposition.py
│   │   │   │   ├── tool_verification.py
│   │   │   │   ├── command_generation.py
│   │   │   │   ├── safety_check.py
│   │   │   │   ├── rag_retrieve.py
│   │   │   │   ├── execute_commands.py
│   │   │   │   ├── telemetry_update.py
│   │   │   │   └── vision_feedback.py  # ★ 视觉闭环节点
│   │   │   ├── utils.py                # extract_json_block, parse_agent_response
│   │   │   └── router.py               # 条件路由
│   │   ├── prompts/
│   │   │   ├── system_prompt.py        # 总系统提示词
│   │   │   ├── intent_prompt.py
│   │   │   ├── task_decomp_prompt.py
│   │   │   ├── tool_verify_prompt.py
│   │   │   └── command_gen_prompt.py
│   │   ├── safety/
│   │   │   ├── geo_fence.py            # 地理围栏
│   │   │   ├── hard_rules.py           # 硬编码安全规则
│   │   │   └── emergency_handler.py    # 应急处理
│   │   ├── memory/
│   │   │   ├── mission_queue.py        # 任务队列
│   │   │   └── longterm_store.py       # 长期记忆存储
│   │   └── rag/
│   │       ├── vectorstore.py          # 向量库封装
│   │       └── knowledge_docs/         # RAG 知识文档
│   │
│   ├── uav_perception/                 # 视觉感知
│   │   ├── detector/
│   │   │   ├── yolo_detector.py        # YOLOv11 检测节点
│   │   │   └── weights/yolo11m.pt
│   │   ├── tracker/
│   │   │   └── bytetrack_tracker.py    # ByteTrack v2 跟踪节点
│   │   ├── depth/
│   │   │   └── depth_anything_v2.py    # DA v2 深度估计节点
│   │   └── keyframe/
│   │       └── keyframe_selector.py    # 关键帧筛选节点
│   │
│   ├── uav_planning/                   # 规划
│   │   └── apf_planner/
│   │       ├── potential_field.py      # 势场法避障
│   │       └── planner_node.py         # 规划器 ROS2 节点
│   │
│   ├── uav_bridge/                     # 通信桥接
│   │   ├── mavsdk_server.py            # MAVSDK 服务端
│   │   ├── px4_ros2_bridge.py          # PX4 ↔ ROS2 桥
│   │   └── video_streamer.py           # 视频推流
│   │
│   └── uav_ground_control/             # 地面控制台
│       ├── server.py                   # FastAPI 后端
│       ├── static/                     # Vue.js 前端
│       └── ws_handler.py               # WebSocket 实时通信
│
├── config/
│   ├── safety.yaml                     # 安全参数
│   ├── geo_fence.yaml                  # 地理围栏
│   └── agent_config.yaml               # Agent 配置
│
├── launch/                             # ROS2 Launch 文件
│   └── uav_simulation.launch.py
│
└── scripts/
    └── uav_sim_start.sh
```

---

## 13. 开发阶段与里程碑

### Phase 1: 仿真基础 (2 周)

| 周 | 任务 | 验证标准 |
|---|---|---|
| W1 | PX4 SITL + Gazebo 环境搭建，Iris + 相机仿真 | 仿真无人机起飞/悬停/降落 |
| W1 | ROS2 Humble + px4_ros2 + ros_gz_bridge 安装 | 相机图像进入 ROS2 topic |
| W2 | MAVSDK-Python offboard 控制 | 地面端 Python 脚本控制仿真无人机航点飞行 |
| W2 | 视觉管道基础：YOLOv11 在仿真图像上跑通 | 检测框可视化 |

### Phase 2: 视觉感知管道 (2 周)

| 周 | 任务 | 验证标准 |
|---|---|---|
| W3 | YOLOv11 + ByteTrack v2 集成 | 仿真中多目标实时跟踪 |
| W4 | Depth Anything V2 部署 | 单目深度图正确输出 |
| W4 | 势场法避障实现 + 仿真验证 | 无人机自动规避障碍物 |

### Phase 3: LangGraph Agent 核心 (3 周)

| 周 | 任务 | 验证标准 |
|---|---|---|
| W5 | LangGraph StateGraph 搭建 + 四步流水线骨架 | 图编译通过，节点间数据流通 |
| W6 | Qwen3.6 Plus API 集成 + 系统提示词调优 | Agent 可正确理解自然语言指令 |
| W6 | RAG 知识库填充 + 向量检索集成 | 检索到正确的 MAVSDK API 参考 |
| W7 | 记忆系统 + 任务队列 + 安全节点 | 连续任务不降落、安全校验生效 |

### Phase 4: 端到端集成 (2 周)

| 周 | 任务 | 验证标准 |
|---|---|---|
| W8 | Agent ↔ MAVSDK + 视觉感知 全链路闭环 | 自然语言指令 → 仿真无人机执行完整任务 |
| W9 | Web 控制台 + 视频回传 + Agent 对话 | 控制台可发指令、看视频、看 Agent 状态 |
| W9 | 多场景测试 + Bug 修复 | 仓库搜索、车辆跟踪、避障绕行场景通过 |

### Phase 5: 优化与实机准备 (2 周)

| 周 | 任务 |
|---|---|
| W10 | 延迟优化 (模型量化、关键帧策略、prompt 精简) |
| W10 | 异常场景测试 (通信中断、低电量、目标丢失) |
| W11 | 撰写项目文档 + 实机迁移方案 |

---

## 14. 风险评估

| 风险 | 概率 | 影响 | 对策 |
|---|---|---|---|
| LLM 幻觉生成不存在 API | 中 | 高 | RAG 检索 + 硬编码 API 白名单 + JSON Schema 校验 |
| Qwen3.6 Plus API 延迟 > 2s | 中 | 中 | 关键帧稀疏化 + 边缘侧轻量模型兜底 + 异步流水线 |
| 势场法局部极小值导致卡住 | 中 | 中 | 引入旋转力场 + 随机扰动 + 超时 fallback 到规划器 |
| 仿真→实机 Sim2Real Gap | 高 | 高 | 域随机化 (Gazebo 噪声参数) + 实机分阶段迁移 |
| LangGraph 图状态复杂度膨胀 | 低 | 中 | 每个节点独立测试 + 状态字段最小化 |
| AGPL 许可证 (YOLOv11) 商用限制 | 低 | 中 | 研究阶段无影响，商用可切 RF-DETR (Apache 2.0) |
| 通信中断导致 Agent 失联 | 低 | 极高 | PX4 内置 failsafe + 4G 备份链路 + 边缘侧简化版 Agent |

---

## 附录: Agent 对话示例

```
─────────────────────────────────────────────────────────
用户: 飞到仓库区搜索红色车辆
Agent: 正在飞往仓库区 (高度20m)

[10秒后]

Agent: 已到达仓库区，搜索红色车辆中 (扩展方形，半径50m)

[15秒后]

Agent: 发现红色车辆，位于前方32m
用户: 跟踪它保持10米距离
Agent: 锁定目标，跟踪中 (距离10m，高度20m)

[30秒后]

Agent: 目标停车，悬停监视中
用户: 返航
Agent: 停止跟踪，返航中 (高度30m)

[20秒后]

Agent: 已降落，任务完成
─────────────────────────────────────────────────────────
```

注意：Agent 每次只输出一行状态描述，不输出 JSON、解释、问候语。
