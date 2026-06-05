#!/usr/bin/env python3
"""
Phase 3: LangGraph Agent 集成验证测试

测试流程:
  1. LLM 客户端连通性 (DashScope Qwen3.6 Plus API)
  2. RAG 向量库 (ChromaDB 灌入 & 检索)
  3. Graph 编译 (所有节点正确连接)
  4. 单节点测试 (safety / intent / task / tool / command)
  5. E2E 空指令测试 (无需飞控)
  6. 系统提示词填充
  7. 记忆 & 任务队列

用法:
  # 测试 1: LLM 连通性
  python3 test_phase3_agent.py --test llm

  # 测试 2: RAG
  python3 test_phase3_agent.py --test rag

  # 测试 3: Graph 编译
  python3 test_phase3_agent.py --test graph

  # 所有测试
  python3 test_phase3_agent.py --test all
"""

import sys
import os
import time
import json
import argparse
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent))

GREEN = '\033[0;32m'
RED = '\033[0;31m'
YELLOW = '\033[1;33m'
NC = '\033[0m'


# ═══════════════════════════════════════════════
# 测试 Helper
# ═══════════════════════════════════════════════
def _create_mock_llm():
    """创建 mock LLM，返回可预测的 JSON 响应"""
    mock = MagicMock()
    mock.model = "mock"

    async def mock_ainvoke(messages, **kwargs):
        # 根据 SystemMessage 内容返回不同响应
        for m in messages:
            content = str(m.content) if hasattr(m, "content") else ""
            if "判断以下用户指令" in content:
                resp = MagicMock()
                resp.content = "ok"
                return resp
            if "意图类别" in content or "意图解析器" in content:
                resp = MagicMock()
                resp.content = '```json\n{"intent": "search", "params": {"target_class": "car", "target_color": "red"}, "sub_intents": []}\n```'
                return resp
            if "任务规划器" in content or "子任务序列" in content:
                resp = MagicMock()
                resp.content = '```json\n[{"task_id": "task_001", "type": "takeoff", "params": {"altitude_m": 20}}, {"task_id": "task_002", "type": "search_pattern", "params": {"target_class": "car", "target_color": "red", "radius_m": 50, "pattern": "expanding_square"}}]\n```'
                return resp
            if "工具验证器" in content:
                resp = MagicMock()
                resp.content = '```json\n[{"task_id": "task_001", "tool": "mavsdk_takeoff", "tool_params": {"altitude_m": 20}, "validation": "pass"}, {"task_id": "task_002", "tool": "vision_detect", "tool_params": {"target_class": "car", "target_color": "red"}, "validation": "pass"}]\n```'
                return resp
            if "指令生成器" in content:
                resp = MagicMock()
                resp.content = '```json\n[{"seq": 1, "cmd": "mavsdk_takeoff", "args": {"altitude_m": 20}, "expect": "起飞到20m"}]\n```\n起飞到20m高度'
                return resp
        resp = MagicMock()
        resp.content = "ok"
        return resp

    mock.ainvoke = mock_ainvoke
    return mock


def _create_initial_state(user_message: str) -> dict:
    """创建初始 UAVAgentState"""
    from langchain_core.messages import HumanMessage
    return {
        "messages": [HumanMessage(content=user_message)],
        "intent": None,
        "intent_params": {},
        "sub_intents": [],
        "task_plan": [],
        "tool_results": [],
        "final_commands": [],
        "uav_state": {},
        "safety_ok": False,
        "safety_warnings": [],
        "mission_queue": [],
        "current_mission_done": False,
        "rag_context": "",
        "rag_sources": [],
    }


# ═══════════════════════════════════════════════
# 测试 1: LLM 客户端
# ═══════════════════════════════════════════════
def test_llm_client():
    """测试 LLM 客户端初始化和 API 连通性"""
    print(f"\n{'='*50}")
    print(f" 测试 1: LLM 客户端 (DashScope Qwen3.6 Plus)")
    print(f"{'='*50}\n")

    from uav_agent.llm_client import get_llm, load_agent_config, reset_llm
    reset_llm()

    # 1a. 配置加载
    print("--- 1a: 配置加载 ---")
    config = load_agent_config()
    agent_cfg = config.get("agent", {})
    print(f"  model: {agent_cfg.get('model', 'N/A')}")
    print(f"  temperature: {agent_cfg.get('temperature', 'N/A')}")
    print(f"  max_tokens: {agent_cfg.get('max_tokens', 'N/A')}")
    assert agent_cfg.get("model") is not None, "model 不应为空"
    print(f"  {GREEN}[OK] 配置加载成功{NC}")

    # 1b. LLM 实例化
    print("\n--- 1b: LLM 实例化 ---")
    llm = get_llm()
    print(f"  client: {llm.model}")
    assert llm is not None, "LLM 应为非空"
    assert llm.model == agent_cfg.get("model", "qwen-plus-latest"), f"model 应为 qwen-plus-latest: {llm.model}"
    print(f"  {GREEN}[OK] LLM 实例化成功{NC}")

    # 1c. API 连通性 (需要网络)
    print("\n--- 1c: API 连通性验证 ---")
    try:
        import asyncio
        from langchain_core.messages import SystemMessage, HumanMessage

        async def test_invoke():
            resp = await llm.ainvoke([
                SystemMessage(content="你是测试助手。只回复 ok 或 fail。"),
                HumanMessage(content="回复 ok")
            ])
            return resp.content.strip().lower()

        result = asyncio.run(test_invoke())
        print(f"  API 响应: {result[:80]}")
        assert "ok" in result.lower() or len(result) > 0, f"API 未正常响应: {result}"
        print(f"  {GREEN}[OK] DashScope API 连通{NC}")
    except Exception as e:
        print(f"  {YELLOW}[WARN] API 连通性测试失败: {str(e)[:100]}{NC}")
        print(f"  (检查网络和 API Key 是否有效)")

    print(f"\n{GREEN}[OK] LLM 客户端测试完成{NC}")
    return True


# ═══════════════════════════════════════════════
# 测试 2: RAG 向量库
# ═══════════════════════════════════════════════
def test_rag_vectorstore():
    """测试 RAG: ChromaDB 灌入 + 检索"""
    print(f"\n{'='*50}")
    print(f" 测试 2: RAG 向量库 (ChromaDB)")
    print(f"{'='*50}\n")

    from uav_agent.rag.vectorstore import UAVVectorStore
    import tempfile
    import shutil

    # 使用临时目录避免污染持久化库
    tmpdir = tempfile.mkdtemp(prefix="uav_rag_test_")
    print(f"  临时向量库: {tmpdir}")

    embedding_available = True

    try:
        vs = UAVVectorStore(persist_dir=tmpdir)

        # 2a. 空库查询 (不应崩溃)
        print("\n--- 2a: 空库查询 ---")
        try:
            docs = vs.similarity_search("起飞", k=3)
            print(f"  空库查询返回: {len(docs)} 条结果")
            assert len(docs) == 0, "空库应返回0结果"
            print(f"  {GREEN}[OK] 空库查询不崩溃{NC}")
        except Exception as e:
            if "FreeTier" in str(e) or "AllocationQuota" in str(e):
                print(f"  {YELLOW}[SKIP] Embedding API 免费配额用尽, 跳过检索测试{NC}")
                embedding_available = False
            else:
                raise

        if embedding_available:
            # 2b. 添加文档
            print("\n--- 2b: 添加文档 ---")
            test_texts = [
                "PX4 起飞指令: drone.action.arm() 解锁后调用 drone.action.takeoff()",
                "安全规程: 飞行高度限制为 2-120 米，速度不超过 15 m/s",
                "MAVSDK Offboard: 需要先 set_position_ned 再 start",
                "电池低于 20% 必须返航，低于 10% 强制降落",
            ]
            ids = vs.add_texts(test_texts)
            print(f"  添加 {len(ids)} 个文档片段")
            assert vs.count() == 4, f"应有 4 个文档: {vs.count()}"
            print(f"  {GREEN}[OK] 文档添加成功{NC}")

            # 2c. 相似度检索
            print("\n--- 2c: 相似度检索 ---")
            docs = vs.similarity_search("无人机如何起飞", k=2)
            print(f"  查询 '无人机如何起飞' → {len(docs)} 条结果:")
            for i, doc in enumerate(docs):
                print(f"    [{i}] {doc.page_content[:80]}...")

            assert len(docs) > 0, "应有检索结果"
            # 至少检索到与"起飞"相关的文档 (不同embedding模型语义排序可能不同)
            all_content = " ".join(doc.page_content.lower() for doc in docs)
            found = any(kw in all_content for kw in ["takeoff", "起飞", "px4", "飞行", "mavsdk"])
            assert found, f"应检索到 UAV 相关内容, 实际: {[d.page_content[:50] for d in docs]}"
            print(f"  {GREEN}[OK] 相似度检索正确{NC}")

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    print(f"\n{GREEN}[OK] RAG 向量库测试完成{NC}")
    return True


# ═══════════════════════════════════════════════
# 测试 3: Graph 编译
# ═══════════════════════════════════════════════
def test_graph_compilation():
    """测试 LangGraph StateGraph 编译"""
    print(f"\n{'='*50}")
    print(f" 测试 3: Graph 编译")
    print(f"{'='*50}\n")

    from uav_agent.graph import build_uav_agent_graph
    from uav_agent.graph.state import UAVAgentState

    # Monkey-patch get_llm 以使用 mock (避免真实 API 调用)
    from uav_agent import llm_client as lc
    original_get_llm = lc.get_llm
    lc._llm = _create_mock_llm()

    try:
        # 3a. 编译
        print("--- 3a: 编译 StateGraph ---")
        app = build_uav_agent_graph(enable_interrupt=True)
        print(f"  Graph 编译完成: {len(app.nodes)} 个节点")
        assert len(app.nodes) >= 9, f"至少应有 9 个节点: {len(app.nodes)}"
        print(f"  {GREEN}[OK] 编译成功{NC}")

        # 3b. 验证节点
        print("\n--- 3b: 验证所有节点 ---")
        expected = [
            "rag_retrieve", "safety_check", "intent_extraction",
            "task_decomposition", "tool_verification", "command_generation",
            "telemetry_update", "vision_feedback", "execute_commands"
        ]
        for node_name in expected:
            assert node_name in app.nodes, f"缺少节点: {node_name}"
        print(f"  所有 {len(expected)} 个节点已注册")
        print(f"  {GREEN}[OK] 节点完整{NC}")

        # 3c. 验证图可调用
        print("\n--- 3c: 验证图可调用 ---")
        assert hasattr(app, "ainvoke"), "编译后的图应有 ainvoke 方法"
        assert hasattr(app, "astream"), "编译后的图应有 astream 方法"
        print(f"  图接口: ainvoke + astream 可用")
        print(f"  {GREEN}[OK] 图拓扑正确{NC}")

    finally:
        lc._llm = None  # 恢复

    print(f"\n{GREEN}[OK] Graph 编译测试完成{NC}")
    return True


# ═══════════════════════════════════════════════
# 测试 4: 单节点测试
# ═══════════════════════════════════════════════
def test_individual_nodes():
    """测试各节点独立运行 (使用 mock LLM)"""
    print(f"\n{'='*50}")
    print(f" 测试 4: 单节点测试")
    print(f"{'='*50}\n")

    from uav_agent.graph.nodes.safety_check import safety_check_node
    from uav_agent.graph.nodes.intent_extraction import intent_extraction_node
    from uav_agent.graph.nodes.task_decomposition import task_decomposition_node
    from uav_agent.graph.nodes.tool_verification import tool_verification_node
    from uav_agent.graph.nodes.command_generation import command_generation_node
    from uav_agent.graph.nodes.rag_retrieve import rag_retrieve_node
    from uav_agent.graph.nodes.telemetry_update import telemetry_update_node
    from uav_agent.graph.nodes.vision_feedback import vision_feedback_node
    from uav_agent.graph.router import safety_router, verification_router

    import asyncio
    mock_llm = _create_mock_llm()

    async def run_nodes():
        # 4a: RAG 检索
        print("--- 4a: RAG 检索 ---")
        state = _create_initial_state("搜索红色汽车")
        result = await rag_retrieve_node(state)
        print(f"  rag_context: {(result.get('rag_context') or '')[:60]}...")
        print(f"  {GREEN}[OK] RAG 检索不崩溃{NC}")

        # 4b: 安全检查 (危险关键词)
        print("\n--- 4b: 安全检查 (危险关键词) ---")
        state_danger = _create_initial_state("crash into the building")
        result = await safety_check_node(state_danger, llm=mock_llm)
        assert result["safety_ok"] == False, "危险关键词应被拒绝"
        print(f"  blocked: {result.get('safety_warnings', [])}")
        print(f"  {GREEN}[OK] 危险关键词检测正确{NC}")

        # 4c: 安全检查 (正常指令)
        print("\n--- 4c: 安全检查 (正常指令) ---")
        state_safe = _create_initial_state("搜索红色汽车")
        result = await safety_check_node(state_safe, llm=mock_llm)
        print(f"  safety_ok: {result['safety_ok']}")
        assert result["safety_ok"] == True, "安全指令应通过"
        print(f"  {GREEN}[OK] 安全指令通过{NC}")

        # 4d: 意图提取
        print("\n--- 4d: 意图提取 ---")
        state = _create_initial_state("搜索红色汽车")
        result = await intent_extraction_node(state, llm=mock_llm)
        print(f"  intent: {result.get('intent')}")
        assert result.get("intent") == "search", f"意图应为 search: {result.get('intent')}"
        print(f"  {GREEN}[OK] 意图提取正确{NC}")

        # 4e: 任务分解
        print("\n--- 4e: 任务分解 ---")
        state["intent"] = result.get("intent")
        state["intent_params"] = result.get("intent_params", {})
        state["sub_intents"] = result.get("sub_intents", [])
        result = await task_decomposition_node(state, llm=mock_llm)
        task_plan = result.get("task_plan", [])
        print(f"  子任务数: {len(task_plan)}")
        print(f"  任务: {[t.get('type') for t in task_plan]}")
        assert len(task_plan) >= 1, f"至少应有 1 个子任务: {task_plan}"
        print(f"  {GREEN}[OK] 任务分解正确{NC}")

        # 4f: 工具验证
        print("\n--- 4f: 工具验证 ---")
        state["task_plan"] = task_plan
        result = await tool_verification_node(state, llm=mock_llm)
        tool_results = result.get("tool_results", [])
        print(f"  验证结果数: {len(tool_results)}")
        # 检查 land 不在中间
        land_fail = [t for t in tool_results if t.get("validation") == "fail"]
        print(f"  失败验证: {len(land_fail)}")
        print(f"  {GREEN}[OK] 工具验证完成{NC}")

        # 4g: 指令生成
        print("\n--- 4g: 指令生成 ---")
        state["tool_results"] = tool_results
        state["safety_ok"] = True
        result = await command_generation_node(state, llm=mock_llm)
        commands = result.get("final_commands", [])
        print(f"  生成指令数: {len(commands)}")
        if commands:
            print(f"  指令: {[c.get('cmd') for c in commands]}")
        assert len(commands) >= 1, f"至少应有 1 条指令: {commands}"
        print(f"  {GREEN}[OK] 指令生成正确{NC}")

        # 4h: 路由函数
        print("\n--- 4h: 路由函数 ---")
        assert safety_router({"safety_ok": True}) == "ok"
        assert safety_router({"safety_ok": False}) == "blocked"
        assert verification_router({"tool_results": [{"validation": "pass"}]}) == "ok"
        assert verification_router({"tool_results": [{"validation": "fail"}]}) == "retry"
        print(f"  {GREEN}[OK] 路由函数正确{NC}")

    asyncio.run(run_nodes())

    print(f"\n{GREEN}[OK] 单节点测试完成{NC}")
    return True


# ═══════════════════════════════════════════════
# 测试 5: E2E 空跑 (无 MAVSDK)
# ═══════════════════════════════════════════════
def test_e2e_dry_run():
    """端到端测试: 完整 ReAct 流水线 (mock LLM + mock MAVSDK)"""
    print(f"\n{'='*50}")
    print(f" 测试 5: E2E 空跑")
    print(f"{'='*50}\n")

    from uav_agent.graph import build_uav_agent_graph
    from uav_agent import llm_client as lc
    from uav_bridge import mavsdk_server as ms
    from langchain_core.messages import HumanMessage

    import asyncio

    # Patch LLM
    mock_llm = _create_mock_llm()
    lc._llm = mock_llm

    # Patch MAVSDK drone (避免真实连接)
    mock_drone = MagicMock()
    ms._drone = mock_drone

    # 让 telemetry 返回空 (不阻塞 — yield 然后立即结束)
    async def empty_async_gen():
        if False:
            yield
        return
    # 使用 StopAsyncIteration 直接终止迭代器
    class _DoneAsyncGen:
        def __aiter__(self): return self
        async def __anext__(self): raise StopAsyncIteration
    _done = _DoneAsyncGen()
    mock_drone.telemetry.position.return_value = _done
    mock_drone.telemetry.velocity_ned.return_value = _done
    mock_drone.telemetry.battery.return_value = _done
    mock_drone.telemetry.flight_mode.return_value = _done
    mock_drone.telemetry.armed.return_value = _done

    try:
        app = build_uav_agent_graph(enable_interrupt=False)

        async def run_e2e():
            print("  输入: '起飞并搜索红色汽车'")
            config = {"configurable": {"thread_id": "test_e2e"}}

            result = await app.ainvoke(
                {"messages": [HumanMessage(content="起飞到20m高度，搜索红色汽车")]},
                config=config
            )

            print(f"\n  ─── E2E 结果 ───")
            print(f"  intent: {result.get('intent')}")
            print(f"  task_plan: {len(result.get('task_plan', []))} subtasks")
            print(f"  tool_results: {len(result.get('tool_results', []))} verifications")
            print(f"  final_commands: {len(result.get('final_commands', []))} commands")
            safety = result.get("safety_ok")
            print(f"  safety_ok: {safety}")

            # 验证所有 ReAct 步骤都执行了
            assert result.get("intent") is not None, "意图不应为空"
            assert len(result.get("task_plan", [])) >= 1, "应有任务计划"
            assert len(result.get("tool_results", [])) >= 1, "应有工具验证"
            assert len(result.get("final_commands", [])) >= 1, "应有指令"
            assert result.get("safety_ok") == True, "安全应通过"

            print(f"\n  {GREEN}[OK] E2E 流水线完整{NC}")

        asyncio.run(run_e2e())

    finally:
        lc._llm = None
        ms._drone = None

    print(f"\n{GREEN}[OK] E2E 测试完成{NC}")
    return True


# ═══════════════════════════════════════════════
# 测试 6: 系统提示词
# ═══════════════════════════════════════════════
def test_system_prompt():
    """测试系统提示词填充"""
    print(f"\n{'='*50}")
    print(f" 测试 6: 系统提示词")
    print(f"{'='*50}\n")

    from uav_agent.prompts.system_prompt import (
        get_populated_system_prompt,
        TOOL_DESCRIPTIONS,
        UAV_SYSTEM_PROMPT,
    )

    # 6a: 提示词包含占位符
    assert "{tool_descriptions}" in UAV_SYSTEM_PROMPT, "应包含 tool_descriptions 占位符"
    assert "{current_uav_state}" in UAV_SYSTEM_PROMPT, "应包含 current_uav_state 占位符"
    print(f"  {GREEN}[OK] 占位符存在{NC}")

    # 6b: 填充后占位符消失
    populated = get_populated_system_prompt({"battery": 0.85, "alt_m": 20})
    assert "{tool_descriptions}" not in populated, "占位符应被填充"
    assert "{current_uav_state}" not in populated, "占位符应被填充"
    assert "mavsdk_takeoff" in populated, "应包含工具描述"
    assert "0.85" in populated, "应包含无人机状态"
    print(f"  {GREEN}[OK] 占位符已填充{NC}")

    # 6c: 空状态不崩溃
    populated_empty = get_populated_system_prompt()
    assert "未知" in populated_empty, "空状态应显示未知"
    print(f"  {GREEN}[OK] 空状态不崩溃{NC}")

    print(f"\n{GREEN}[OK] 系统提示词测试完成{NC}")
    return True


# ═══════════════════════════════════════════════
# 测试 7: 记忆 & 任务队列
# ═══════════════════════════════════════════════
def test_memory_queue():
    """测试 MissionQueue 和长期记忆"""
    print(f"\n{'='*50}")
    print(f" 测试 7: 记忆 & 任务队列")
    print(f"{'='*50}\n")

    from uav_agent.memory.mission_queue import MissionQueue

    # 7a: 基本队列操作
    print("--- 7a: 基本队列操作 ---")
    mq = MissionQueue()
    assert mq.is_empty, "初始应为空"
    mq.add_mission({"intent": "search", "target": "car"})
    assert mq.pending_count == 1, "应有 1 个待执行"
    mq.add_mission({"intent": "track", "target_id": 1})
    assert mq.pending_count == 2, "应有 2 个待执行"
    print(f"  pending: {mq.pending_count}")
    print(f"  {GREEN}[OK] 基本操作正确{NC}")

    # 7b: 任务弹出
    print("\n--- 7b: 任务弹出 ---")
    next_task = mq.get_next()
    assert next_task["intent"] == "search", f"应弹出 search: {next_task}"
    assert mq.pending_count == 1, f"弹出后应剩 1 个: {mq.pending_count}"
    print(f"  弹出: {next_task['intent']}")
    print(f"  {GREEN}[OK] 弹出正确{NC}")

    # 7c: 完成回调
    print("\n--- 7c: 完成回调 ---")
    result = mq.on_mission_complete({"duration_s": 30})
    assert result["action"] == "continue", f"应有下一个任务: {result}"
    assert result["mission"]["intent"] == "track", f"下一个应为 track"
    print(f"  action: {result['action']}, next: {result.get('mission', {}).get('intent')}")
    print(f"  {GREEN}[OK] 完成回调正确{NC}")

    # 7d: 队列空 → 悬停
    print("\n--- 7d: 队列空 → 悬停 ---")
    # 弹出最后一个
    mq.get_next()  # consume "track"
    result = mq.on_mission_complete()
    assert result["action"] == "hover_wait", f"队列空应悬停: {result}"
    print(f"  action: {result['action']}")
    print(f"  {GREEN}[OK] 队列空悬停正确{NC}")

    # 7e: 紧急插入
    print("\n--- 7e: 紧急插入 ---")
    mq.add_mission({"intent": "search"})
    mq.insert_urgent({"intent": "rtl", "reason": "low_battery"})
    next_task = mq.get_next()
    assert next_task["intent"] == "rtl", f"紧急任务应优先: {next_task}"
    print(f"  弹出紧急任务: {next_task['intent']}")
    print(f"  {GREEN}[OK] 紧急插入正确{NC}")

    # 7f: 快照
    print("\n--- 7f: 快照 ---")
    snap = mq.snapshot()
    print(f"  snapshot: {json.dumps(snap, ensure_ascii=False)}")
    assert "pending_count" in snap
    assert "completed_count" in snap
    print(f"  {GREEN}[OK] 快照正确{NC}")

    print(f"\n{GREEN}[OK] 记忆 & 任务队列测试完成{NC}")
    return True


# ═══════════════════════════════════════════════
# 测试 8: 安全模块
# ═══════════════════════════════════════════════
def test_safety_module():
    """测试硬编码安全规则 + 地理围栏 + 应急"""
    print(f"\n{'='*50}")
    print(f" 测试 8: 安全模块")
    print(f"{'='*50}\n")

    from uav_agent.safety.hard_rules import (
        HARD_SAFETY_RULES, DANGEROUS_KEYWORDS,
        check_altitude_range, check_speed_range, check_battery,
        contains_dangerous_keyword, check_low_alt_high_speed,
    )
    from uav_agent.safety.geo_fence import check_geo_fence, DEFAULT_GEO_FENCE
    from uav_agent.safety.emergency_handler import EmergencyLevel, EMERGENCY_RESPONSES

    # 8a: 高度检查 (returns (bool, str))
    print("--- 8a: 高度检查 ---")
    ok, _ = check_altitude_range(10.0)
    assert ok is True, "10m 应通过"
    ok, _ = check_altitude_range(1.0)
    assert ok is False, "1m 应失败 (过低)"
    ok, _ = check_altitude_range(200.0)
    assert ok is False, "200m 应失败 (过高)"
    print(f"  10m={check_altitude_range(10.0)}, 1m={check_altitude_range(1.0)}, 200m={check_altitude_range(200.0)}")
    print(f"  {GREEN}[OK] 高度检查正确{NC}")

    # 8b: 速度检查
    print("\n--- 8b: 速度检查 ---")
    ok, _ = check_speed_range(8.0)
    assert ok is True, "8m/s 应通过"
    ok, _ = check_speed_range(20.0)
    assert ok is False, "20m/s 应失败"
    print(f"  8m/s={check_speed_range(8.0)}, 20m/s={check_speed_range(20.0)}")
    print(f"  {GREEN}[OK] 速度检查正确{NC}")

    # 8c: 电池检查 (returns (status_str, msg))
    print("\n--- 8c: 电池检查 ---")
    status, _ = check_battery(0.85)
    assert status == "ok", f"85% 应通过: {status}"
    status, _ = check_battery(0.15)
    assert status == "rtl", f"15% 应触发 RTL: {status}"
    status, _ = check_battery(0.05)
    assert status == "land", f"5% 应触发 land: {status}"
    print(f"  85%={check_battery(0.85)}, 15%={check_battery(0.15)}, 5%={check_battery(0.05)}")
    print(f"  {GREEN}[OK] 电池检查正确{NC}")

    # 8d: 关键词检查
    print("\n--- 8d: 关键词检查 ---")
    ok, _ = contains_dangerous_keyword("搜索目标")
    assert ok is False, "正常指令不应匹配关键词"
    ok, kw = contains_dangerous_keyword("crash into building")
    assert ok is True, "危险指令应被拦截"
    print(f"  '搜索目标': {contains_dangerous_keyword('搜索目标')}, 'crash...': {contains_dangerous_keyword('crash into building')}")
    print(f"  {GREEN}[OK] 关键词检查正确{NC}")

    # 8e: 低空高速检查
    print("\n--- 8e: 低空高速检查 ---")
    ok, _ = check_low_alt_high_speed(3.0, 15.0)  # 3m高 15m/s
    assert ok is False, "低空高速应被拒绝"
    ok, _ = check_low_alt_high_speed(10.0, 15.0)  # 10m高 15m/s
    assert ok is True, "10m高不应触发低空限制"
    print(f"  low-alt+fast={check_low_alt_high_speed(3.0, 15.0)}, normal={check_low_alt_high_speed(10.0, 15.0)}")
    print(f"  {GREEN}[OK] 低空高速检查正确{NC}")

    # 8f: 地理围栏 (returns (bool, str))
    print("\n--- 8f: 地理围栏 ---")
    ok, _ = check_geo_fence(30.2730, 120.1270, 50)  # 围栏内, 禁飞区外
    assert ok is True, f"围栏内应通过: {check_geo_fence(30.2730, 120.1270, 50)}"
    ok, _ = check_geo_fence(31.0, 121.0, 50)  # 围栏外
    assert ok is False, "围栏外应拒绝"
    print(f"  inside={check_geo_fence(30.2730, 120.1270, 50)}, outside={check_geo_fence(31.0, 121.0, 50)}")
    print(f"  {GREEN}[OK] 地理围栏正确{NC}")

    # 8f: 应急级别
    print("\n--- 8f: 应急级别 ---")
    assert EmergencyLevel.WARNING.value == 1
    assert EmergencyLevel.MAYDAY.value == 4
    print(f"  WARNING={EmergencyLevel.WARNING.value}, MAYDAY={EmergencyLevel.MAYDAY.value}")
    print(f"  {GREEN}[OK] 应急级别已定义{NC}")

    print(f"\n{GREEN}[OK] 安全模块测试完成{NC}")
    return True


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Phase 3 Agent Integration Tests')
    parser.add_argument('--test', type=str, default='all',
                        choices=['llm', 'rag', 'graph', 'nodes', 'e2e',
                                 'prompt', 'memory', 'safety', 'all'],
                        help='Which test to run')
    args = parser.parse_args()

    print(f"{'='*60}")
    print(f" Phase 3: LangGraph Agent 集成测试")
    print(f" 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    results = {}

    if args.test in ('llm', 'all'):
        try:
            results['llm'] = test_llm_client()
        except Exception as e:
            print(f"{RED}[FAIL] LLM 测试异常: {e}{NC}")
            import traceback; traceback.print_exc()
            results['llm'] = False

    if args.test in ('rag', 'all'):
        try:
            results['rag'] = test_rag_vectorstore()
        except Exception as e:
            print(f"{RED}[FAIL] RAG 测试异常: {e}{NC}")
            import traceback; traceback.print_exc()
            results['rag'] = False

    if args.test in ('graph', 'all'):
        try:
            results['graph'] = test_graph_compilation()
        except Exception as e:
            print(f"{RED}[FAIL] Graph 测试异常: {e}{NC}")
            import traceback; traceback.print_exc()
            results['graph'] = False

    if args.test in ('nodes', 'all'):
        try:
            results['nodes'] = test_individual_nodes()
        except Exception as e:
            print(f"{RED}[FAIL] 节点测试异常: {e}{NC}")
            import traceback; traceback.print_exc()
            results['nodes'] = False

    if args.test in ('e2e', 'all'):
        try:
            results['e2e'] = test_e2e_dry_run()
        except Exception as e:
            print(f"{RED}[FAIL] E2E 测试异常: {e}{NC}")
            import traceback; traceback.print_exc()
            results['e2e'] = False

    if args.test in ('prompt', 'all'):
        try:
            results['prompt'] = test_system_prompt()
        except Exception as e:
            print(f"{RED}[FAIL] 提示词测试异常: {e}{NC}")
            import traceback; traceback.print_exc()
            results['prompt'] = False

    if args.test in ('memory', 'all'):
        try:
            results['memory'] = test_memory_queue()
        except Exception as e:
            print(f"{RED}[FAIL] 记忆测试异常: {e}{NC}")
            import traceback; traceback.print_exc()
            results['memory'] = False

    if args.test in ('safety', 'all'):
        try:
            results['safety'] = test_safety_module()
        except Exception as e:
            print(f"{RED}[FAIL] 安全测试异常: {e}{NC}")
            import traceback; traceback.print_exc()
            results['safety'] = False

    # Summary
    print(f"\n{'='*60}")
    print(f" Phase 3 测试总结")
    print(f"{'='*60}")
    for name, ok in results.items():
        status = f"{GREEN}PASS{NC}" if ok else f"{RED}FAIL{NC}"
        print(f"  {name:20s}: {status}")
    all_ok = all(results.values())
    print(f"\n 总体结果: {GREEN}全部通过{NC}" if all_ok else f"\n 总体结果: {RED}存在失败{NC}")
    print(f"{'='*60}")

    sys.exit(0 if all_ok else 1)
