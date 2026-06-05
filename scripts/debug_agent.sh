#!/bin/bash
# Agent 端到端诊断脚本 — 逐项排查
set -e
cd /mnt/c/UAV_agent/llm_UAV

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

echo "========================================"
echo " UAV Agent 诊断"
echo "========================================"

# 1. LLM
echo -n "[1] LLM API ... "
LLM_OUT=$(python3 -c "
from uav_agent.llm_client import get_llm, reset_llm
from langchain_core.messages import HumanMessage, SystemMessage
import asyncio
async def t():
    llm = get_llm()
    r = await llm.ainvoke([SystemMessage(content='回复 ok'), HumanMessage(content='test')])
    return r.content
print(asyncio.run(t()))
" 2>&1)
if echo "$LLM_OUT" | grep -qi "ok"; then
    echo -e "${GREEN}OK${NC} ($LLM_OUT)"
else
    echo -e "${RED}FAIL${NC} ($LLM_OUT)"
fi

# 2. Embedding + RAG
echo -n "[2] Embedding + RAG ... "
RAG_OUT=$(python3 -c "
from uav_agent.rag.vectorstore import get_vectorstore, reset_vectorstore
reset_vectorstore()
vs = get_vectorstore()
print(f'{vs.count()} docs')
" 2>&1)
if echo "$RAG_OUT" | grep -q "docs"; then
    echo -e "${GREEN}OK${NC} ($RAG_OUT)"
else
    echo -e "${RED}FAIL${NC} ($RAG_OUT)"
fi

# 3. MAVSDK 连接
echo -n "[3] MAVSDK (UDP 14540) ... "
MAVSDK_OUT=$(timeout 8 python3 -c "
import asyncio
from mavsdk import System
async def t():
    d = System()
    await d.connect(system_address='udp://127.0.0.1:14540')
    async for s in d.core.connection_state():
        if s.is_connected:
            print('CONNECTED')
            return
        await asyncio.sleep(0.2)
    print('TIMEOUT')
asyncio.run(t())
" 2>&1)
if echo "$MAVSDK_OUT" | grep -q "CONNECTED"; then
    echo -e "${GREEN}OK${NC}"
else
    echo -e "${RED}FAIL${NC} ($MAVSDK_OUT)"
fi

# 4. Graph 编译
echo -n "[4] Graph 编译 ... "
GRAPH_OUT=$(python3 -c "
from uav_agent.graph import build_uav_agent_graph
app = build_uav_agent_graph(enable_interrupt=False)
print(f'{len(app.nodes)} nodes OK')
" 2>&1)
if echo "$GRAPH_OUT" | grep -q "OK"; then
    echo -e "${GREEN}OK${NC} ($GRAPH_OUT)"
else
    echo -e "${RED}FAIL${NC} ($GRAPH_OUT)"
fi

# 5. 单步 ReAct (意图提取)
echo -n "[5] 意图提取 ... "
INTENT_OUT=$(timeout 30 python3 -c "
import asyncio
from langchain_core.messages import HumanMessage
from uav_agent.graph import build_uav_agent_graph
async def t():
    app = build_uav_agent_graph(enable_interrupt=False)
    result = await app.ainvoke(
        {'messages': [HumanMessage(content='起飞到20米高度')]},
        config={'configurable': {'thread_id': 'diag_test'}}
    )
    print(f'intent={result.get(\"intent\")}')
    print(f'tasks={len(result.get(\"task_plan\", []))}')
    print(f'cmds={len(result.get(\"final_commands\", []))}')
    print(f'safety={result.get(\"safety_ok\")}')
asyncio.run(t())
" 2>&1)
if echo "$INTENT_OUT" | grep -q "intent="; then
    echo -e "${GREEN}OK${NC}"
    echo "  $INTENT_OUT"
else
    echo -e "${RED}FAIL${NC}"
    echo "  $INTENT_OUT"
fi

echo "========================================"
