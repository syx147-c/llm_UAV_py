"""
地面控制台 — FastAPI 后端

API:
  GET  /              → 前端页面
  POST /api/chat      → 发送指令
  GET  /api/state     → 查询状态
  WS   /ws/console    → WebSocket 实时推送
"""
import sys
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import json
import uuid

# 添加 src/ 到路径
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uav_agent.graph import build_uav_agent_graph

# 全局 Agent 图 (只构建一次)
agent_graph = build_uav_agent_graph(enable_interrupt=False)

app = FastAPI(title="UAV Ground Control Station")

app.add_middleware(
    CORSMiddleware, allow_origins=["*"],
    allow_methods=["*"], allow_headers=["*"]
)

# 静态文件
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


class CommandRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class StateResponse(BaseModel):
    session_id: str
    intent: Optional[str]
    uav_state: Optional[dict]
    mission_progress: Optional[dict]


@app.get("/")
async def index():
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"status": "UAV Ground Control Station", "version": "1.0.0"}


@app.post("/api/chat")
async def send_command(req: CommandRequest):
    """发送自然语言指令"""
    session_id = req.session_id or str(uuid.uuid4())
    try:
        from langchain_core.messages import HumanMessage

        config = {"configurable": {"thread_id": session_id}}

        result = await agent_graph.ainvoke(
            {"messages": [HumanMessage(content=req.message)]},
            config=config
        )

        msgs = result.get("messages", [])
        reply = ""
        for msg in reversed(msgs):
            if hasattr(msg, "content") and msg.content:
                reply = msg.content
                break

        return JSONResponse({
            "reply": reply or "received",
            "intent": result.get("intent"),
            "uav_state": result.get("uav_state"),
            "session_id": session_id,
        })
    except Exception as e:
        return JSONResponse(
            {"error": str(e), "session_id": session_id},
            status_code=500
        )


@app.get("/api/state/{session_id}")
async def get_state(session_id: str):
    """查询会话状态"""
    try:
        config = {"configurable": {"thread_id": session_id}}
        snapshot = agent_graph.get_state(config)

        if snapshot and snapshot.values:
            s = snapshot.values
            return {
                "session_id": session_id,
                "intent": s.get("intent"),
                "safety_ok": s.get("safety_ok"),
                "uav_state": s.get("uav_state"),
                "mission_queue": s.get("mission_queue"),
                "next_nodes": list(snapshot.next) if snapshot.next else [],
            }
        return {"session_id": session_id, "state": "no_active_state"}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.websocket("/ws/console")
async def ws_console(websocket: WebSocket):
    """WebSocket 实时通信"""
    await websocket.accept()
    session_id = str(uuid.uuid4())

    await websocket.send_text(json.dumps({
        "type": "connected",
        "session_id": session_id,
        "content": "已连接到 UAV 控制台"
    }))

    try:
        while True:
            data = await websocket.receive_text()
            req = json.loads(data)
            user_msg = req.get("message", "")

            if not user_msg.strip():
                continue

            # 调用 Agent
            from langchain_core.messages import HumanMessage

            config = {"configurable": {"thread_id": session_id}}

            # 流式推送每个步骤
            async for event in agent_graph.astream(
                {"messages": [HumanMessage(content=user_msg)]},
                config=config, stream_mode="updates"
            ):
                for node_name, node_output in event.items():
                    msgs = node_output.get("messages", [])
                    for msg in msgs:
                        content = msg.content if hasattr(msg, "content") else str(msg)
                        if content:
                            await websocket.send_text(json.dumps({
                                "type": "step",
                                "node": node_name,
                                "content": content
                            }))

            await websocket.send_text(json.dumps({"type": "done"}))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.send_text(json.dumps({
            "type": "error", "content": str(e)
        }))


if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print(" UAV Ground Control Station")
    print(" Web:  http://localhost:8080")
    print(" WS:   ws://localhost:8080/ws/console")
    print(" API:  http://localhost:8080/api/chat")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8080, log_level="info")
