"""
Agent Server — FastAPI 入口

提供 UAV Agent 的 REST API 和 WebSocket 接口:
  POST /chat       → 发送自然语言指令
  GET  /state      → 查询当前 Agent 状态
  WS   /ws/chat    → 双向实时通信
"""
from __future__ import annotations

import json
import time
import uuid
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

# 将 src/ 加入 PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from uav_agent.tools.flight_tools import init_airsim
from uav_agent.code_agent import run_code_agent, run_code_agent_sync
from uav_bridge.camera_capture import start_airsim_camera_polling

# ═══════════════════════════════════════════════
# 视觉桥接 (后台线程)
# ═══════════════════════════════════════════════
vision_bridge = None

# ═══════════════════════════════════════════════
# 共享线程池 — 遥测和 Agent 操作分离, 避免互斥
# ═══════════════════════════════════════════════
import concurrent.futures
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent")
_telem_executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="telem")


# ═══════════════════════════════════════════════
# FastAPI 应用
# ═══════════════════════════════════════════════
app = FastAPI(
    title="VLA UAV Agent API",
    description="无人机全自主 LangGraph Agent (AirSim)",
    version="2.0.0"
)


@app.on_event("startup")
def startup_services():
    """启动 AirSim 连接 + 摄像头轮询 (同步, 避免事件循环冲突)"""
    import threading

    def _do_startup():
        # AirSim 连接
        try:
            init_airsim()
            print("[Startup] AirSim connected + telemetry polling active")
        except Exception as e:
            print(f"[Startup] AirSim connection failed: {e}")

        # 摄像头轮询
        try:
            start_airsim_camera_polling(interval_s=1.0)
        except Exception as e:
            print(f"[Startup] Camera polling failed: {e}")

        # 视觉管道
        global vision_bridge
        try:
            from uav_bridge.vision_bridge import VisionBridge
            vision_bridge = VisionBridge()
            vision_bridge.start(camera_source="airsim")
            print("[Startup] Vision pipeline started")
        except ImportError as e:
            print(f"[Startup] Vision pipeline skipped (missing deps): {e}")
        except Exception as e:
            print(f"[Startup] Vision pipeline failed: {e}")

    threading.Thread(target=_do_startup, daemon=True).start()
    print("[Startup] Server ready, services starting in background...")

# API Keys — 请在环境变量或 .env 中配置, 不要硬编码
#   ARK_API_KEY         火山方舟 API Key (LLM 代码生成用)
#   DINO_X_API_TOKEN    DINO-X API Token (已弃用, 系统使用本地 Grounding DINO)
import os as _os
if not _os.getenv("ARK_API_KEY"):
    print("[WARN] ARK_API_KEY 未设置, LLM 代码生成将不可用")
    print("       请在环境变量中设置: set ARK_API_KEY=ark-xxx")
# 国内 API 不走代理, 避免 SSL 拦截
_os.environ.setdefault("NO_PROXY", "ark.cn-beijing.volces.com,dashscope.aliyuncs.com,cloud.deepdataspace.com")

# 静态文件 (Vue.js 前端)
static_dir = Path(__file__).parent.parent.parent / "uav_ground_control" / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ═══════════════════════════════════════════════
# Pydantic 模型
# ═══════════════════════════════════════════════
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    intent: Optional[str] = None
    uav_state: Optional[dict] = None
    session_id: str


# ═══════════════════════════════════════════════
# REST API
# ═══════════════════════════════════════════════
@app.get("/")
async def root():
    static_index = static_dir / "index.html"
    if static_index.exists():
        from fastapi.responses import HTMLResponse
        return HTMLResponse(
            content=static_index.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate",
                     "Pragma": "no-cache", "Expires": "0"}
        )
    return {"status": "VLA UAV Agent running (AirSim)", "version": "2.0.0"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    处理自然语言指令 — 在独立线程运行, 避免 AirSim msgpackrpc 与 uvicorn 冲突。
    """
    import asyncio as _asyncio
    session_id = req.session_id or str(uuid.uuid4())
    try:
        def _run():
            try:
                return run_code_agent_sync(req.message, session_id)
            except Exception as e:
                import traceback
                print(f"[CHAT FATAL] {traceback.format_exc()}")
                return {"reply": f"内部错误: {str(e)}", "code": None, "output": ""}
        result = await _asyncio.get_running_loop().run_in_executor(_executor, _run)
        return ChatResponse(
            reply=result.get("reply", "指令已接收")[:3000],
            intent=result.get("code", "")[:100] if result.get("code") else None,
            session_id=session_id
        )
    except Exception as e:
        import traceback
        print(f"[CHAT HTTP ERROR] {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")


@app.post("/vla/chat", response_model=ChatResponse)
async def vla_chat(req: ChatRequest):
    """VLA 多模态对话 — 发送摄像头帧给 VL 模型进行视觉推理"""
    from uav_agent.graph.vla_graph import run_vla_vision
    session_id = req.session_id or str(uuid.uuid4())
    try:
        result = await run_vla_vision(req.message, session_id)
        return ChatResponse(
            reply=result["reply"],
            session_id=result["session_id"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"VLA error: {str(e)}")


@app.get("/camera/snapshot")
async def camera_snapshot():
    """返回摄像头当前帧 JPEG"""
    from fastapi.responses import Response
    from uav_bridge.camera_capture import get_latest_frame
    import cv2
    frame = get_latest_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="无摄像头帧")
    _, buf = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 70])
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/state")
async def get_state():
    """查询无人机实时状态 (在独立线程执行, 避免 AirSim msgpackrpc 与 uvicorn 事件循环冲突)"""
    import asyncio
    def _query():
        try:
            from uav_agent.airsim_shared import get_client, get_ground_z, bytes_to_str
            c = get_client()
            if c is None:
                return {"connected": False}
            raw = c.client.call('getMultirotorState', 'Drone1')
            state = bytes_to_str(raw)
            pos = state.get('kinematics_estimated', {}).get('position', {})
            ground = get_ground_z(c) or pos.get('z_val', 0)
            alt = round(ground - pos.get('z_val', 0), 2)
            return {
                "connected": True,
                "alt": alt,
                "x": round(pos.get('x_val', 0), 2),
                "y": round(pos.get('y_val', 0), 2),
                "z": round(pos.get('z_val', 0), 2),
                "landed": state.get('landed_state', 1) == 0,
            }
        except Exception as e:
            return {"connected": False, "error": str(e)}
    result = await asyncio.get_running_loop().run_in_executor(_executor, _query)
    return {"status": "ok", "telemetry": result}


# ═══════════════════════════════════════════════
# WebSocket
# ═══════════════════════════════════════════════
@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket):
    """WebSocket 实时遥测推送 (~10Hz) — AirSim 调用在线程池执行, 避免 msgpackrpc 事件循环冲突"""
    import asyncio as _a
    await websocket.accept()
    print("[WS] Telemetry client connected")

    def _get_telem():
        """在独立线程中查询 AirSim 状态"""
        try:
            from uav_agent.airsim_shared import get_client, get_ground_z, bytes_to_str
            c = get_client()
            if c is None:
                return {"connected": False}
            raw = c.client.call('getMultirotorState', 'Drone1')
            st = bytes_to_str(raw)
            pos = st.get('kinematics_estimated', {}).get('position', {})
            orient = st.get('kinematics_estimated', {}).get('orientation', {})
            ground = get_ground_z(c) or pos.get('z_val', 0)
            return {
                "connected": True,
                "alt": round(ground - pos.get('z_val', 0), 2),
                "x": round(pos.get('x_val', 0), 2),
                "y": round(pos.get('y_val', 0), 2),
                "z": round(pos.get('z_val', 0), 2),
                "landed": st.get('landed_state', 1) == 0,
                "yaw": round(_get_yaw_from_orient(orient), 1),
                "ts": round(time.time(), 3),
            }
        except Exception as e:
            return {"connected": False, "error": str(e)}

    try:
        while True:
            result = await _a.get_running_loop().run_in_executor(_telem_executor, _get_telem)
            await websocket.send_json(result)
            await _a.sleep(0.1)  # ~10Hz
    except WebSocketDisconnect:
        print("[WS] Telemetry client disconnected")


def _get_yaw_from_orient(orient: dict) -> float:
    """四元数 → yaw (度)"""
    import math
    w, x, y, z = orient.get('w_val', 1), orient.get('x_val', 0), orient.get('y_val', 0), orient.get('z_val', 0)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.degrees(math.atan2(siny, cosy)) % 360


@app.websocket("/ws/chat")
async def ws_chat(websocket: WebSocket):
    """WebSocket 双向通信 — 简化版 (使用 code_agent)"""
    await websocket.accept()
    session_id = str(uuid.uuid4())
    await websocket.send_text(json.dumps({
        "type": "system",
        "content": f"会话: {session_id[:8]}",
        "session_id": session_id
    }))

    try:
        while True:
            data = await websocket.receive_text()
            request = json.loads(data)
            user_msg = request.get("message", "")
            if not user_msg.strip():
                continue

            import asyncio
            def _run():
                return run_code_agent_sync(user_msg, session_id)

            result = await asyncio.get_running_loop().run_in_executor(_executor, _run)

            await websocket.send_text(json.dumps({
                "type": "done",
                "content": result.get("reply", "完成")
            }))

    except WebSocketDisconnect:
        print(f"WS断开: {session_id}")
    except Exception as e:
        await websocket.send_text(json.dumps({"type": "error", "content": str(e)}))


# ═══════════════════════════════════════════════
# 启动
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn
    print("=" * 50)
    print(" UAV LangGraph Agent Server")
    print(" REST API:  http://localhost:8001")
    print(" WebSocket: ws://localhost:8001/ws/chat")
    print("=" * 50)
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")
