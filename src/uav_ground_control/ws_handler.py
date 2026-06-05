"""
WebSocket 实时通信处理器

管理 Agent 步骤流的推送 + 视频帧的 base64 传输。
"""
import json
import asyncio
from typing import Optional, Callable, Dict, Any


class ConsoleWebSocket:
    """
    控制台 WebSocket 管理器。

    维护活跃连接列表, 支持广播消息到所有连接的客户端。
    """

    def __init__(self):
        self.connections: Dict[str, Any] = {}
        self.video_clients: set = set()

    async def register(self, client_id: str, ws) -> None:
        self.connections[client_id] = ws

    async def unregister(self, client_id: str) -> None:
        self.connections.pop(client_id, None)
        self.video_clients.discard(client_id)

    async def broadcast(self, data: dict) -> None:
        """广播消息到所有连接"""
        msg = json.dumps(data)
        dead = []
        for cid, ws in self.connections.items():
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(cid)
        for cid in dead:
            await self.unregister(cid)

    async def send_to(self, client_id: str, data: dict) -> bool:
        """发送给指定客户端"""
        ws = self.connections.get(client_id)
        if ws:
            try:
                await ws.send_text(json.dumps(data))
                return True
            except Exception:
                await self.unregister(client_id)
        return False

    async def broadcast_agent_event(self, node: str, content: str) -> None:
        """广播 Agent 执行步骤"""
        await self.broadcast({
            "type": "agent_event",
            "node": node,
            "content": content,
            "timestamp": asyncio.get_event_loop().time()
        })

    async def broadcast_video_frame(self, frame_b64: str) -> None:
        """广播视频帧 (base64 JPEG)"""
        await self.broadcast({
            "type": "video_frame",
            "image": frame_b64,
            "timestamp": asyncio.get_event_loop().time()
        })

    async def broadcast_uav_telemetry(self, telemetry: dict) -> None:
        """广播遥测数据"""
        await self.broadcast({
            "type": "telemetry",
            "data": telemetry,
            "timestamp": asyncio.get_event_loop().time()
        })
