"""
遥测更新节点 (AirSim 版)

从 AirSim RPC 获取最新无人机状态, 更新 State.uav_state + 共享缓存。
"""
from ..state import UAVAgentState


async def telemetry_update_node(state: UAVAgentState, llm=None) -> UAVAgentState:
    """拉取 AirSim 遥测, 填充 State.uav_state + 共享缓存。"""
    try:
        from uav_agent.tools.flight_tools import get_drone_telemetry
        t = get_drone_telemetry()
    except Exception:
        return {"uav_state": state.get("uav_state", {})}

    telemetry = {
        "lat": t.get("lat", 0),
        "lon": t.get("lon", 0),
        "alt_m": t.get("alt", 0),
        "alt": t.get("alt", 0),
        "battery": t.get("battery", 100),
        "mode": t.get("mode", "SIMPLEFLIGHT"),
        "armed": t.get("armed", False),
        "connected": t.get("connected", False),
        "vx_ms": 0.0,
        "vy_ms": 0.0,
        "vz_ms": 0.0,
        "yaw_deg": 0.0,
    }

    # 同步到共享缓存 (供 VLA 工具和 vision_bridge 使用)
    try:
        from uav_bridge.ros2_publisher import update_drone_telemetry
        update_drone_telemetry(telemetry)
    except Exception:
        pass

    return {"uav_state": telemetry}
