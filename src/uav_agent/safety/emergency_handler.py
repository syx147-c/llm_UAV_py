"""
应急处理模块

处理无人机紧急情况:
  - 低电量
  - 通信丢失
  - 地理围栏违反
  - 用户紧急停止
"""
from typing import Dict, Optional
from enum import Enum


class EmergencyLevel(Enum):
    NONE = 0
    WARNING = 1      # 需要提醒但可继续
    CAUTION = 2      # 需要尽快处理
    CRITICAL = 3     # 立即返航/降落
    MAYDAY = 4       # 立即停桨 (极端情况)


EMERGENCY_RESPONSES: Dict[str, dict] = {
    "battery_low": {
        "level": EmergencyLevel.CAUTION,
        "action": "rtl",
        "message": "电池电量低, 自动返航",
        "auto_execute": True,
    },
    "battery_critical": {
        "level": EmergencyLevel.CRITICAL,
        "action": "land",
        "message": "电池电量严重不足, 立即降落",
        "auto_execute": True,
    },
    "geo_fence_breach": {
        "level": EmergencyLevel.CRITICAL,
        "action": "hover_and_rtl",
        "message": "地理围栏违规, 悬停后返航",
        "auto_execute": True,
    },
    "communication_loss": {
        "level": EmergencyLevel.CRITICAL,
        "action": "rtl",
        "message": "通信中断, 自动返航 (PX4 failsafe)",
        "auto_execute": True,
    },
    "user_emergency_stop": {
        "level": EmergencyLevel.MAYDAY,
        "action": "emergency_land",
        "message": "用户紧急停止",
        "auto_execute": True,
    },
    "wind_too_strong": {
        "level": EmergencyLevel.WARNING,
        "action": "warn_user",
        "message": "风速过大, 建议返航",
        "auto_execute": False,
    },
    "vision_pipeline_failure": {
        "level": EmergencyLevel.WARNING,
        "action": "hover",
        "message": "视觉管道故障, 悬停等待",
        "auto_execute": True,
    },
}


async def handle_emergency(emergency_type: str, drone) -> Optional[str]:
    """
    执行应急响应动作。

    Args:
        emergency_type: 紧急类型 (对应 EMERGENCY_RESPONSES 的 key)
        drone: MAVSDK System 实例

    Returns:
        执行结果描述, None 表示不需要自动执行
    """
    resp = EMERGENCY_RESPONSES.get(emergency_type)
    if not resp:
        return f"未知紧急类型: {emergency_type}"

    if not resp["auto_execute"]:
        return resp["message"]

    action = resp["action"]

    try:
        if action == "rtl":
            await drone.action.return_to_launch()
            return f"RTL: {resp['message']}"

        elif action == "land":
            await drone.action.land()
            return f"LAND: {resp['message']}"

        elif action == "hover_and_rtl":
            from mavsdk.offboard import VelocityNedYaw
            await drone.offboard.set_velocity_ned(VelocityNedYaw(0, 0, 0, 0))
            import asyncio
            await asyncio.sleep(2.0)
            await drone.action.return_to_launch()
            return f"HOVER+RTL: {resp['message']}"

        elif action == "emergency_land":
            await drone.action.land()
            return f"EMERGENCY LAND: {resp['message']}"

        elif action == "hover":
            from mavsdk.offboard import VelocityNedYaw
            await drone.offboard.set_velocity_ned(VelocityNedYaw(0, 0, 0, 0))
            return f"HOVER: {resp['message']}"

        elif action == "warn_user":
            return resp["message"]

        return f"已执行: {resp['message']}"

    except Exception as e:
        return f"应急处理失败: {e}"
