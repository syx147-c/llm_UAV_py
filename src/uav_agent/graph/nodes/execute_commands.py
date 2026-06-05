"""
指令执行节点 (AirSim 版)

将 LLM 生成的 JSON 指令映射到 AirSim API 调用。
"""
import asyncio
from typing import List, Dict, Any

from langchain_core.messages import AIMessage

from ..state import UAVAgentState


def _get_client():
    import cosysairsim as airsim
    c = airsim.MultirotorClient()
    c.confirmConnection()
    return c


async def execute_commands_node(state: UAVAgentState, llm=None) -> UAVAgentState:
    """执行 AirSim 指令序列。"""
    commands = state.get("final_commands", [])
    if not commands:
        return {"current_mission_done": True, "messages": []}

    c = _get_client()
    try:
        c.enableApiControl(True)
    except Exception:
        pass

    results: List[Dict[str, Any]] = []

    for cmd in commands:
        cmd_name = cmd.get("cmd", "")
        args = cmd.get("args", {})
        expect = cmd.get("expect", "")

        try:
            result = await _execute_single(c, cmd_name, args, state)
            results.append({
                "cmd": cmd_name, "status": "ok",
                "detail": expect or result or "done"
            })
        except Exception as e:
            results.append({
                "cmd": cmd_name, "status": "error",
                "detail": str(e)[:80]
            })

    all_ok = all(r["status"] == "ok" for r in results)
    details = " | ".join(r["detail"] for r in results if r.get("detail"))

    return {
        "current_mission_done": all_ok,
        "messages": [AIMessage(content=details or ("完成" if all_ok else "部分失败"))]
    }


async def _execute_single(drone, cmd_name: str, args: dict, state: UAVAgentState = None) -> str:
    """执行单个 AirSim 指令, 返回描述文本"""
    import asyncio as _asyncio

    if cmd_name == "mavsdk_takeoff":
        alt = args.get("altitude_m", 20)
        drone.enableApiControl(True)
        drone.armDisarm(True)
        import time as _t
        z0 = drone.getMultirotorState().kinematics_estimated.position.z_val
        drone.takeoffAsync(10).join()
        await _asyncio.sleep(1)
        drone.moveByVelocityZAsync(0, 0, -3.0, alt / 3.0 + 5).join()
        pos = drone.getMultirotorState().kinematics_estimated.position
        actual = -(pos.z_val - z0)
        if actual < alt * 0.8:
            drone.moveToZAsync(z0 - alt, 2, 10).join()
            pos = drone.getMultirotorState().kinematics_estimated.position
            actual = -(pos.z_val - z0)
        return f"起飞至{actual:.1f}m (目标{alt}m)"

    elif cmd_name == "mavsdk_goto":
        lat = args["lat"]
        lon = args["lon"]
        alt = args.get("alt", 20)
        speed = args.get("speed_ms", 8)
        drone.moveToGPSAsync(lat, lon, -alt, speed, 60).join()
        return f"飞往({lat:.4f},{lon:.4f})@{alt}m"

    elif cmd_name == "mavsdk_land":
        drone.landAsync(15).join()
        return "降落"

    elif cmd_name == "mavsdk_rtl":
        drone.goHomeAsync(30).join()
        return "返航"

    elif cmd_name == "mavsdk_hover":
        dur = args.get("duration_s", 0)
        drone.hoverAsync(int(dur + 5)).join()
        if dur > 0:
            await asyncio.sleep(dur)
        return f"悬停{dur}s" if dur else "悬停"

    elif cmd_name == "mavsdk_set_velocity":
        vx = args.get("vx", 0)
        vy = args.get("vy", 0)
        vz = args.get("vz", 0)
        dur = min(args.get("duration_s", 1), 10)
        drone.moveByVelocityAsync(vx, vy, vz, dur).join()
        return "速度控制"

    elif cmd_name == "mavsdk_set_yaw":
        yaw = args.get("yaw_deg", 0)
        drone.rotateToYawAsync(yaw, 5).join()
        return f"偏航至{yaw}°"

    elif cmd_name == "mavsdk_emergency_stop":
        drone.landAsync(5).join()
        drone.armDisarm(False)
        return "紧急降落"

    elif cmd_name == "mavsdk_trigger_vision_search":
        target = args.get("target_desc", "")
        color = args.get("target_color", "")
        from uav_bridge.ros2_publisher import publish_search_command
        publish_search_command(target_class=target, target_color=color)
        return f"搜索目标: {target}"

    elif cmd_name == "mavsdk_trigger_vision_track":
        track_id = args.get("target_id", 0)
        from uav_bridge.ros2_publisher import publish_track_command
        publish_track_command(track_id)
        return f"跟踪目标 #{track_id}"

    elif cmd_name == "mavsdk_goto_detection":
        vs = (state.get("uav_state", {}) or {}).get("vision_status", {}) or {}
        gps = vs.get("target_gps")
        if not gps:
            raise ValueError("无目标GPS坐标")
        offset = args.get("offset_above_m", 2.0)
        lat, lon = gps["lat"], gps["lon"]
        alt = gps.get("alt", 20.0) + offset
        speed = args.get("speed_ms", 5)
        drone.moveToGPSAsync(lat, lon, -alt, speed, 60).join()
        return f"飞至目标上方+{offset}m ({lat:.5f},{lon:.5f})@{alt}m"

    elif cmd_name == "mavsdk_center_on_target":
        vs = (state.get("uav_state", {}) or {}).get("vision_status", {}) or {}
        offset = vs.get("target_offset_px")
        if not offset:
            raise ValueError("无目标像素偏移数据")
        timeout_s = args.get("timeout_s", 30)
        deadband_px = args.get("deadband_px", 25)
        kp = args.get("kp", 0.02)
        max_vel = args.get("max_vel_ms", 3.0)

        t0 = asyncio.get_event_loop().time()
        while (asyncio.get_event_loop().time() - t0) < timeout_s:
            dx, dy = offset.get("dx", 0), offset.get("dy", 0)
            if abs(dx) < deadband_px and abs(dy) < deadband_px:
                break
            vx = max(-max_vel, min(max_vel, kp * dx))
            vy = max(-max_vel, min(max_vel, -kp * dy))
            drone.moveByVelocityAsync(vx, vy, 0, 0.3).join()
        drone.moveByVelocityAsync(0, 0, 0, 0.1).join()
        return "已居中于目标上方"

    else:
        raise ValueError(f"未知指令: {cmd_name}")
