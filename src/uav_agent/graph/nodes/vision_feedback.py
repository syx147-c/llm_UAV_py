"""
视觉反馈闭环节点

从 VisionBridge 共享缓存读取最新检测/跟踪结果,
更新 Agent 对当前任务进度的认知。

感知→决策闭环: Agent 发指令后, 通过此节点判断任务是否完成/需要调整。
"""
from ..state import UAVAgentState


async def vision_feedback_node(state: UAVAgentState, llm=None) -> UAVAgentState:
    """
    从 ros2_publisher 全局缓存读取检测结果,
    提取目标 GPS 坐标、像素偏移、颜色等信息。
    """
    try:
        from uav_bridge.ros2_subscriber import (
            get_latest_detections, get_latest_tracking_status, get_latest_depth_map
        )
        detections = get_latest_detections()
        track_status = get_latest_tracking_status()
        depth_map = get_latest_depth_map()
    except Exception:
        detections = []
        track_status = {}
        depth_map = None

    current_task = None
    task_plan = state.get("task_plan", [])
    if task_plan:
        current_task = task_plan[0]

    vision_status = {
        "detection_count": len(detections),
        "tracking_state": track_status.get("state", "N/A"),
        "depth_available": depth_map is not None,
    }

    if current_task:
        task_type = current_task.get("type", "")
        params = current_task.get("params", {})

        if task_type in ("search_pattern", "position_over_target"):
            target_class = params.get("target_class", "")
            target_color = params.get("target_color", "")
            matches = [
                d for d in detections
                if (not target_class or d.get("class") == target_class)
            ]
            if target_color:
                matches = [d for d in matches if d.get("color") == target_color]

            if matches:
                best = max(matches, key=lambda d: d.get("confidence", 0))
                vision_status["target_found"] = True
                vision_status["target_bbox"] = best.get("bbox")
                vision_status["target_depth_m"] = best.get("depth_m")
                vision_status["target_track_id"] = best.get("track_id")
                vision_status["target_confidence"] = best.get("confidence")
                vision_status["target_color"] = best.get("color", "unknown")
                vision_status["target_class"] = best.get("class", "unknown")
                vision_status["target_gps"] = best.get("gps")
                vision_status["target_offset_px"] = best.get("offset_px")
            else:
                vision_status["target_found"] = False

        elif task_type == "track_target":
            ts = track_status.get("state", "")
            if ts == "lost":
                vision_status["target_lost"] = True
            elif ts == "tracking":
                vision_status["tracking_ok"] = True
                prio_tid = track_status.get("priority_track_id")
                if prio_tid is not None:
                    for d in detections:
                        if d.get("track_id") == prio_tid:
                            vision_status["target_depth_m"] = d.get("depth_m")
                            vision_status["target_gps"] = d.get("gps")
                            vision_status["target_offset_px"] = d.get("offset_px")
                            break

    prev_state = state.get("uav_state", {}) or {}
    prev_state["vision_status"] = vision_status

    feedback_parts = []
    if detections:
        classes = set(d.get("class", "?") for d in detections[:5])
        colors = [d.get("color", "") for d in detections[:5] if d.get("color") not in ("unknown", "", None)]
        desc = ", ".join(
            f"{c.get('color','')} {d}".strip()
            for d, c in zip(classes, [{}] * len(classes))
        ) if colors else ", ".join(classes)
        feedback_parts.append(f"检测:{len(detections)}目标 [{desc}]")
    if track_status.get("state"):
        feedback_parts.append(f"跟踪:{track_status['state']}")
    if vision_status.get("target_found"):
        gps = vision_status.get("target_gps")
        depth = vision_status.get("target_depth_m")
        offset = vision_status.get("target_offset_px")
        fb = f"发现目标("
        if vision_status.get("target_color"):
            fb += f"{vision_status['target_color']} "
        fb += f"{vision_status.get('target_class','?')}"
        if depth:
            fb += f", 深度{depth}m"
        if offset:
            fb += f", 偏移({offset.get('dx',0):.0f},{offset.get('dy',0):.0f})px"
        if gps:
            fb += f", GPS({gps['lat']:.5f},{gps['lon']:.5f})"
        fb += ")"
        feedback_parts.append(fb)

    return {
        "uav_state": prev_state,
    }
