"""
任务评估节点 —— 视觉闭环核心

在每个指令执行 + 视觉反馈完成后,
检查当前子任务是否完成, 是否需要进行下一步。

判断依据: vision_status (视觉) + uav_state (遥测)
"""
import math
from ..state import UAVAgentState


MAX_RETRIES = 5  # 单个任务最大重试次数, 防止无限循环

async def mission_evaluator_node(state: UAVAgentState, llm=None) -> UAVAgentState:
    """
    评估当前任务完成状态。

    在 State 中设置:
      - mission_status: "task_done" | "all_done" | "retry" | "in_progress"
      - completed_task_ids: 已完成的任务 ID 列表
      - retry_count: 当前任务重试计数
    """
    task_plan = state.get("task_plan", [])
    uav_state = state.get("uav_state", {}) or {}
    vision_status = uav_state.get("vision_status", {}) or {}
    completed_ids = list(state.get("completed_task_ids", []) or [])
    retry_count = state.get("retry_count", 0)

    if not task_plan:
        return {"mission_status": "all_done", "completed_task_ids": completed_ids, "retry_count": 0}

    # 超限保护
    if retry_count >= MAX_RETRIES:
        current_task = task_plan[0]
        return {
            "mission_status": "all_done",
            "completed_task_ids": completed_ids,
            "retry_count": 0,
            "uav_state": {
                **uav_state,
                "mission_eval": {
                    "reason": f"已达最大重试次数({MAX_RETRIES}), 任务终止",
                    "mission_status": "all_done",
                }
            }
        }

    current_task = task_plan[0]
    task_type = current_task.get("type", "")
    task_id = current_task.get("task_id", "")
    params = current_task.get("params", {})
    criteria = current_task.get("completion_criteria", "")

    # ═══════════════════════════════════════════════
    # 按任务类型评估完成状态
    # ═══════════════════════════════════════════════
    task_done = False
    reason = ""

    if task_type == "takeoff":
        target_alt = params.get("altitude_m", 20)
        current_alt = uav_state.get("alt_m", 0) or 0
        if current_alt >= target_alt * 0.9:
            task_done = True
            reason = f"已达目标高度{current_alt:.1f}m"
        else:
            reason = f"爬升中 ({current_alt:.1f}/{target_alt}m)"

    elif task_type == "land":
        alt = uav_state.get("alt_m", 999) or 999
        armed = uav_state.get("armed", True)
        if alt < 1.0 and not armed:
            task_done = True
            reason = "已降落并上锁"
        elif alt < 1.0:
            task_done = True
            reason = "已触地"
        else:
            reason = f"降落中 (高度{alt:.1f}m)"

    elif task_type == "goto_waypoint":
        target_lat = params.get("latitude", 0)
        target_lon = params.get("longitude", 0)
        current_lat = uav_state.get("lat", 0) or 0
        current_lon = uav_state.get("lon", 0) or 0
        dist = _haversine(current_lat, current_lon, target_lat, target_lon)
        threshold = params.get("arrival_radius_m", 5.0)
        if dist < threshold:
            task_done = True
            reason = f"已到达航点 ({dist:.1f}m内)"
        else:
            reason = f"飞往航点中 (距离{dist:.1f}m)"

    elif task_type == "search_pattern":
        if vision_status.get("target_found"):
            task_done = True
            reason = f"发现目标: {vision_status.get('target_color','')} {vision_status.get('target_class','')}"
        else:
            det_count = vision_status.get("detection_count", 0)
            reason = f"搜索中 (当前检测{det_count}个目标)"

    elif task_type == "position_over_target":
        gps = vision_status.get("target_gps")
        if not gps:
            task_done = False
            reason = "等待视觉定位目标..."
        else:
            current_lat = uav_state.get("lat", 0) or 0
            current_lon = uav_state.get("lon", 0) or 0
            dist = _haversine(current_lat, current_lon, gps["lat"], gps["lon"])
            offset = vision_status.get("target_offset_px", {})
            dx = abs(offset.get("dx", 999)) if offset else 999
            dy = abs(offset.get("dy", 999)) if offset else 999
            if dist < 2.0 and dx < 30 and dy < 30:
                task_done = True
                reason = "已精准悬停在目标正上方"
            elif dist < 5.0:
                reason = f"即将到达目标上方 (距离{dist:.1f}m, 像素偏移{dx:.0f},{dy:.0f})"
            else:
                reason = f"飞向目标GPS (距离{dist:.1f}m)"

    elif task_type == "track_target":
        if vision_status.get("target_lost"):
            task_done = False
            reason = "目标丢失, 需重新搜索"
        elif vision_status.get("tracking_ok"):
            hold_time = params.get("hold_time_s", 30)
            task_done = _check_hold_time(task_id, hold_time)
            reason = "跟踪中" if not task_done else f"已完成{hold_time}s跟踪"
        else:
            reason = "等待跟踪锁定..."

    elif task_type == "hover":
        hold_time = params.get("hold_time_s", 5)
        task_done = _check_hold_time(task_id, hold_time)
        reason = f"悬停{'完成' if task_done else '中'}"

    elif task_type == "rtl":
        dist_to_home = uav_state.get("dist_home_m", 999) or 999
        if dist_to_home < 5:
            task_done = True
            reason = "已返回起飞点"
        else:
            reason = f"返航中 (距起飞点{dist_to_home:.0f}m)"

    elif task_type == "orbit":
        task_done = True
        reason = "环绕完成"

    else:
        task_done = True
        reason = f"任务类型'{task_type}'默认完成"

    # ═══════════════════════════════════════════════
    # 状态更新
    # ═══════════════════════════════════════════════
    if task_done and task_id and task_id not in completed_ids:
        completed_ids.append(task_id)

    remaining = [t for t in task_plan if t.get("task_id") not in completed_ids]

    if not remaining:
        mission_status = "all_done"
        retry_count = 0
    elif task_done:
        mission_status = "task_done"
        retry_count = 0
    else:
        mission_status = "retry"
        retry_count += 1

    # 记录评估结果
    prev_state = dict(uav_state)
    prev_state["mission_eval"] = {
        "current_task": task_id,
        "task_type": task_type,
        "task_done": task_done,
        "reason": reason,
        "mission_status": mission_status,
        "remaining_tasks": len(remaining),
    }

    return {
        "uav_state": prev_state,
        "mission_status": mission_status,
        "completed_task_ids": completed_ids,
        "retry_count": retry_count,
    }


# ═══════════════════════════════════════════════
# 辅助函数
# ═══════════════════════════════════════════════
_HOLD_START: dict = {}

def _check_hold_time(task_id: str, required_s: float) -> bool:
    """检查悬停/跟踪持续时间是否达到要求"""
    import time
    now = time.time()
    if task_id not in _HOLD_START:
        _HOLD_START[task_id] = now
        # 清理旧记录
        stale = [k for k in _HOLD_START if now - _HOLD_START[k] > 300]
        for k in stale:
            del _HOLD_START[k]
        return False
    return (now - _HOLD_START[task_id]) >= required_s


def _haversine(lat1, lon1, lat2, lon2) -> float:
    """计算两点间距离 (米)"""
    try:
        lat1, lon1, lat2, lon2 = map(float, [lat1, lon1, lat2, lon2])
    except (TypeError, ValueError):
        return 999.0
    R = 6371000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
