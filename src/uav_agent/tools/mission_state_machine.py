"""
任务状态机 — 复杂指令→原子步骤序列→逐步执行

VLA Agent 调用此模块将用户高层次目标分解为有序子任务,
每个子任务有前置条件、完成标准和最大重试次数。
执行中严格串行: 步骤N完成后才推进到步骤N+1。
"""
import json
import time
from typing import List, Dict, Optional

# ═══════════════════════════════════════════════
# 任务类型定义 (被 VLA Agent 作为 tool 使用)
# ═══════════════════════════════════════════════

TASK_TEMPLATES = {
    "takeoff": {
        "description": "起飞到指定高度",
        "required_params": ["altitude_m"],
        "completion_check": "alt_m >= altitude_m * 0.9 and armed == true",
        "max_retries": 3,
        "estimated_time_s": 30,
    },
    "land": {
        "description": "降落并上锁",
        "required_params": [],
        "completion_check": "alt_m < 0.5 and armed == false",
        "max_retries": 3,
        "estimated_time_s": 20,
    },
    "goto": {
        "description": "飞向指定GPS位置",
        "required_params": ["lat", "lon", "altitude_m"],
        "completion_check": "distance_to(lat,lon) < 5.0",
        "max_retries": 3,
        "estimated_time_s": 60,
    },
    "search_area": {
        "description": "在区域中搜索目标(视觉检测)",
        "required_params": ["target_class"],
        "optional_params": ["target_color", "radius_m"],
        "completion_check": "vision_status.target_found == true",
        "max_retries": 2,
        "estimated_time_s": 45,
    },
    "position_over_target": {
        "description": "飞到已检测目标的正上方",
        "required_params": ["offset_above_m"],
        "completion_check": "distance_to(target_gps) < 2.0 and vision_offset < 30px",
        "max_retries": 3,
        "estimated_time_s": 30,
    },
    "hover": {
        "description": "原地悬停",
        "required_params": ["duration_s"],
        "completion_check": "elapsed_time >= duration_s",
        "max_retries": 1,
        "estimated_time_s": "duration_s + 5",
    },
    "rtl": {
        "description": "返航到起飞点",
        "required_params": [],
        "completion_check": "distance_to_home < 5.0 and alt_m < 0.5",
        "max_retries": 2,
        "estimated_time_s": 40,
    },
    "track_target": {
        "description": "持续跟踪指定目标",
        "required_params": ["track_id", "duration_s"],
        "completion_check": "elapsed_time >= duration_s and tracking_state == 'tracking'",
        "max_retries": 2,
        "estimated_time_s": "duration_s + 10",
    },
}


class MissionStateMachine:
    """
    任务状态机 — 管理从意图到执行的完整生命周期。

    状态转换:
      pending → running → done / failed / skipped
    """

    def __init__(self):
        self.tasks: List[Dict] = []
        self.current_index: int = 0
        self.session_id: str = ""
        self._task_start_time: float = 0
        self._task_retries: Dict[str, int] = {}

    def decompose(self, intent: str, params: dict) -> List[Dict]:
        """
        将用户意图分解为有序原子任务序列。

        规则:
          - "起飞到X到Y再Z" → [takeoff, goto_X, goto_Y, action_Z]
          - "搜索+飞到上方" → [takeoff(if not armed), search, position_over_target]
          - "自由飞行找出口" → [takeoff, explore_loop...]
        """
        tasks = []
        tid = 0

        def _next_id():
            nonlocal tid; tid += 1; return f"step_{tid:02d}"

        # 检查无人机是否已起飞
        from uav_bridge.ros2_publisher import get_drone_pose
        pose = get_drone_pose()
        alt = pose.get("alt", 0)

        intent = intent.lower().strip()

        # ── 起飞类 ──
        if intent in ("takeoff",):
            tasks.append({
                "task_id": _next_id(),
                "type": "takeoff",
                "params": {"altitude_m": params.get("altitude_m", 10)},
                "status": "pending",
            })

        # ── 降落类 ──
        elif intent in ("land",):
            tasks.append({
                "task_id": _next_id(),
                "type": "land",
                "params": {},
                "status": "pending",
            })

        # ── 返航类 ──
        elif intent in ("rtl", "return_home", "return_to_launch"):
            tasks.append({
                "task_id": _next_id(),
                "type": "rtl",
                "params": {},
                "status": "pending",
            })

        # ── 航点飞行 ──
        elif intent in ("goto", "goto_waypoint"):
            tasks.append({
                "task_id": _next_id(),
                "type": "goto",
                "params": {
                    "lat": params.get("lat", 47.39775),
                    "lon": params.get("lon", 8.54561),
                    "altitude_m": params.get("altitude_m", 20),
                    "speed_ms": params.get("speed_ms", 8),
                },
                "status": "pending",
            })

        # ── 视觉搜索+飞到目标上方 ──
        elif intent in ("goto_visual_target", "search_and_position"):
            # 如果未起飞, 先起飞到搜索高度 (15m, 刚好看清地面物体)
            if alt < 2:
                tasks.append({
                    "task_id": _next_id(),
                    "type": "takeoff",
                    "params": {"altitude_m": 15},
                    "status": "pending",
                })
            tasks.append({
                "task_id": _next_id(),
                "type": "search_area",
                "params": {
                    "target_class": params.get("target_class", ""),
                    "target_color": params.get("target_color", ""),
                },
                "status": "pending",
            })
            tasks.append({
                "task_id": _next_id(),
                "type": "position_over_target",
                "params": {
                    "offset_above_m": params.get("offset_above_m", 2.0),
                },
                "status": "pending",
            })

        # ── 复合任务 (默认: 起飞 + 搜索 + 定位) ──
        elif intent in ("composite", "patrol", "search"):
            if alt < 2:
                tasks.append({
                    "task_id": _next_id(),
                    "type": "takeoff",
                    "params": {"altitude_m": params.get("altitude_m", 20)},
                    "status": "pending",
                })
            tasks.append({
                "task_id": _next_id(),
                "type": "search_area",
                "params": {
                    "target_class": params.get("target_class", ""),
                    "target_color": params.get("target_color", ""),
                },
                "status": "pending",
            })

        # ── 未知意图: 创建单步任务, 交由 LLM 自行处理 ──
        else:
            tasks.append({
                "task_id": _next_id(),
                "type": "custom",
                "params": params,
                "status": "pending",
                "user_instruction": f"意图={intent}, 请自行决定如何执行",
            })

        self.tasks = tasks
        self.current_index = 0
        self._task_start_time = time.time()
        self._task_retries = {}
        return tasks

    @property
    def current_task(self) -> Optional[Dict]:
        if self.current_index < len(self.tasks):
            return self.tasks[self.current_index]
        return None

    @property
    def is_complete(self) -> bool:
        return self.current_index >= len(self.tasks)

    def advance(self):
        """推进到下一个子任务"""
        self.current_index += 1
        self._task_start_time = time.time()
        self._task_retries = {}

    def check_progress(self, uav_state: dict, vision_status: dict) -> Dict:
        """
        检查当前任务进度。

        Returns:
            {"status": "done"|"running"|"failed"|"retry", "reason": str, "next_action": str}
        """
        task = self.current_task
        if not task:
            return {"status": "all_done", "reason": "所有任务已完成"}

        task_type = task.get("type", "")
        task_id = task.get("task_id", "")
        params = task.get("params", {})

        # 重试计数
        retries = self._task_retries.get(task_id, 0)

        # ── 各类型任务完成判断 ──
        done = False
        reason = ""

        if task_type == "takeoff":
            target = params.get("altitude_m", 10)
            current = uav_state.get("alt_m", 0) or 0
            armed = uav_state.get("armed", False)
            if current >= target * 0.9 and armed:
                done = True
                reason = f"已到达 {current:.1f}m"
            elif armed:
                reason = f"爬升中 ({current:.1f}/{target}m)"
            else:
                reason = "等待解锁"

        elif task_type == "land":
            alt = uav_state.get("alt_m", 999) or 999
            armed = uav_state.get("armed", True)
            if alt < 0.5 and not armed:
                done = True
                reason = "已降落"
            else:
                reason = f"降落中 (高度 {alt:.1f}m)"

        elif task_type == "goto":
            target_lat = params.get("lat", 0)
            target_lon = params.get("lon", 0)
            lat = uav_state.get("lat", 0) or 0
            lon = uav_state.get("lon", 0) or 0
            dist = _haversine(lat, lon, target_lat, target_lon)
            if dist < 5.0:
                done = True
                reason = f"已到达 (距离 {dist:.1f}m)"
            else:
                reason = f"飞行中 (距离 {dist:.1f}m)"

        elif task_type == "search_area":
            if vision_status.get("target_found"):
                done = True
                reason = f"发现目标: {vision_status.get('target_color','')} {vision_status.get('target_class','')}"
            else:
                reason = f"搜索中 (已检测 {vision_status.get('detection_count',0)} 个物体)"

        elif task_type == "position_over_target":
            gps = vision_status.get("target_gps")
            if not gps:
                reason = "等待目标定位"
            else:
                lat = uav_state.get("lat", 0) or 0
                lon = uav_state.get("lon", 0) or 0
                dist = _haversine(lat, lon, gps["lat"], gps["lon"])
                offset = vision_status.get("target_offset_px", {})
                dx = abs(offset.get("dx", 999)) if offset else 999
                if dist < 2.0 and dx < 30:
                    done = True
                    reason = "已悬停在目标正上方"
                else:
                    reason = f"接近目标 (距离 {dist:.1f}m, 偏移 {dx:.0f}px)"

        elif task_type == "hover":
            elapsed = time.time() - self._task_start_time
            required = params.get("duration_s", 5)
            if elapsed >= required:
                done = True
                reason = f"悬停 {required}s 完成"
            else:
                reason = f"悬停中 ({elapsed:.0f}/{required}s)"

        elif task_type == "rtl":
            alt = uav_state.get("alt_m", 999) or 999
            if alt < 0.5:
                done = True
                reason = "已返航降落"
            else:
                reason = "返航中"

        elif task_type == "track_target":
            elapsed = time.time() - self._task_start_time
            required = params.get("duration_s", 30)
            if elapsed >= required:
                done = True
                reason = f"跟踪 {required}s 完成"
            elif vision_status.get("target_lost"):
                reason = "目标丢失, 需重新搜索"
                retries += 1  # 触发重试
            else:
                reason = f"跟踪中 ({elapsed:.0f}/{required}s)"

        else:  # custom or unknown
            done = True
            reason = "自定义任务(交由LLM判断)"

        # ── 超时保护: 单任务超过 120s 强制完成 ──
        elapsed = time.time() - self._task_start_time
        if elapsed > 120 and not done:
            done = True
            reason = f"超时 ({elapsed:.0f}s), 跳过此步骤"

        # ── 返回状态 ──
        if done:
            return {"status": "done", "reason": reason}
        elif retries >= 3:
            return {"status": "failed", "reason": f"已达最大重试次数: {reason}"}
        else:
            self._task_retries[task_id] = retries
            return {"status": "running", "reason": reason}

    def to_prompt_context(self) -> str:
        """生成供 VLA LLM 理解的当前任务状态文本"""
        if not self.tasks:
            return "无待执行任务"

        lines = ["## 任务序列 (逐步骤执行)"]
        for i, t in enumerate(self.tasks):
            marker = "→" if i == self.current_index else "✓" if i < self.current_index else "·"
            status = t.get("status", "pending")
            ttype = t.get("type", "?")
            params = json.dumps(t.get("params", {}), ensure_ascii=False)
            lines.append(f"  {marker} [{ttype}] {params}  ({status})")

        current = self.current_task
        if current:
            lines.append(f"\n**当前步骤**: {current['type']} — 参数: {json.dumps(current.get('params', {}), ensure_ascii=False)}")
        else:
            lines.append("\n**所有步骤已完成**")

        return "\n".join(lines)


# ═══════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════

def _haversine(lat1, lon1, lat2, lon2) -> float:
    """计算两点间距离(米)"""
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
