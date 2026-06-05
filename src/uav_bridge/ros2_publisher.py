"""
共享状态缓存 (线程安全) — AirSim 版本

Agent 通过此模块获取遥测、检测、跟踪、深度数据。
所有读写由 threading.Lock 保护。
"""
import json
import threading
from typing import Optional, List, Dict, Any


_lock = threading.Lock()
_latest_detections: List[Dict] = []
_latest_tracking_status: Dict[str, Any] = {}
_latest_depth_map: Any = None


# ═══════════════════════════════════════════════
# 检测/跟踪/深度缓存
# ═══════════════════════════════════════════════

def publish_search_command(target_class: str = "",
                           target_color: str = "") -> None:
    with _lock:
        global _latest_tracking_status
        _latest_tracking_status = {
            "command": "search",
            "target_class": target_class,
            "target_color": target_color,
            "state": "searching",
        }


def publish_track_command(target_id: int) -> None:
    with _lock:
        global _latest_tracking_status
        _latest_tracking_status = {
            "command": "track",
            "target_id": target_id,
            "state": "tracking",
        }


def update_detections(detections: list) -> None:
    with _lock:
        global _latest_detections
        _latest_detections = list(detections)


def update_tracking_status(status: dict) -> None:
    with _lock:
        global _latest_tracking_status
        _latest_tracking_status = dict(status)


def update_depth_map(depth_map) -> None:
    with _lock:
        global _latest_depth_map
        _latest_depth_map = depth_map


def get_latest_detections() -> list:
    with _lock:
        return list(_latest_detections)


def get_latest_tracking_status() -> dict:
    with _lock:
        return dict(_latest_tracking_status)


def get_latest_depth_map():
    with _lock:
        return _latest_depth_map


# ═══════════════════════════════════════════════
# 遥测 (委托给 AirSim flight_tools)
# ═══════════════════════════════════════════════

def get_drone_telemetry() -> dict:
    """获取完整遥测 (从 AirSim 缓存)"""
    from uav_agent.tools.flight_tools import get_drone_telemetry as _get
    return _get()


def get_drone_pose() -> dict:
    """兼容旧 API"""
    return get_drone_telemetry()
