"""
环境记忆系统 — 持久化无人机探索过的物体位置, 逐步构建语义地图

每次全景扫描后自动更新, LLM 可通过 get_known_objects() 查询已知物体。
"""
import json, os, threading
from pathlib import Path
from typing import Optional

_MEMORY_FILE = None
_MEMORY = {}  # {"喷泉": [{"direction": "东北", "x": 50.0, "y": 30.0, "alt": 0, "yaw": 45, "confidence": 0.8, "time": "..."}, ...]}
_LOCK = threading.Lock()


def _get_memory_path() -> str:
    global _MEMORY_FILE
    if _MEMORY_FILE is None:
        cache_dir = Path(__file__).resolve().parents[2] / ".cache"
        cache_dir.mkdir(exist_ok=True)
        _MEMORY_FILE = str(cache_dir / "environment_memory.json")
    return _MEMORY_FILE


def load_memory():
    """从磁盘加载环境记忆"""
    global _MEMORY
    fpath = _get_memory_path()
    if os.path.exists(fpath):
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                _MEMORY = json.load(f)
        except Exception:
            _MEMORY = {}
    return _MEMORY


def save_memory():
    """持久化环境记忆到磁盘"""
    global _MEMORY
    try:
        with open(_get_memory_path(), 'w', encoding='utf-8') as f:
            json.dump(_MEMORY, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def update_from_scan(scan_result: dict, drone_x: float = 0.0, drone_y: float = 0.0,
                     drone_alt: float = 0.0, drone_yaw: float = 0.0):
    """
    从全景扫描结果更新环境记忆。

    Args:
        scan_result: panoramic_scan() 的返回结果
        drone_x, drone_y: 无人机当前 NED 坐标
        drone_alt: 无人机高度
        drone_yaw: 无人机当前偏航角
    """
    global _MEMORY, _LOCK
    import time as _time
    ts = _time.strftime("%H:%M:%S")

    with _LOCK:
        for item in scan_result.get("summary", []):
            name = item["name"]
            direction = item["direction"]
            yaw = item["yaw"]
            count = item.get("count", 1)

            # 跳过天空等无意义物体
            if name in ("sky", "天空", "rock"):
                continue

            if name not in _MEMORY:
                _MEMORY[name] = []

            # 检查是否已记录过该方向的该物体
            exists = False
            for entry in _MEMORY[name]:
                if entry["direction"] == direction:
                    entry["count"] = max(entry.get("count", 1), count)
                    entry["confidence"] = max(entry.get("confidence", 0), 0.5)
                    entry["time"] = ts
                    exists = True
                    break

            if not exists:
                # 粗略估算物体位置 (基于无人机位置 + 方向)
                import math
                dist_est = drone_alt * 1.5  # 粗略斜距估算
                obj_yaw_rad = math.radians(yaw)
                obj_x = drone_x + dist_est * math.cos(obj_yaw_rad)
                obj_y = drone_y + dist_est * math.sin(obj_yaw_rad)

                _MEMORY[name].append({
                    "direction": direction,
                    "yaw": yaw,
                    "count": count,
                    "x_est": round(obj_x, 1),
                    "y_est": round(obj_y, 1),
                    "confidence": 0.5,
                    "first_seen": ts,
                    "time": ts,
                })

    save_memory()
    print(f"[记忆] 已更新环境记忆: {len(_MEMORY)} 种物体")


def get_known_objects() -> dict:
    """获取所有已知物体的记忆"""
    global _MEMORY, _LOCK
    with _LOCK:
        return dict(_MEMORY)


def get_memory_summary() -> str:
    """生成环境记忆摘要, 注入 LLM prompt"""
    global _MEMORY, _LOCK
    with _LOCK:
        if not _MEMORY:
            return ""
        lines = ["# 环境记忆 (已探索的物体)"]
        for name, entries in _MEMORY.items():
            dirs = ", ".join(f"{e['direction']}({e.get('count',1)}个)" for e in entries[:3])
            lines.append(f"- {name}: {dirs}")
        return "\n".join(lines)


def forget_object(name: str):
    """遗忘特定物体"""
    global _MEMORY, _LOCK
    with _LOCK:
        _MEMORY.pop(name, None)
    save_memory()


def clear_memory():
    """清空所有环境记忆"""
    global _MEMORY, _LOCK
    with _LOCK:
        _MEMORY = {}
    save_memory()
    print("[记忆] 已清空")


# 模块加载时从磁盘恢复
load_memory()
