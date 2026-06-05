"""
任务队列管理器

支持连续任务编排:
  - 新任务追加到队尾
  - 紧急任务插入队首
  - 当前任务完成后自动弹出下一个
  - 队列为空时悬停等待
"""
from typing import List, Optional, Dict, Any
from datetime import datetime


class MissionQueue:
    """
    任务队列管理器

    使用示例:
        mq = MissionQueue()
        mq.add_mission({"intent": "search", "target": "red_car"})
        next_task = mq.get_next()      → dict or None
        result = mq.on_mission_complete()  → {"action": "continue", ...}
    """

    def __init__(self, hover_timeout_s: int = 60):
        self.queue: List[Dict[str, Any]] = []
        self.current: Optional[Dict[str, Any]] = None
        self.completed: List[Dict[str, Any]] = []
        self.uav_is_flying: bool = False
        self.hover_timeout_s: int = hover_timeout_s
        self.created_at: str = datetime.now().isoformat()

    @property
    def pending_count(self) -> int:
        return len(self.queue)

    @property
    def is_empty(self) -> bool:
        return len(self.queue) == 0 and self.current is None

    @property
    def total_completed(self) -> int:
        return len(self.completed)

    def add_mission(self, mission: Dict[str, Any]) -> None:
        """追加任务到队尾"""
        self.queue.append(mission)

    def insert_urgent(self, mission: Dict[str, Any]) -> None:
        """紧急任务插入队首 (如安全相关)"""
        self.queue.insert(0, mission)

    def get_next(self) -> Optional[Dict[str, Any]]:
        """获取并弹出下一个任务"""
        if self.queue:
            self.current = self.queue.pop(0)
            return self.current
        return None

    def on_mission_complete(self, mission_data: Optional[Dict] = None) -> Dict[str, Any]:
        """
        当前任务完成后的处理。

        Returns:
            {"action": "continue", "mission": {...}}  有下一个任务
            {"action": "hover_wait", "timeout_s": 60}  队列空, 悬停等待
        """
        if self.current:
            if mission_data:
                self.current.update(mission_data)
            self.completed.append(self.current)
            self.current = None

        next_mission = self.get_next()
        if next_mission:
            return {"action": "continue", "mission": next_mission}
        else:
            return {"action": "hover_wait", "timeout_s": self.hover_timeout_s}

    def cancel_current(self) -> Optional[Dict]:
        """取消当前任务"""
        if self.current:
            cancelled = self.current
            self.current = None
            return cancelled
        return None

    def clear_queue(self) -> int:
        """清空待执行队列, 返回清掉的数量"""
        count = len(self.queue)
        self.queue.clear()
        return count

    def snapshot(self) -> Dict[str, Any]:
        """获取队列快照 (用于 Agent State)"""
        return {
            "current": self.current,
            "pending_count": len(self.queue),
            "completed_count": len(self.completed),
            "uav_is_flying": self.uav_is_flying,
        }
