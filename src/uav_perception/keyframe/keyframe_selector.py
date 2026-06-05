"""
关键帧筛选策略

决定何时将当前帧发送给地面站 VLM 做深度推理。

触发条件:
  1. 事件触发: 新目标出现 / 目标丢失 / 碰撞风险
  2. 固定频率: 每 2 秒兜底
  3. 视觉变化: 与上一关键帧的 perceptual hash 差异 > 阈值
"""
import time
import cv2
import numpy as np
from typing import Optional, List, Tuple


class KeyframeSelector:
    """
    关键帧筛选器

    用法:
        selector = KeyframeSelector(interval_s=2.0, max_per_minute=30)
        should_send, reason = selector.should_send(frame, detections, track_status)
    """

    def __init__(self, interval_s: float = 2.0, max_per_minute: int = 30):
        self.interval_s = interval_s
        self.max_per_minute = max_per_minute

        self.last_send_time: float = 0.0
        self.last_frame_hash: Optional[str] = None
        self.send_timestamps: List[float] = []
        self.hash_diff_threshold: int = 15  # Hamming distance threshold

    def should_send(self, frame: np.ndarray,
                    detections: List[dict],
                    track_status: dict,
                    prev_track_status: Optional[dict] = None) -> Tuple[bool, str]:
        """
        判断当前帧是否应作为关键帧发送。

        Args:
            frame: 当前帧
            detections: 当前检测结果
            track_status: 当前跟踪状态 {"state": "tracking|lost|...", ...}
            prev_track_status: 上一帧跟踪状态 (用于检测变化)

        Returns:
            (should_send, reason)
        """
        now = time.time()

        # ─── 1. 事件触发 ───

        # 1a. 新目标出现
        if prev_track_status is not None:
            prev_count = prev_track_status.get("track_count", 0)
            curr_count = len([d for d in detections if d.get("confidence", 0) > 0.5])
            if curr_count > prev_count and prev_count == 0:
                return True, f"新目标出现 ({curr_count} targets)"

        # 1b. 目标丢失
        if track_status.get("state") == "lost" and prev_track_status and prev_track_status.get("state") == "tracking":
            return True, "目标丢失"

        # 1c. 碰撞风险 (前方障碍物距离 < 阈值)
        obstacles = track_status.get("obstacles", [])
        for obs in obstacles:
            if obs.get("depth_m", 999) < 5.0:  # 5m 内
                return True, f"碰撞风险 (障碍物@{obs['depth_m']:.1f}m)"

        # ─── 2. 固定频率兜底 ───
        if now - self.last_send_time > self.interval_s:
            # 限制频率
            self.send_timestamps = [t for t in self.send_timestamps if now - t < 60]
            if len(self.send_timestamps) < self.max_per_minute:
                self.send_timestamps.append(now)
                self.last_send_time = now
                self.last_frame_hash = self._perceptual_hash(frame)
                return True, "fixed_interval"

        # ─── 3. 视觉变化 ───
        current_hash = self._perceptual_hash(frame)
        if self.last_frame_hash is not None:
            diff = self._hash_diff(self.last_frame_hash, current_hash)
            if diff > self.hash_diff_threshold:
                self.last_frame_hash = current_hash
                return True, f"visual_change (diff={diff})"

        return False, ""

    def _perceptual_hash(self, frame: np.ndarray, hash_size: int = 8) -> str:
        """计算感知哈希 (用于检测场景变化)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (hash_size + 1, hash_size))
        diff = resized[:, 1:] > resized[:, :-1]
        return ''.join(['1' if b else '0' for b in diff.flatten()])

    def _hash_diff(self, h1: str, h2: str) -> int:
        """Hamming distance between two hash strings"""
        return sum(c1 != c2 for c1, c2 in zip(h1, h2))
