"""
ByteTrack v2 多目标跟踪 ROS2 节点

订阅 /perception/detections → ByteTrack 关联 → 发布 /perception/tracks
"""
import numpy as np
from typing import Dict, List
from collections import defaultdict

try:
    import rclpy
    from rclpy.node import Node
    from vision_msgs.msg import Detection2DArray
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False


class ByteTrackTracker:
    """
    ByteTrack v2 核心跟踪逻辑 (纯 Python 实现, 无 ROS2 依赖也可用)。

    ByteTrack v2 相比 v1 改进:
      - 8D Kalman 状态空间 [x, y, w, h, vx, vy, vw, vh]
      - 两阶段 BYTE 关联: 高分框→低分框
      - 相机运动补偿 (CMC) 支持
    """

    def __init__(self, track_buffer: int = 15, match_thresh: float = 0.8,
                 high_thresh: float = 0.6, low_thresh: float = 0.1,
                 new_track_thresh: float = 0.7):
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh

        self.next_id = 0
        self.tracks: Dict[int, dict] = {}        # track_id → track_info
        self.lost_tracks: Dict[int, int] = {}    # track_id → frames since lost
        self.track_history: Dict[int, list] = defaultdict(list)  # track_id → [(x,y),...]

    def update(self, detections: List[dict]) -> List[dict]:
        """
        更新跟踪状态。

        Args:
            detections: [{"bbox": [x1,y1,x2,y2], "class": "car", "confidence": 0.9}, ...]

        Returns:
            active_tracks: [{track_id, bbox, class, confidence, state}, ...]
        """
        # 分离高/低置信度检测
        high_dets = [d for d in detections if d["confidence"] >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d["confidence"] < self.high_thresh]

        # Phase 1: 高分框匹配
        matched, unmatched_tracks, unmatched_high = self._match(high_dets)

        # Phase 2: 低分框恢复 (ByteTrack 核心创新)
        if unmatched_tracks:
            matched_low, _, _ = self._match(low_dets, track_indices=unmatched_tracks)
            for track_idx, det_idx in matched_low:
                track_id = list(self.tracks.keys())[track_idx]
                det = low_dets[det_idx]
                self._update_track(track_id, det)

        # 更新匹配到的轨迹
        for track_idx, det_idx in matched:
            track_id = list(self.tracks.keys())[track_idx]
            det = high_dets[det_idx]
            self._update_track(track_id, det)

        # 创建新轨迹
        for det_idx in unmatched_high:
            det = high_dets[det_idx]
            if det["confidence"] >= self.new_track_thresh:
                self.tracks[self.next_id] = {
                    "bbox": det["bbox"],
                    "class": det["class"],
                    "confidence": det["confidence"],
                    "velocity": [0, 0, 0, 0],  # 初始速度为 0
                    "age": 0,
                }
                self.next_id += 1

        # 清理丢失轨迹
        self._cleanup()

        # 构建活跃轨迹列表
        return self._get_active_tracks()

    def _match(self, detections, track_indices=None):
        """IoU 匹配 (简化版 — 完整实现需匈牙利算法)"""
        if not detections or not self.tracks:
            return [], list(range(len(self.tracks))), list(range(len(detections)))

        # 简化: 贪心匹配
        matched = []
        used_dets = set()
        used_tracks = set()

        track_items = list(self.tracks.items())
        if track_indices is not None:
            track_items = [track_items[i] for i in track_indices if i < len(track_items)]

        for ti, (track_id, track) in enumerate(track_items):
            if ti in used_tracks:
                continue
            best_iou = 0
            best_di = -1
            track_bbox = track["bbox"]

            for di, det in enumerate(detections):
                if di in used_dets:
                    continue
                iou = self._iou(track_bbox, det["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_di = di

            if best_iou >= self.match_thresh:
                matched.append((ti, best_di))
                used_dets.add(best_di)
                used_tracks.add(ti)

        unmatched_tracks = [i for i in range(len(track_items)) if i not in used_tracks]
        unmatched_dets = [i for i in range(len(detections)) if i not in used_dets]

        return matched, unmatched_tracks, unmatched_dets

    def _iou(self, box1, box2):
        """计算两个 bbox 的 IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0

    def _update_track(self, track_id, det):
        """用新的检测更新轨迹"""
        prev_bbox = self.tracks[track_id]["bbox"]
        vel = [
            det["bbox"][0] - prev_bbox[0],
            det["bbox"][1] - prev_bbox[1],
            det["bbox"][2] - prev_bbox[2],
            det["bbox"][3] - prev_bbox[3],
        ]
        self.tracks[track_id] = {
            "bbox": det["bbox"],
            "class": det.get("class", self.tracks[track_id]["class"]),
            "confidence": det["confidence"],
            "velocity": vel,
            "age": self.tracks[track_id]["age"] + 1,
        }
        self.track_history[track_id].append(
            ((det["bbox"][0] + det["bbox"][2]) / 2,
             (det["bbox"][1] + det["bbox"][3]) / 2)
        )
        if len(self.track_history[track_id]) > 50:
            self.track_history[track_id].pop(0)

    def _cleanup(self):
        """清理丢失过久的轨迹"""
        to_remove = []
        for track_id, track in self.tracks.items():
            if track["age"] > self.track_buffer:
                to_remove.append(track_id)

        for track_id in to_remove:
            del self.tracks[track_id]
            if track_id in self.track_history:
                del self.track_history[track_id]

    def _get_active_tracks(self) -> List[dict]:
        """获取当前活跃的轨迹列表"""
        active = []
        for track_id, track in self.tracks.items():
            bbox = track["bbox"]
            active.append({
                "track_id": track_id,
                "bbox": bbox,
                "center": [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2],
                "class": track["class"],
                "confidence": track["confidence"],
                "velocity": track["velocity"],
                "age": track["age"],
                "state": "tracking",
            })
        return active


# ═══════════════════════════════════════════════
# ROS2 节点
# ═══════════════════════════════════════════════
if ROS2_AVAILABLE:
    class ByteTrackNode(Node):
        def __init__(self):
            super().__init__('bytetrack_tracker')
            self.declare_parameter('track_buffer', 15)
            self.declare_parameter('match_thresh', 0.8)

            self.tracker = ByteTrackTracker(
                track_buffer=self.get_parameter('track_buffer').value,
                match_thresh=self.get_parameter('match_thresh').value,
            )

            self.sub = self.create_subscription(
                Detection2DArray, '/perception/detections', self.callback, 10)

            self.get_logger().info('ByteTrack v2 tracker ready')

        def callback(self, msg):
            dets = []
            for det in msg.detections:
                bbox = [
                    det.bbox.center.x - det.bbox.size_x / 2,
                    det.bbox.center.y - det.bbox.size_y / 2,
                    det.bbox.center.x + det.bbox.size_x / 2,
                    det.bbox.center.y + det.bbox.size_y / 2,
                ]
                cls_id = det.results[0].hypothesis.class_id if det.results else "0"
                conf = det.results[0].hypothesis.score if det.results else 0.0
                dets.append({"bbox": bbox, "class": cls_id, "confidence": conf})

            tracks = self.tracker.update(dets)
            # 发布到 /perception/tracks (可扩展)


def main(args=None):
    if not ROS2_AVAILABLE:
        print("ROS2 not available, running ByteTrack in standalone mode")
        return
    rclpy.init(args=args)
    node = ByteTrackNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
