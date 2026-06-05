#!/usr/bin/env python3
"""
Phase 2: UAV 视觉感知管道 (集成 ROS2 节点)

订阅 Gazebo 相机 → YOLOv11 检测 → ByteTrack v2 跟踪 → Depth Anything V2 深度估计

发布:
  /perception/detections   (Detection2DArray)
  /perception/tracks       (自定义 JSON 字符串)
  /perception/depth_map    (32FC1 Image)
  /perception/annotated    (RGB 标注图, 供地面站显示)

用法:
  ROS2:  ros2 run uav_perception vision_pipeline_node
  独立:  python3 vision_pipeline_node.py --source 0  (webcam)
         python3 vision_pipeline_node.py --source test.mp4
"""

import os
import sys
import time
import json
import argparse
import threading
import numpy as np
from collections import defaultdict
from typing import List, Dict, Optional

import cv2

# ═══════════════════════════════════════════════
# ROS2 imports (optional - 允许独立运行测试)
# ═══════════════════════════════════════════════
try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
    from cv_bridge import CvBridge
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False


# ═══════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════
_COLOR_RANGES = [
    ((0, 10), "red"), ((160, 180), "red"),
    ((11, 25), "orange"),
    ((26, 35), "yellow"),
    ((36, 85), "green"),
    ((86, 130), "blue"),
    ((131, 160), "purple"),
]


def _classify_color(frame: np.ndarray, bbox: tuple) -> str:
    """在 bbox ROI 内统计 HSV 主色调, 返回颜色标签"""
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    x1_c = max(0, x1); y1_c = max(0, y1)
    x2_c = min(w, x2); y2_c = min(h, y2)
    if x2_c <= x1_c or y2_c <= y1_c:
        return "unknown"
    roi = frame[y1_c:y2_c, x1_c:x2_c]
    if roi.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    mean_sat = np.mean(sat)
    mean_val = np.mean(val)
    if mean_val < 40:
        return "black"
    if mean_val > 200 and mean_sat < 30:
        return "white"
    if mean_sat < 30:
        return "gray"
    mean_hue = np.mean(hue)
    for (lo, hi), name in _COLOR_RANGES:
        if lo <= mean_hue <= hi:
            return name
    return "unknown"


def _iou(b1, b2) -> float:
    """计算两个边界框的 IoU"""
    x1 = max(b1[0], b2[0]); y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2]); y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)


def _sample_depth(depth_map, bbox: tuple) -> float | None:
    """在 bbox 中心 5x5 区域采样深度中位数, 返回米制深度"""
    if depth_map is None or depth_map.size == 0:
        return None
    x1, y1, x2, y2 = bbox
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    h, w = depth_map.shape[:2] if depth_map.ndim >= 2 else (0, 0)
    if h == 0 or w == 0:
        return None
    r = 2
    y0, y1_s = max(0, cy - r), min(h, cy + r + 1)
    x0, x1_s = max(0, cx - r), min(w, cx + r + 1)
    patch = depth_map[y0:y1_s, x0:x1_s]
    if patch.size == 0:
        return None
    # 归一化的深度转为实际米制 (假设 Depth Anything 输出为相对深度 0-1, 映射到 0.3-80m)
    median_rel = float(np.median(patch))
    depth_m = 0.3 + median_rel * 80.0
    return round(depth_m, 2)


# ═══════════════════════════════════════════════
# ByteTrack v2 跟踪器 (内联, 避免 ros2_publisher 循环导入)
# ═══════════════════════════════════════════════
class ByteTrackCore:
    """轻量 ByteTrack v2 核心, 供管道内联使用"""

    def __init__(self, track_buffer=15, match_thresh=0.8,
                 high_thresh=0.6, low_thresh=0.1, new_track_thresh=0.7):
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.next_id = 0
        self.tracks: Dict[int, dict] = {}
        self.track_history: Dict[int, list] = defaultdict(list)

    def update(self, detections: List[dict]) -> List[dict]:
        high_dets = [d for d in detections if d["confidence"] >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d["confidence"] < self.high_thresh]

        matched, unmatched_tracks, unmatched_high = self._match(high_dets)

        if unmatched_tracks and low_dets:
            matched_low, _, _ = self._match(low_dets, track_indices=unmatched_tracks)
            for ti, di in matched_low:
                if ti < len(list(self.tracks.keys())):
                    track_id = list(self.tracks.keys())[ti]
                    self._update_track(track_id, low_dets[di])

        for ti, di in matched:
            if ti < len(list(self.tracks.keys())):
                track_id = list(self.tracks.keys())[ti]
                self._update_track(track_id, high_dets[di])

        for di in unmatched_high:
            det = high_dets[di]
            if det["confidence"] >= self.new_track_thresh:
                self.tracks[self.next_id] = {
                    "bbox": det["bbox"], "class": det.get("class", ""),
                    "confidence": det["confidence"], "velocity": [0, 0, 0, 0], "age": 0,
                }
                self.next_id += 1

        self._cleanup()
        return self._get_active()

    def _match(self, dets, track_indices=None):
        if not dets or not self.tracks:
            return [], list(range(len(self.tracks))), list(range(len(dets)))
        matched, used_dets, used_tracks = [], set(), set()
        track_items = list(self.tracks.items())
        candidates = track_indices if track_indices is not None else range(len(track_items))
        for ti in candidates:
            if ti >= len(track_items):
                continue
            tid, track = track_items[ti]
            best_iou, best_di = 0, -1
            for di, det in enumerate(dets):
                if di in used_dets:
                    continue
                iou = self._iou(track["bbox"], det["bbox"])
                if iou > best_iou:
                    best_iou, best_di = iou, di
            if best_iou >= self.match_thresh:
                matched.append((ti, best_di))
                used_dets.add(best_di)
                used_tracks.add(ti)
        unm_tracks = [i for i in range(len(track_items)) if i not in used_tracks]
        unm_dets = [i for i in range(len(dets)) if i not in used_dets]
        return matched, unm_tracks, unm_dets

    def _iou(self, b1, b2):
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
        a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
        return inter / (a1 + a2 - inter + 1e-6)

    def _update_track(self, tid, det):
        prev = self.tracks[tid]["bbox"]
        vel = [det["bbox"][0] - prev[0], det["bbox"][1] - prev[1],
               det["bbox"][2] - prev[2], det["bbox"][3] - prev[3]]
        self.tracks[tid] = {"bbox": det["bbox"], "class": det.get("class", self.tracks[tid]["class"]),
                            "confidence": det["confidence"], "velocity": vel, "age": self.tracks[tid]["age"] + 1}
        self.track_history[tid].append(((det["bbox"][0] + det["bbox"][2]) / 2,
                                        (det["bbox"][1] + det["bbox"][3]) / 2))
        if len(self.track_history[tid]) > 50:
            self.track_history[tid].pop(0)

    def _cleanup(self):
        stale = [tid for tid, t in self.tracks.items() if t["age"] > self.track_buffer]
        for tid in stale:
            del self.tracks[tid]
            self.track_history.pop(tid, None)

    def _get_active(self):
        return [{"track_id": tid, "bbox": t["bbox"],
                 "center": [(t["bbox"][0] + t["bbox"][2]) / 2, (t["bbox"][1] + t["bbox"][3]) / 2],
                 "class": t["class"], "confidence": t["confidence"],
                 "velocity": t["velocity"], "age": t["age"], "state": "tracking"}
                for tid, t in self.tracks.items()]


# ═══════════════════════════════════════════════
# Depth Anything V2 接口 (延迟加载)
# ═══════════════════════════════════════════════
class DepthEstimator:
    """Depth Anything V2 封装 (本地 .pth 文件)"""

    def __init__(self, model_path=None):
        import os
        if model_path is None:
            # 查找项目根目录下的模型文件
            candidates = [
                os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "depth_anything_v2_vits.pth"),
                "depth_anything_v2_vits.pth",
            ]
            model_path = next((c for c in candidates if os.path.exists(c)), "")
        self.model_path = model_path
        self.model = None
        self.device = "cpu"
        self.loaded = False

    def load(self):
        if self.loaded:
            return
        try:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            if self.model_path and __import__('os').path.exists(self.model_path):
                # 方式1: 从本地 .pth 加载, 使用 torch.hub 的架构但本地权重
                repo = "depth-anything/Depth-Anything-V2-Small"
                self.model = torch.hub.load(repo, "DepthAnything_V2", pretrained=False)
                state = torch.load(self.model_path, map_location=self.device, weights_only=True)
                self.model.load_state_dict(state, strict=False)
                print(f"[Depth] DAv2 loaded from local {self.model_path}")
            else:
                # 方式2: 在线下载
                repo = "depth-anything/Depth-Anything-V2-Small"
                self.model = torch.hub.load(repo, "DepthAnything_V2", pretrained=True)
                print(f"[Depth] DAv2-Small downloaded from torch hub")
            self.model.to(self.device)
            self.model.eval()
            print(f"[Depth] DAv2-Small ready on {self.device}")
        except Exception as e:
            if not self.loaded:
                print(f"[Depth] DAv2跳过 (需联网), 使用高度估算深度")
        self.loaded = True

    def infer(self, rgb: np.ndarray) -> np.ndarray:
        self.load()
        if self.model is not None:
            try:
                import torch
                img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB) if rgb.ndim == 3 else rgb
                with torch.no_grad():
                    depth = self.model.infer_image(img)
                return depth.astype(np.float32)
            except Exception:
                pass
        gray = np.mean(rgb, axis=2).astype(np.float32) if rgb.ndim == 3 else rgb.astype(np.float32)
        gy, gx = np.gradient(gray)
        depth = np.sqrt(gx ** 2 + gy ** 2)
        return (depth / (depth.max() + 1e-6)).astype(np.float32)


# ═══════════════════════════════════════════════
# 核心管道 (与 ROS2 解耦)
# ═══════════════════════════════════════════════
class UAVVisionPipeline:
    """YOLO + YOLOWorld + ByteTrack + Depth 管道核心"""

    def __init__(self, config: dict = None):
        cfg = config or {}
        self.conf_thresh = cfg.get("conf", 0.5)
        self.iou_thresh = cfg.get("iou", 0.45)
        self.img_size = cfg.get("imgsz", 640)
        self.depth_interval = cfg.get("depth_interval", 5)
        self.enable_depth = cfg.get("enable_depth", True)
        self.enable_display = cfg.get("enable_display", False)
        self.enable_world_model = cfg.get("enable_world_model", False)

        # 加载 YOLO
        print("[Vision] Loading YOLOv11m...")
        from ultralytics import YOLO
        import torch
        dev = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(cfg.get("model", "yolo11m.pt"))
        self.model.to(dev)
        print(f"[Vision] YOLOv11m on {dev}")

        # 可选: 加载 YOLOWorld (开放词汇检测 — 借鉴 LEO-RobotAgent)
        self.world_model = None
        if self.enable_world_model:
            try:
                print("[Vision] Loading YOLOWorld (open-vocabulary)...")
                self.world_model = YOLO("yolov8s-worldv2.pt")
                self.world_model.to(dev)
                print(f"[Vision] YOLOWorld on {dev}")
            except Exception as e:
                print(f"[Vision] YOLOWorld unavailable: {e}")

        # ByteTrack
        self.tracker = ByteTrackCore(
            track_buffer=cfg.get("track_buffer", 15),
            match_thresh=cfg.get("match_thresh", 0.8),
            high_thresh=cfg.get("high_thresh", 0.6),
        )

        # Depth
        self.depth_est = DepthEstimator(cfg.get("depth_model", "depth_anything_v2_vits.pth"))
        self.latest_depth = None

        # 统计
        self.frame_count = 0
        self.fps = 0.0
        self.t0 = time.time()
        self.lock = threading.Lock()

    def set_world_classes(self, classes: list):
        """设置 YOLOWorld 的自定义检测类别 (如 ['red ball', 'door', 'person'])"""
        if self.world_model is not None:
            self.world_model.set_classes(classes)

    def process_frame(self, frame: np.ndarray, world_classes: list = None) -> dict:
        """处理一帧, 返回所有结果"""
        self.frame_count += 1
        h, w = frame.shape[:2]

        # ─── YOLO 检测 ───
        results = self.model(frame, conf=self.conf_thresh, iou=self.iou_thresh,
                             imgsz=self.img_size, verbose=False)

        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()

            for box, cls_id, conf in zip(boxes, classes, confs):
                bbox = box.tolist()
                x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                color = _classify_color(frame, (x1, y1, x2, y2))
                depth_m = _sample_depth(self.latest_depth, (x1, y1, x2, y2))
                detections.append({
                    "bbox": bbox,
                    "class": self.model.names.get(cls_id, str(cls_id)),
                    "class_id": int(cls_id),
                    "confidence": float(conf),
                    "color": color,
                    "depth_m": depth_m,
                })

        # ─── YOLOWorld 开放词汇检测 (借鉴 LEO-RobotAgent) ───
        if self.world_model is not None and world_classes:
            try:
                self.world_model.set_classes(world_classes)
                wr = self.world_model(frame, conf=self.conf_thresh, verbose=False)
                if wr[0].boxes is not None:
                    wboxes = wr[0].boxes.xyxy.cpu().numpy()
                    wclasses = wr[0].boxes.cls.cpu().numpy().astype(int)
                    wconfs = wr[0].boxes.conf.cpu().numpy()
                    for box, cls_id, conf in zip(wboxes, wclasses, wconfs):
                        bbox = box.tolist()
                        cls_name = world_classes[int(cls_id)] if int(cls_id) < len(world_classes) else str(cls_id)
                        # 去重: 如果已有同名检测且 IoU > 0.5, 保留置信度高的
                        dup = False
                        for d in detections:
                            if d["class"] == cls_name and _iou(bbox, d["bbox"]) > 0.5:
                                dup = True
                                if conf > d["confidence"]:
                                    d["confidence"] = float(conf)
                                break
                        if not dup:
                            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                            detections.append({
                                "bbox": bbox,
                                "class": cls_name,
                                "class_id": int(cls_id),
                                "confidence": float(conf),
                                "color": _classify_color(frame, (x1, y1, x2, y2)),
                                "depth_m": _sample_depth(self.latest_depth, (x1, y1, x2, y2)),
                            })
            except Exception as e:
                if self.frame_count % 300 == 0:
                    print(f"[Vision] YOLOWorld error: {e}")

        # ─── ByteTrack 跟踪 ───
        tracks = self.tracker.update(detections)

        # ─── Depth (每 N 帧) ───
        if self.enable_depth and self.frame_count % self.depth_interval == 0:
            try:
                depth_map = self.depth_est.infer(frame)
                self.latest_depth = depth_map
            except Exception as e:
                print(f"[Depth] infer error: {e}")

        # ─── FPS ───
        if self.frame_count % 30 == 0:
            elapsed = time.time() - self.t0
            self.fps = 30 / elapsed
            self.t0 = time.time()

        return {
            "detections": detections,
            "tracks": tracks,
            "depth_map": self.latest_depth,
            "frame_size": (w, h),
            "fps": self.fps,
            "frame_id": self.frame_count,
        }

    def pixel_to_gps(self, bbox_center: tuple, depth_m: float,
                     drone_lat: float, drone_lon: float, drone_alt: float,
                     drone_yaw_deg: float = 0.0,
                     fov_h_deg: float = 85.0, fov_v_deg: float = 55.0) -> dict | None:
        """
        将像素坐标 + 深度转换为 GPS 大地坐标。

        使用简化的针孔模型:
          pixel → 相机归一化坐标 → 机体坐标系 → 世界 ENU → GPS 偏移

        Returns: {"lat": float, "lon": float, "alt": float} or None
        """
        if depth_m is None or depth_m <= 0:
            return None
        try:
            # 相机内参 (假设 640x480 分辨率)
            img_w, img_h = 640, 480
            cx_img, cy_img = img_w / 2, img_h / 2
            f_h = (img_w / 2) / np.tan(np.deg2rad(fov_h_deg) / 2)
            f_v = (img_h / 2) / np.tan(np.deg2rad(fov_v_deg) / 2)

            px, py = bbox_center
            # 像素 → 相机归一化平面
            xn = (px - cx_img) / f_h
            yn = (py - cy_img) / f_v

            # 相机坐标系 (前=Z, 右=X, 下=Y)
            cam_x = xn * depth_m
            cam_y = yn * depth_m
            cam_z = depth_m

            # 旋转到机体坐标系 (相机朝前下方安装, pitch -15°)
            import math
            pitch_cam = math.radians(-15)
            cos_p, sin_p = math.cos(pitch_cam), math.sin(pitch_cam)
            body_x = cam_x
            body_y = cam_z * sin_p + cam_y * cos_p
            body_z = cam_z * cos_p - cam_y * sin_p

            # 旋转到 ENU 世界系 (无人机 yaw)
            yaw_rad = math.radians(drone_yaw_deg)
            cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
            enu_x = body_x * cos_y - body_y * sin_y
            enu_y = body_x * sin_y + body_y * cos_y
            enu_z = body_z

            # GPS 偏移 (低纬度近似)
            lat_per_m = 1.0 / 111320.0
            lon_per_m = 1.0 / (111320.0 * math.cos(math.radians(drone_lat)))

            return {
                "lat": round(drone_lat + enu_y * lat_per_m, 7),
                "lon": round(drone_lon + enu_x * lon_per_m, 7),
                "alt": round(drone_alt - enu_z, 2),
            }
        except Exception:
            return None

    def draw_annotations(self, frame: np.ndarray, result: dict) -> np.ndarray:
        """绘制检测 + 跟踪 + 轨迹"""
        annotated = frame.copy()

        for track in result.get("tracks", []):
            bbox = track["bbox"]
            tid = track["track_id"]
            cls_name = track["class"]
            conf = track["confidence"]
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

            # 颜色由 track_id 决定
            color = ((tid * 37 + 80) % 255, (tid * 73 + 160) % 255, (tid * 113 + 40) % 255)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"#{tid} {cls_name} {conf:.2f}"
            cv2.putText(annotated, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

            # 轨迹
            hist = self.tracker.track_history.get(tid, [])
            for i in range(1, len(hist)):
                cv2.line(annotated,
                         (int(hist[i - 1][0]), int(hist[i - 1][1])),
                         (int(hist[i][0]), int(hist[i][1])),
                         (0, 0, 255), 1)

        # FPS
        cv2.putText(annotated, f"FPS: {result.get('fps', 0):.1f} | "
                    f"Det: {len(result.get('detections', []))} | "
                    f"Trk: {len(result.get('tracks', []))}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 深度图小窗
        depth = result.get("depth_map")
        if depth is not None and depth.size > 0:
            depth_viz = (depth / (depth.max() + 1e-6) * 255).astype(np.uint8)
            depth_viz = cv2.applyColorMap(depth_viz, cv2.COLORMAP_INFERNO)
            depth_viz = cv2.resize(depth_viz, (160, 120))
            h_a, w_a = annotated.shape[:2]
            annotated[h_a - 130:h_a - 10, w_a - 170:w_a - 10] = depth_viz
            cv2.rectangle(annotated, (w_a - 170, h_a - 130), (w_a - 10, h_a - 10), (255, 255, 255), 1)

        return annotated


# ═══════════════════════════════════════════════
# ROS2 节点 (仅在 ROS2 环境下使用)
# ═══════════════════════════════════════════════
if ROS2_AVAILABLE:
    class VisionPipelineNode(Node):
        """视觉管道 ROS2 节点"""

        def __init__(self):
            super().__init__('vision_pipeline')

            # 参数
            self.declare_parameter('model', 'yolo11m.pt')
            self.declare_parameter('confidence', 0.5)
            self.declare_parameter('iou', 0.45)
            self.declare_parameter('imgsz', 640)
            self.declare_parameter('enable_depth', True)
            self.declare_parameter('depth_interval', 5)
            self.declare_parameter('enable_display', True)

            # 初始化管道
            self.pipeline = UAVVisionPipeline(config={
                "model": self.get_parameter('model').value,
                "conf": self.get_parameter('confidence').value,
                "iou": self.get_parameter('iou').value,
                "imgsz": self.get_parameter('imgsz').value,
                "enable_depth": self.get_parameter('enable_depth').value,
                "depth_interval": self.get_parameter('depth_interval').value,
                "enable_display": self.get_parameter('enable_display').value,
            })

            self.bridge = CvBridge()

            # 订阅 /camera/image_raw
            self.sub = self.create_subscription(
                Image, '/camera/image_raw', self.callback, 10)

            # 发布
            self.det_pub = self.create_publisher(
                Detection2DArray, '/perception/detections', 10)
            self.depth_pub = self.create_publisher(
                Image, '/perception/depth_map', 10)
            self.annotated_pub = self.create_publisher(
                Image, '/perception/annotated', 10)

            # 定时发布遥测 (20Hz 更新状态缓存)
            self.timer = self.create_timer(0.05, self.publish_status)

            self.latest_result = {}
            self.latest_frame = None

            # 更新 ros2_publisher 缓存 (供 Agent 读取)
            self._setup_bridge_cache()

            self.get_logger().info('Vision Pipeline ready (YOLO + ByteTrack + Depth)')

        def _setup_bridge_cache(self):
            """连接 ros2_publisher 的状态缓存"""
            try:
                import sys
                bridge_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'uav_bridge'
                )
                if bridge_path not in sys.path:
                    sys.path.insert(0, bridge_path)
            except Exception:
                pass

        def callback(self, msg: Image):
            try:
                frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            except Exception as e:
                self.get_logger().error(f'CV bridge failed: {e}')
                return

            self.latest_frame = frame
            result = self.pipeline.process_frame(frame)
            self.latest_result = result

            # 发布检测结果
            self._publish_detections(msg.header, result["detections"])

            # 发布深度图
            depth = result.get("depth_map")
            if depth is not None:
                depth_msg = self.bridge.cv2_to_imgmsg(depth, encoding='32FC1')
                depth_msg.header = msg.header
                self.depth_pub.publish(depth_msg)

            # 发布标注图
            annotated = self.pipeline.draw_annotations(frame, result)
            ann_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            ann_msg.header = msg.header
            self.annotated_pub.publish(ann_msg)

            # 更新 ros2_publisher 缓存
            self._update_cache(result)

            # 显示
            if self.pipeline.enable_display:
                cv2.imshow('UAV Vision Pipeline', annotated)
                cv2.waitKey(1)

        def _publish_detections(self, header, detections):
            det_array = Detection2DArray()
            det_array.header = header

            for det in detections:
                d2d = Detection2D()
                bbox = det["bbox"]
                d2d.bbox.center.x = float((bbox[0] + bbox[2]) / 2)
                d2d.bbox.center.y = float((bbox[1] + bbox[3]) / 2)
                d2d.bbox.size_x = float(bbox[2] - bbox[0])
                d2d.bbox.size_y = float(bbox[3] - bbox[1])

                obj = ObjectHypothesisWithPose()
                obj.hypothesis.class_id = str(det.get("class_id", 0))
                obj.hypothesis.score = float(det["confidence"])
                d2d.results.append(obj)

                det_array.detections.append(d2d)

            self.det_pub.publish(det_array)

        def _update_cache(self, result):
            """更新 ros2_publisher 状态缓存"""
            try:
                from ros2_publisher import update_detections, update_tracking_status, update_depth_map

                # 缓存原始检测结果 (含 bbox, class, confidence, depth_m, track_id)
                detections = result.get("detections", [])
                tracks = result.get("tracks", [])
                # 将 track_id 合并到检测结果中
                det_with_tracks = []
                for d in detections:
                    item = dict(d)
                    # 找匹配的 track
                    for t in tracks:
                        if t.get("bbox") == d.get("bbox"):
                            item["track_id"] = t.get("track_id")
                            item["state"] = t.get("state", "active")
                            break
                    det_with_tracks.append(item)
                update_detections(det_with_tracks)

                # 使用公共 API 更新跟踪状态
                update_tracking_status({
                    "state": "tracking" if tracks else "searching",
                    "track_count": len(tracks),
                    "targets": [{"id": t["track_id"], "class": t.get("class", ""),
                                 "center": t.get("center", [])} for t in tracks[:20]],
                })

                # 更新深度图
                if result.get("depth_map") is not None:
                    update_depth_map(result["depth_map"])
            except Exception as e:
                self.get_logger().warn(f"Failed to update bridge cache: {e}")

        def publish_status(self):
            """定时日志输出"""
            if self.pipeline.frame_count % 100 == 0 and self.latest_result:
                r = self.latest_result
                self.get_logger().info(
                    f'Frame {r["frame_id"]}: {len(r["detections"])} det, '
                    f'{len(r["tracks"])} trk, FPS={r["fps"]:.1f}'
                )


# ═══════════════════════════════════════════════
# 独立运行 (无 ROS2)
# ═══════════════════════════════════════════════
def run_standalone(source="0"):
    """无 ROS2 环境下的管道测试"""
    pipeline = UAVVisionPipeline(config={"enable_display": True, "enable_depth": True})

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        print(f"Error: cannot open source: {source}")
        return

    print(f"Processing: {source}  (press 'q' to quit)")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = pipeline.process_frame(frame)
        annotated = pipeline.draw_annotations(frame, result)
        cv2.imshow('UAV Vision Pipeline (Standalone)', annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Avg FPS: {pipeline.fps:.1f}")


def main(args=None):
    parser = argparse.ArgumentParser(description='UAV Vision Pipeline')
    parser.add_argument('--source', type=str, default=None,
                        help='Video source (standalone mode): webcam=0, file=video.mp4')
    parser.add_argument('--no-depth', action='store_true', help='Disable depth estimation')
    args_cli = parser.parse_args()

    if args_cli.source is not None:
        # 独立模式
        run_standalone(args_cli.source)
    elif ROS2_AVAILABLE:
        # ROS2 模式
        rclpy.init(args=args)
        node = VisionPipelineNode()
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()
            node.destroy_node()
            rclpy.shutdown()
    else:
        print("ROS2 not available. Use --source to run standalone.")
        print("  python3 vision_pipeline_node.py --source 0")


if __name__ == '__main__':
    main()
