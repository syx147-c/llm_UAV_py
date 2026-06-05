"""
Vision Bridge — 在 Agent 进程中运行视觉管道

从 AirSim 摄像头或文件读取相机帧, 运行 YOLO+ByteTrack+Depth 检测,
结果写入 ros2_publisher 全局缓存。

支持 camera_source: "airsim" (默认) 或 "file" (ROS2 兼容)
"""
import time
import threading
import os
import tempfile
import cv2
import numpy as np
from typing import Optional

from . import ros2_publisher
from . import camera_capture

FRAME_FILE = os.path.join(tempfile.gettempdir(), "uav_fpv_frame.jpg")


class VisionBridge:
    """读取相机帧, 运行视觉管道, 更新共享缓存"""

    def __init__(self):
        self.pipeline = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._drone_lat = 47.3977509
        self._drone_lon = 8.5456077
        self._drone_alt = 0.0
        self._drone_yaw = 0.0
        self._last_mtime = 0
        self._frame_count = 0
        self._camera_source = "airsim"

    def start(self, camera_source: str = "airsim"):
        if self._running:
            return True
        self._camera_source = camera_source

        from uav_perception.vision_pipeline_node import UAVVisionPipeline
        self.pipeline = UAVVisionPipeline(config={
            "enable_depth": False,
            "enable_display": False,
            "device": "cpu",
        })

        self._running = True
        self._thread = threading.Thread(
            target=self._process_loop, daemon=True, name="vision-pipeline"
        )
        self._thread.start()
        print(f"[VisionBridge] Started (source: {camera_source})")
        return True

    def stop(self):
        self._running = False

    def _read_drone_pose(self):
        pose = ros2_publisher.get_drone_pose()
        self._drone_lat = pose.get("lat", self._drone_lat)
        self._drone_lon = pose.get("lon", self._drone_lon)
        self._drone_alt = pose.get("alt", self._drone_alt)
        self._drone_yaw = pose.get("yaw_deg", self._drone_yaw)

    def _process_loop(self):
        print("[VisionBridge] Pipeline thread running, waiting for frames...")
        last_frame_time = 0
        while self._running:
            try:
                if self._camera_source == "airsim":
                    frame = camera_capture.get_latest_frame()
                    if frame is None:
                        if self._frame_count == 0:
                            print("[VisionBridge] Waiting for camera frame...")
                        time.sleep(0.3)
                        continue
                    ft = camera_capture.get_frame_age_s()
                    if abs(ft - last_frame_time) < 0.1 and self._frame_count > 0:
                        time.sleep(0.1)
                        continue
                    last_frame_time = ft
                    if self._frame_count == 0:
                        print(f"[VisionBridge] Got first frame! Shape: {frame.shape}, age: {ft:.1f}s")
                    # frame from camera_capture is RGB, convert to BGR for cv2
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                else:
                    if not os.path.exists(FRAME_FILE):
                        time.sleep(0.3)
                        continue
                    mtime = os.path.getmtime(FRAME_FILE)
                    if mtime == self._last_mtime:
                        time.sleep(0.05)
                        continue
                    self._last_mtime = mtime
                    frame = cv2.imread(FRAME_FILE)
                    if frame is None:
                        time.sleep(0.1)
                        continue
                self._on_frame(frame)
            except Exception as e:
                print(f"[VisionBridge] Error: {e}")
                time.sleep(0.5)

    def _on_frame(self, frame: np.ndarray):
        """处理一帧 (不写回相机缓存, 避免RGB/BGR污染)"""
        self._read_drone_pose()
        try:
            result = self.pipeline.process_frame(frame)
        except Exception:
            return

        self._frame_count += 1
        detections = result.get("detections", [])
        tracks = result.get("tracks", [])
        frame_w, frame_h = result.get("frame_size", (640, 480))

        det_with_gps = []
        for d in detections:
            item = {
                "bbox": d["bbox"],
                "class": d.get("class", ""),
                "class_id": d.get("class_id", 0),
                "confidence": d.get("confidence", 0.0),
                "color": d.get("color", "unknown"),
                "depth_m": d.get("depth_m"),
                "center_px": [
                    (d["bbox"][0] + d["bbox"][2]) / 2,
                    (d["bbox"][1] + d["bbox"][3]) / 2,
                ],
            }
            for t in tracks:
                if t.get("bbox") == d["bbox"]:
                    item["track_id"] = t.get("track_id")
                    item["state"] = t.get("state", "active")
                    item["velocity"] = t.get("velocity", [0, 0, 0, 0])
                    break

            if item["depth_m"] is not None and item["depth_m"] > 0:
                gps = self.pipeline.pixel_to_gps(
                    item["center_px"], item["depth_m"],
                    self._drone_lat, self._drone_lon, self._drone_alt,
                    self._drone_yaw
                )
                item["gps"] = gps
            else:
                item["gps"] = None

            item["offset_px"] = {
                "dx": item["center_px"][0] - frame_w / 2,
                "dy": item["center_px"][1] - frame_h / 2,
            }
            det_with_gps.append(item)

        ros2_publisher.update_detections(det_with_gps)
        ros2_publisher.update_tracking_status({
            "state": "tracking" if tracks else "searching",
            "track_count": len(tracks),
            "targets": [
                {"id": t["track_id"], "class": t.get("class", ""),
                 "bbox": t.get("bbox", []), "center": t.get("center", [])}
                for t in tracks[:20]
            ],
        })
        if result.get("depth_map") is not None:
            ros2_publisher.update_depth_map(result["depth_map"])

        if self._frame_count == 1:
            print("[VisionBridge] First frame processed! Detection pipeline active.")
