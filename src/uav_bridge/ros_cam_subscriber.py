#!/usr/bin/env python3
"""
独立 ROS2 摄像头订阅进程

订阅 /iris_fpv/image_raw, 每收到一帧就写 JPEG 到临时文件。
供 Agent 主进程读取 (通过 camera_capture.get_current_frame_base64)。

用法:
  source /opt/ros/humble/setup.bash
  python3 ros_cam_subscriber.py
"""
import sys
import os
import tempfile
import cv2
import numpy as np

FRAME_FILE = os.path.join(tempfile.gettempdir(), "uav_fpv_frame.jpg")


def main():
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge

    rclpy.init(args=[])
    import random
    node = Node(f"uav_cam_capture_{random.randint(1000,9999)}")
    bridge = CvBridge()
    frame_count = [0]

    def image_cb(msg):
        try:
            enc = msg.encoding if msg.encoding else "bgr8"
            frame = bridge.imgmsg_to_cv2(msg, enc)
            if frame is None or frame.size == 0:
                return
            h, w = frame.shape[:2]
            if max(w, h) > 640:
                scale = 640 / max(w, h)
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            # 原子写入: 临时文件保持 .jpg 扩展名让 OpenCV 识别
            tmp = os.path.join(os.path.dirname(FRAME_FILE), ".tmp_uav_fpv.jpg")
            cv2.imwrite(tmp, frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            os.replace(tmp, FRAME_FILE)
            frame_count[0] += 1
            if frame_count[0] == 1:
                print(f"[CamSub] First frame received ({w}x{h}), writing to {FRAME_FILE}")
            elif frame_count[0] % 120 == 0:
                print(f"[CamSub] {frame_count[0]} frames captured")
        except Exception as e:
            if frame_count[0] < 3:
                print(f"[CamSub] Error: {type(e).__name__}: {e}", file=sys.stderr)

    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
    qos = QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        durability=DurabilityPolicy.VOLATILE,
    )
    node.create_subscription(Image, "/iris_fpv/image_raw", image_cb, qos)
    print(f"[CamSub] Subscribed to /iris_fpv/image_raw (RELIABLE QoS), writing to {FRAME_FILE}")
    print("CAM_SUB_READY", flush=True)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
