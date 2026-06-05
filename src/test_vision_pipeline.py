#!/usr/bin/env python3
"""
Phase 1 验证: YOLOv11 目标检测 + ByteTrack 跟踪

用法:
  测试图片:  python3 test_vision_pipeline.py --image test.jpg
  测试视频:  python3 test_vision_pipeline.py --video test.mp4
  测试ROS2:  python3 test_vision_pipeline.py --ros2   (订阅 /camera/image_raw)

验证: YOLOv11 检测 → ByteTrack 跟踪 → 可视化输出
"""
import argparse
import cv2
import numpy as np
import time
from pathlib import Path


class UAVVisionPipeline:
    def __init__(self, confidence=0.5, iou=0.45, img_size=640):
        self.conf = confidence
        self.iou = iou
        self.img_size = img_size
        self.track_history: dict = {}  # track_id → list of (x, y)

        # 加载 YOLOv11
        print("加载 YOLOv11m...")
        from ultralytics import YOLO
        self.model = YOLO("yolo11m.pt")
        self.model.to("cuda" if self._has_cuda() else "cpu")
        print(f"  设备: {'CUDA' if self._has_cuda() else 'CPU'}")

    def _has_cuda(self):
        import torch
        return torch.cuda.is_available()

    def detect_and_track(self, frame: np.ndarray) -> np.ndarray:
        """检测+跟踪一帧，返回标注后的图像"""
        # YOLOv11 推理 (内置 ByteTrack 跟踪)
        results = self.model.track(
            frame,
            persist=True,          # 跨帧保持 track ID
            tracker="bytetrack.yaml",
            conf=self.conf,
            iou=self.iou,
            imgsz=self.img_size,
            verbose=False
        )

        annotated = frame.copy()

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()

            for box, track_id, cls_id, conf in zip(boxes, track_ids, classes, confs):
                x, y, w, h = box
                class_name = self.model.names[cls_id]

                # 记录轨迹
                if track_id not in self.track_history:
                    self.track_history[track_id] = []
                self.track_history[track_id].append((float(x), float(y)))
                if len(self.track_history[track_id]) > 50:
                    self.track_history[track_id].pop(0)

                # 绘制边框
                x1, y1 = int(x - w / 2), int(y - h / 2)
                x2, y2 = int(x + w / 2), int(y + h / 2)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # 标签
                label = f"#{track_id} {class_name} {conf:.2f}"
                cv2.putText(annotated, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                # 轨迹线
                pts = self.track_history[track_id]
                for i in range(1, len(pts)):
                    if pts[i - 1] is None or pts[i] is None:
                        continue
                    cv2.line(annotated,
                             (int(pts[i - 1][0]), int(pts[i - 1][1])),
                             (int(pts[i][0]), int(pts[i][1])),
                             (0, 0, 255), 2)

        # FPS 显示
        return annotated


def test_image(img_path: str):
    pipeline = UAVVisionPipeline()
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"错误: 无法读取图片 {img_path}")
        return
    result = pipeline.detect_and_track(frame)
    out_path = "test_detection_output.jpg"
    cv2.imwrite(out_path, result)
    print(f"检测结果保存到: {out_path}")


def test_video(video_path: str):
    pipeline = UAVVisionPipeline()
    cap = cv2.VideoCapture(video_path if video_path != "0" else 0)
    if not cap.isOpened():
        print(f"错误: 无法打开视频源 {video_path}")
        return

    print("视频检测中... 按 'q' 退出")
    fps = 0
    frame_count = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = pipeline.detect_and_track(frame)

        # FPS
        frame_count += 1
        if frame_count % 10 == 0:
            elapsed = time.time() - t0
            fps = 10 / elapsed
            t0 = time.time()

        cv2.putText(result, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("UAV Vision Pipeline", result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"处理完成, 平均 FPS: {fps:.1f}")


def test_ros2():
    """从 ROS2 topic 订阅图像进行检测"""
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge

    class VisionTestNode(Node):
        def __init__(self, pipeline):
            super().__init__('vision_test_node')
            self.pipeline = pipeline
            self.bridge = CvBridge()
            self.sub = self.create_subscription(
                Image, '/camera/image_raw', self.callback, 10)
            self.frame_count = 0
            self.t0 = time.time()
            self.get_logger().info("Vision test node started, listening /camera/image_raw")

        def callback(self, msg):
            self.frame_count += 1
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            result = self.pipeline.detect_and_track(cv_image)

            if self.frame_count % 30 == 0:
                elapsed = time.time() - self.t0
                fps = 30 / elapsed
                self.t0 = time.time()
                self.get_logger().info(f"Frame {self.frame_count}, FPS: {fps:.1f}")

            # 发布标注图像
            cv2.imshow("UAV Vision", result)
            cv2.waitKey(1)

    pipeline = UAVVisionPipeline()
    rclpy.init()
    node = VisionTestNode(pipeline)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UAV Vision Pipeline Test")
    parser.add_argument("--image", type=str, help="Test on a single image")
    parser.add_argument("--video", type=str, default="0", help="Test on video (0=webcam)")
    parser.add_argument("--ros2", action="store_true", help="Test with ROS2 camera topic")
    args = parser.parse_args()

    if args.image:
        test_image(args.image)
    elif args.ros2:
        test_ros2()
    else:
        test_video(args.video)
