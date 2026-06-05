"""
YOLOv11 目标检测 ROS2 节点

订阅 /camera/image_raw → YOLOv11 推理 → 发布 /perception/detections
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
import numpy as np
from typing import List


class YOLODetectorNode(Node):
    """
    YOLOv11 检测 ROS2 节点

    Pub:    /perception/detections (vision_msgs/Detection2DArray)
    Sub:    /camera/image_raw    (sensor_msgs/Image)
    """

    def __init__(self):
        super().__init__('yolo_detector')

        # 参数
        self.declare_parameter('model', 'yolo11m.pt')
        self.declare_parameter('confidence', 0.5)
        self.declare_parameter('iou', 0.45)
        self.declare_parameter('imgsz', 640)

        model_path = self.get_parameter('model').value
        self.conf = self.get_parameter('confidence').value
        self.iou = self.get_parameter('iou').value
        self.imgsz = self.get_parameter('imgsz').value

        # 加载 YOLO
        self.get_logger().info(f'Loading YOLO model: {model_path}')
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.model.to('cuda' if self._has_cuda() else 'cpu')

        # CV Bridge
        self.bridge = CvBridge()

        # 订阅 & 发布
        self.sub = self.create_subscription(
            Image, '/camera/image_raw', self.callback, 10)
        self.pub = self.create_publisher(
            Detection2DArray, '/perception/detections', 10)

        self.frame_count = 0
        self.get_logger().info('YOLO Detector ready')

    def _has_cuda(self):
        import torch
        return torch.cuda.is_available()

    def callback(self, msg: Image):
        self.frame_count += 1

        # 图像转换
        cv_image = self.bridge.imgmsg_to_cv2(msg, 'bgr8')

        # YOLO 推理 (跳过跟踪模式, 跟踪由 ByteTrack 节点负责)
        results = self.model(
            cv_image, conf=self.conf, iou=self.iou,
            imgsz=self.imgsz, verbose=False
        )

        # 构造 ROS2 消息
        det_array = Detection2DArray()
        det_array.header = msg.header

        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()

            for box, cls_id, conf in zip(boxes, classes, confs):
                det = Detection2D()
                det.bbox.center.x = float((box[0] + box[2]) / 2)
                det.bbox.center.y = float((box[1] + box[3]) / 2)
                det.bbox.size_x = float(box[2] - box[0])
                det.bbox.size_y = float(box[3] - box[1])

                obj = ObjectHypothesisWithPose()
                obj.hypothesis.class_id = str(cls_id)
                obj.hypothesis.score = float(conf)
                det.results.append(obj)

                det_array.detections.append(det)

        self.pub.publish(det_array)

        if self.frame_count % 30 == 0:
            self.get_logger().debug(
                f'Frame {self.frame_count}: {len(det_array.detections)} detections'
            )


def main(args=None):
    rclpy.init(args=args)
    node = YOLODetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
