"""
ROS2 订阅辅助 — 视觉管道数据缓存

vision_feedback 节点通过本模块读取最新的检测/跟踪结果。
实际数据由 vision_pipeline_node 通过 update_detections/update_tracking 写入。
"""
from .ros2_publisher import (
    get_latest_detections,
    get_latest_tracking_status,
    get_latest_depth_map,
    update_detections,
    update_tracking_status,
    update_depth_map,
)

__all__ = [
    "get_latest_detections",
    "get_latest_tracking_status",
    "get_latest_depth_map",
    "update_detections",
    "update_tracking_status",
    "update_depth_map",
]
