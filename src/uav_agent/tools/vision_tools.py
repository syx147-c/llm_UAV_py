"""
视觉工具 — 供 VLA Agent 调用的 LangChain Tools

暴露 YOLO 检测、颜色分类、深度估计、GPS 投影、目标跟踪。
LLM 通过 tool calling 主动调用这些工具来分析摄像头画面。
"""
from langchain_core.tools import tool
from typing import Optional


# ═══════════════════════════════════════════════
# 共享管道引用 (由 VisionBridge 注入)
# ═══════════════════════════════════════════════
_pipeline = None
_drone = None


def set_vision_pipeline(pipeline):
    """注入 UAVVisionPipeline 实例 (由 VLA graph 初始化)"""
    global _pipeline
    _pipeline = pipeline


def set_drone_instance(drone):
    """注入 drone 实例 (AirSim 客户端)"""
    global _drone
    _drone = drone


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        from uav_perception.vision_pipeline_node import UAVVisionPipeline
        _pipeline = UAVVisionPipeline(config={"enable_depth": False, "enable_display": False})
    return _pipeline


# ═══════════════════════════════════════════════
# Tools
# ═══════════════════════════════════════════════

@tool
def detect_objects(target_class: str = "", target_color: str = "", min_confidence: float = 0.5) -> str:
    """
    检测无人机摄像头当前画面中的物体。可选择过滤特定类别或颜色。

    Args:
        target_class: 要查找的物体类别 (如 "car", "person", "sports ball", "chair")。留空则返回所有物体。
        target_color: 要查找的颜色 (如 "red", "blue", "green")。留空则不按颜色过滤。
        min_confidence: 最低置信度阈值 (0-1), 默认0.5。

    Returns:
        JSON格式的检测结果列表, 每项包含 class, bbox, confidence, color, depth_m, track_id
    """
    import json
    try:
        from uav_bridge.ros2_subscriber import get_latest_detections
        detections = get_latest_detections()
    except Exception:
        detections = []

    if not detections:
        return json.dumps({"status": "no_detections", "message": "当前画面未检测到任何物体", "objects": []})

    matches = detections
    if target_class:
        matches = [d for d in matches if d.get("class", "") == target_class]
    if target_color:
        matches = [d for d in matches if d.get("color", "unknown") == target_color]
    matches = [d for d in matches if d.get("confidence", 0) >= min_confidence]

    result = [{
        "class": d.get("class", "unknown"),
        "confidence": round(d.get("confidence", 0), 2),
        "color": d.get("color", "unknown"),
        "depth_m": d.get("depth_m"),
        "track_id": d.get("track_id"),
        "bbox": [round(v, 1) for v in d.get("bbox", [])],
        "gps": d.get("gps"),
        "offset_px": d.get("offset_px"),
    } for d in matches[:10]]

    return json.dumps({
        "status": "ok",
        "count": len(result),
        "objects": result
    }, ensure_ascii=False)


@tool
def classify_color(bbox_x1: float, bbox_y1: float, bbox_x2: float, bbox_y2: float) -> str:
    """
    对画面中指定边界框区域进行颜色分类。

    Args:
        bbox_x1, bbox_y1: 边界框左上角像素坐标
        bbox_x2, bbox_y2: 边界框右下角像素坐标

    Returns:
        颜色标签: "red", "blue", "green", "yellow", "orange", "purple", "white", "black", "gray", "unknown"
    """
    try:
        from uav_bridge.camera_capture import get_latest_frame
        from uav_perception.vision_pipeline_node import _classify_color
        frame = get_latest_frame()
        if frame is None:
            return "unknown (无摄像头帧)"
        bbox = (int(bbox_x1), int(bbox_y1), int(bbox_x2), int(bbox_y2))
        return _classify_color(frame, bbox)
    except Exception as e:
        return f"error: {e}"


@tool
def get_depth(bbox_x1: float, bbox_y1: float, bbox_x2: float, bbox_y2: float) -> str:
    """
    获取指定边界框中心位置的深度估计值(米)。

    Args:
        bbox_x1, bbox_y1, bbox_x2, bbox_y2: 边界框像素坐标

    Returns:
        JSON: {"depth_m": float, "status": "ok"|"unavailable"}
    """
    import json
    try:
        from uav_bridge.ros2_subscriber import get_latest_depth_map
        from uav_perception.vision_pipeline_node import _sample_depth
        depth_map = get_latest_depth_map()
        bbox = (int(bbox_x1), int(bbox_y1), int(bbox_x2), int(bbox_y2))
        d = _sample_depth(depth_map, bbox)
        if d is None:
            return json.dumps({"status": "unavailable", "depth_m": None, "message": "深度图不可用"})
        return json.dumps({"status": "ok", "depth_m": d})
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@tool
def pixel_to_gps(
    center_x: float, center_y: float, depth_m: float,
    offset_above_m: float = 0.0
) -> str:
    """
    将画面中的像素坐标 + 深度转换为 GPS 大地坐标。

    Args:
        center_x, center_y: 目标在画面中的像素中心位置
        depth_m: 目标的深度距离(米)
        offset_above_m: 在目标上方的偏移量(米), 如2表示飞到目标正上方2米

    Returns:
        JSON: {"lat": float, "lon": float, "alt": float, "status": "ok"|"error"}
    """
    import json
    try:
        from uav_bridge.ros2_publisher import get_drone_pose
        pose = get_drone_pose()
        # 从遥测获取 yaw (当前缓存暂缺, 默认 0)
        yaw = pose.get("yaw_deg", 0.0) or 0.0
        pipe = _get_pipeline()
        gps = pipe.pixel_to_gps(
            bbox_center=(center_x, center_y),
            depth_m=depth_m,
            drone_lat=pose.get("lat", 47.39775),
            drone_lon=pose.get("lon", 8.54561),
            drone_alt=pose.get("alt", 20.0),
            drone_yaw_deg=yaw,
        )
        if gps is None:
            return json.dumps({"status": "error", "message": "GPS投影失败"})
        gps["alt"] = round(gps["alt"] + offset_above_m, 2)
        gps["status"] = "ok"
        return json.dumps(gps, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})


@tool
def get_camera_view() -> str:
    """
    获取当前无人机摄像头画面的描述 (不返回图像, 只返回检测到的物体摘要)。
    如果需要原始画面, 请使用 get_camera_frame 工具。

    Returns:
        当前画面中的物体列表和画面基本信息
    """
    import json
    try:
        from uav_bridge.ros2_subscriber import get_latest_detections, get_latest_tracking_status
        detections = get_latest_detections()
        status = get_latest_tracking_status()
        from uav_bridge.camera_capture import get_frame_age_s
        age = get_frame_age_s()
        return json.dumps({
            "frame_age_s": round(age, 1),
            "detection_count": len(detections),
            "objects": [{
                "class": d.get("class", "?"),
                "color": d.get("color", "?"),
                "confidence": round(d.get("confidence", 0), 2),
                "depth_m": d.get("depth_m"),
                "track_id": d.get("track_id"),
            } for d in detections[:10]],
            "tracking": status.get("state", "N/A"),
        }, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)})
