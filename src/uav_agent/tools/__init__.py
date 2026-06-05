"""
VLA Agent 工具包

完整飞控 + 视觉 + 状态机工具集。
每个工具的 docstring 即 function calling schema,
LLM 根据 docstring 决定何时调用、传什么参数。
"""
from .vision_tools import (
    detect_objects, classify_color, get_depth, pixel_to_gps, get_camera_view,
)
from .flight_tools import (
    drone_takeoff, drone_land, drone_rtl, drone_goto, drone_hover,
    drone_set_velocity, drone_set_yaw, drone_orbit,
    drone_emergency_stop_confirm, get_drone_state, get_camera_frame,
)
from .mission_state_machine import MissionStateMachine

ALL_VLA_TOOLS = [
    # ─── 飞控 (完整 MAVSDK API) ───
    drone_takeoff,
    drone_land,
    drone_rtl,
    drone_goto,
    drone_hover,
    drone_set_velocity,
    drone_set_yaw,
    drone_orbit,
    drone_emergency_stop_confirm,
    get_drone_state,
    get_camera_frame,
    # ─── 视觉 ───
    detect_objects,
    classify_color,
    get_depth,
    pixel_to_gps,
    get_camera_view,
]
