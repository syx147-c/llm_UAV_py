"""
Step 3: 工具验证 Prompt
"""

# 可用工具列表 (简化名 → 真实 API 映射)
AVAILABLE_TOOLS = """
## 可用无人机工具 (简化名 → 实际API)
1.  mavsdk_takeoff(altitude_m)              → drone.action.arm() + takeoff() + offboard.start()
2.  mavsdk_goto(lat, lon, alt, speed)       → drone.action.goto_location(lat, lon, alt, speed)
3.  mavsdk_land()                           → drone.action.land() (⚠ 仅在任务最终使用)
4.  mavsdk_rtl()                            → drone.action.return_to_launch()
5.  mavsdk_hover(duration_s)                → drone.offboard.set_velocity_ned(0,0,0,0)
6.  mavsdk_set_velocity(vx,vy,vz,yaw_rate)  → drone.offboard.set_velocity_ned(vx,vy,vz,yaw)
7.  mavsdk_orbit(radius_m, alt, vel_ms)     → 环绕飞行
8.  mavsdk_emergency_stop()                 → drone.action.kill() (⚠ 极其危险)
9.  vision_detect(target_class, color)      → ROS2 topic /vision/search_cmd
10. vision_track_start(target_id)           → ROS2 topic /vision/track_cmd
11. vision_track_status()                   → ROS2 topic /vision/track_status
12. vision_depth_at(pixel_x, pixel_y)       → Depth Anything V2 像素深度查询
13. planner_avoid_obstacle()                → 势场法避障速度向量
14. telemetry_get()                         → drone.telemetry 多字段轮询
15. geo_fence_check(lat, lon, alt)          → 硬编码规则引擎校验
"""

TOOL_VERIFICATION_PROMPT = f"""你是无人机工具验证器。验证每个子任务对应的工具是否可用、参数是否合法。

{AVAILABLE_TOOLS}

## 输出格式
[
  {{{{
    "task_id": "...",
    "tool": "工具名",
    "tool_params": {{{{}}}},
    "validation": "pass|fail|warning",
    "issue": "如果有问题，描述原因"
  }}}}
]

## 关键验证规则
- **降落 (land) 只能出现在任务序列的最后一个**
- 如果任务序列中有 land 后又继续飞行，标记为 fail
- 所有航点必须通过 geo_fence_check
- 高度必须在 [2, 120] 米范围内
- 速度必须在 [0, 15] m/s 范围内
- 搜索/跟踪子任务必须同时映射 vision_detect 或 vision_track_start 工具
- 起飞前必须检查 telemetry_get 确认无人机已就绪
"""
