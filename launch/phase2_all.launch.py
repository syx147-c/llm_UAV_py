#!/usr/bin/env python3
"""
Phase 2: 完整视觉+避障管道 Launch 文件

启动:
  1. 视觉管道 (YOLO + ByteTrack + Depth)
  2. APF 避障规划器
  3. MAVSDK 桥接

用法:
  # 与 PX4 SITL 同时运行
  ros2 launch uav_bringup phase2_all.launch.py

  # 无显示 (headless)
  ros2 launch uav_bringup phase2_all.launch.py enable_display:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    ld = LaunchDescription()

    # ─── 参数 ───
    ld.add_action(DeclareLaunchArgument(
        'enable_display', default_value='true',
        description='Enable OpenCV display'))
    ld.add_action(DeclareLaunchArgument(
        'enable_depth', default_value='true',
        description='Enable Depth Anything V2'))

    # ─── 1. 视觉管道 (YOLO + ByteTrack + Depth) ───
    vision_node = Node(
        package='uav_perception',
        executable='vision_pipeline_node',
        name='vision_pipeline',
        parameters=[{
            'model': 'yolo11m.pt',
            'confidence': 0.5,
            'iou': 0.45,
            'imgsz': 640,
            'enable_depth': LaunchConfiguration('enable_depth'),
            'depth_interval': 5,
            'enable_display': LaunchConfiguration('enable_display'),
        }],
        output='screen',
    )
    ld.add_action(LogInfo(msg='[Phase2 1/3] Vision Pipeline: YOLOv11m + ByteTrack v2 + DAv2'))
    ld.add_action(vision_node)

    # ─── 2. APF 避障规划器 (延迟启动, 等待深度管道就绪) ───
    apf_node = Node(
        package='uav_planning',
        executable='apf_planner',
        name='apf_planner',
        parameters=[{
            'k_att': 1.0,
            'k_rep': 100.0,
            'd0_m': 5.0,
            'update_hz': 30.0,  # 30Hz (降低以匹配视觉帧率)
            'max_speed': 15.0,
        }],
        output='screen',
    )
    ld.add_action(TimerAction(
        period=5.0,
        actions=[
            LogInfo(msg='[Phase2 2/3] APF Planner: K_att=1.0, K_rep=100.0, d0=5m'),
            apf_node,
        ]
    ))

    # ─── 3. MAVSDK 桥接 (已有) ───
    ld.add_action(TimerAction(
        period=2.0,
        actions=[
            LogInfo(msg='[Phase2 3/3] MAVSDK bridge ready (port 14540)'),
        ]
    ))

    return ld
