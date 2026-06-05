#!/usr/bin/env python3
"""
Phase 2: 视觉感知管道 Launch 文件

启动: YOLOv11 + ByteTrack v2 + Depth Anything V2 集成节点

用法:
  ros2 launch uav_bringup vision_pipeline.launch.py
  ros2 launch uav_bringup vision_pipeline.launch.py enable_depth:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    ld = LaunchDescription()

    # ─── Launch 参数 ───
    ld.add_action(DeclareLaunchArgument(
        'model', default_value='yolo11m.pt',
        description='YOLO model path'))
    ld.add_action(DeclareLaunchArgument(
        'confidence', default_value='0.5',
        description='Detection confidence threshold'))
    ld.add_action(DeclareLaunchArgument(
        'enable_depth', default_value='true',
        description='Enable Depth Anything V2'))
    ld.add_action(DeclareLaunchArgument(
        'depth_interval', default_value='5',
        description='Run depth every N frames'))
    ld.add_action(DeclareLaunchArgument(
        'enable_display', default_value='true',
        description='Show OpenCV display window'))

    # ─── 集成视觉管道节点 ───
    vision_node = Node(
        package='uav_perception',
        executable='vision_pipeline_node',
        name='vision_pipeline',
        parameters=[{
            'model': LaunchConfiguration('model'),
            'confidence': LaunchConfiguration('confidence'),
            'enable_depth': LaunchConfiguration('enable_depth'),
            'depth_interval': LaunchConfiguration('depth_interval'),
            'enable_display': LaunchConfiguration('enable_display'),
        }],
        remappings=[
            ('/camera/image_raw', '/camera/image_raw'),
        ],
        output='screen',
    )

    ld.add_action(LogInfo(msg='[Phase 2] Starting Vision Pipeline...'))
    ld.add_action(LogInfo(msg='  YOLOv11m + ByteTrack v2 + Depth Anything V2'))
    ld.add_action(vision_node)

    return ld
