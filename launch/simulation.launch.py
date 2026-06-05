#!/usr/bin/env python3
"""
Phase 2: ROS2 Launch 文件 - 仿真环境所有组件

启动:
  1. 集成视觉管道 (YOLOv11 + ByteTrack v2 + Depth Anything V2)
  2. APF 避障规划器
  3. MAVSDK 桥接 (独立进程)

用法:
  ros2 launch uav_bringup simulation.launch.py
  ros2 launch uav_bringup simulation.launch.py enable_depth:=false
  ros2 launch uav_bringup simulation.launch.py enable_display:=false
"""
import os
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, TimerAction, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    project_dir = str(Path(__file__).resolve().parent.parent)

    ld = LaunchDescription()

    # ─── Launch 参数 ───
    ld.add_action(DeclareLaunchArgument(
        'enable_depth', default_value='true',
        description='Enable Depth Anything V2'))
    ld.add_action(DeclareLaunchArgument(
        'enable_display', default_value='true',
        description='Enable OpenCV display window'))
    ld.add_action(DeclareLaunchArgument(
        'model', default_value='yolo11m.pt',
        description='YOLO model path'))
    ld.add_action(DeclareLaunchArgument(
        'confidence', default_value='0.5',
        description='Detection confidence threshold'))

    # ─── 1. 集成视觉管道 ───
    vision_node = Node(
        package='uav_perception',
        executable='vision_pipeline_node',
        name='vision_pipeline',
        parameters=[{
            'model': LaunchConfiguration('model'),
            'confidence': LaunchConfiguration('confidence'),
            'enable_depth': LaunchConfiguration('enable_depth'),
            'depth_interval': 5,
            'enable_display': LaunchConfiguration('enable_display'),
        }],
        output='screen',
    )
    ld.add_action(LogInfo(msg='[1/3] Vision Pipeline: YOLOv11m + ByteTrack v2 + DAv2-Small'))
    ld.add_action(vision_node)

    # ─── 2. APF 避障规划器 (延迟 5s, 等深度管道就绪) ───
    apf_node = Node(
        package='uav_planning',
        executable='apf_planner',
        name='apf_planner',
        parameters=[{
            'k_att': 1.0,
            'k_rep': 100.0,
            'd0_m': 5.0,
            'update_hz': 30.0,
            'max_speed': 15.0,
        }],
        output='screen',
    )
    ld.add_action(TimerAction(
        period=5.0,
        actions=[
            LogInfo(msg='[2/3] APF Planner: K_att=1.0, K_rep=100.0, d0=5m'),
            apf_node,
        ]
    ))

    # ─── 3. MAVSDK 桥接 (独立 Python 进程) ───
    mavsdk_server = ExecuteProcess(
        cmd=['python3', 'src/uav_bridge/mavsdk_server.py'],
        cwd=project_dir,
        name='mavsdk_bridge',
        output='screen',
    )
    ld.add_action(TimerAction(
        period=2.0,
        actions=[
            LogInfo(msg='[3/3] MAVSDK bridge (udp://:14540)'),
            mavsdk_server,
        ]
    ))

    return ld
