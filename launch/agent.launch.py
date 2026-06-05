#!/usr/bin/env python3
"""
ROS2 Launch 文件: 启动 UAV LangGraph Agent

用法:
  ros2 launch uav_bringup agent.launch.py

启动内容:
  1. LangGraph Agent 服务 (FastAPI)
  2. Web 控制台 (Vue.js static + WebSocket)
"""
import os
from pathlib import Path
from launch import LaunchDescription
from launch.actions import ExecuteProcess, LogInfo


def generate_launch_description():
    # 项目根目录 (从 launch/ 向上1级)
    project_dir = str(Path(__file__).resolve().parent.parent)

    ld = LaunchDescription()

    # ─── LangGraph Agent Server ───
    agent_server = ExecuteProcess(
        cmd=["python3", "src/uav_agent/agent_server.py"],
        cwd=project_dir,
        name="uav_agent_server",
        output="screen",
    )
    ld.add_action(LogInfo(msg="Starting UAV LangGraph Agent server..."))
    ld.add_action(agent_server)

    # ─── Web 控制台 ───
    web_console = ExecuteProcess(
        cmd=["python3", "src/uav_ground_control/server.py"],
        cwd=project_dir,
        name="uav_web_console",
        output="screen",
    )
    ld.add_action(LogInfo(msg="Starting Web console (port 8080)..."))
    ld.add_action(web_console)

    return ld
