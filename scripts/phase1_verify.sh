#!/bin/bash
# ============================================
# Phase 1: 环境验证脚本
# 运行方式: bash phase1_verify.sh
# ============================================

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

PASS=0
FAIL=0

check() {
    local name="$1"
    local cmd="$2"
    printf "  %-50s " "$name"
    if eval "$cmd" 2>/dev/null; then
        echo -e "${GREEN}[OK]${NC}"
        PASS=$((PASS + 1))
    else
        echo -e "${RED}[FAIL]${NC}"
        FAIL=$((FAIL + 1))
    fi
}

echo "========================================"
echo " Phase 1 环境验证"
echo " $(date)"
echo "========================================"
echo

# 1. 系统
echo "[1] 系统检查"
check "Ubuntu 22.04"            "lsb_release -rs | grep -q 22.04"
check "CPU cores >= 4"          "[ \$(nproc) -ge 4 ]"
check "RAM >= 6GB"              "[ \$(free -g | grep Mem | awk '{print \$2}') -ge 6 ]"
check "Disk free >= 20GB"       "[ \$(df -BG / | tail -1 | awk '{print \$4}' | sed 's/G//') -ge 20 ]"
echo

# 2. ROS2
echo "[2] ROS2 Humble"
source /opt/ros/humble/setup.bash 2>/dev/null
check "ros2 command"            "source /opt/ros/humble/setup.bash 2>/dev/null && ros2 topic list &>/dev/null"
check "ros2 topic list"         "source /opt/ros/humble/setup.bash 2>/dev/null && ros2 topic list &>/dev/null"
check "colcon build"            "source /opt/ros/humble/setup.bash 2>/dev/null && colcon --version &>/dev/null"
echo

# 3. Gazebo Ignition
echo "[3] Gazebo"
check "gazebo command"          "which gazebo &>/dev/null"
check "gazebo version"          "gazebo --version &>/dev/null"
echo

# 4. PX4
echo "[4] PX4-Autopilot"
check "PX4 source dir"          "[ -d ~/PX4-Autopilot ]"
check "PX4 SITL binary"         "[ -f ~/PX4-Autopilot/build/px4_sitl_default/bin/px4 ]"
check "PX4 gazebo models"       "[ -d ~/PX4-Autopilot/Tools/simulation/gazebo-classic/sitl_gazebo-classic ]"
echo

# 5. MAVSDK
echo "[5] MAVSDK"
check "mavsdk import"           "python3 -c 'from mavsdk import System; import asyncio' 2>/dev/null"
check "mavsdk version"          "pip show mavsdk 2>/dev/null | grep -q Version"
echo

# 6. Vision Stack
echo "[6] Vision & ML"
check "PyTorch"                 "python3 -c 'import torch' 2>/dev/null"
check "Ultralytics YOLO"        "python3 -c 'import ultralytics; print(ultralytics.__version__)' 2>/dev/null"
check "OpenCV"                  "python3 -c 'import cv2' 2>/dev/null"
check "Open3D"                  "python3 -c 'import open3d' 2>/dev/null"
check "NumPy"                   "python3 -c 'import numpy' 2>/dev/null"
echo

# 7. Agent Stack
echo "[7] Agent & LLM"
check "LangGraph"               "python3 -c 'import langgraph' 2>/dev/null"
check "LangChain"               "python3 -c 'import langchain' 2>/dev/null"
check "LangChain-OpenAI"        "python3 -c 'import langchain_openai' 2>/dev/null"
check "ChromaDB"                "python3 -c 'import chromadb' 2>/dev/null"
check "FastAPI"                 "python3 -c 'import fastapi' 2>/dev/null"
echo

# 8. GPU (optional)
echo "[8] GPU (optional)"
check "NVIDIA driver"           "nvidia-smi &>/dev/null"
check "CUDA available"          "python3 -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null"
echo

echo "========================================"
echo -e " 结果: ${GREEN}$PASS 通过${NC} / ${RED}$FAIL 失败${NC}"
echo "========================================"

if [ $FAIL -gt 0 ]; then
    echo
    echo -e "${YELLOW}未通过的项请检查对应组件的安装。${NC}"
    echo "运行 phase1_install.sh 重新安装缺失组件。"
fi
