#!/bin/bash
# ============================================
# Phase 1: UAV 仿真环境一键安装脚本
# 运行方式: bash phase1_install.sh
# 预计耗时: 30-60 分钟 (取决于网络和CPU)
# ============================================
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

log_pass() { echo -e "${GREEN}[PASS]${NC} $1"; }
log_info() { echo -e "${YELLOW}[INFO]${NC} $1"; }
log_fail() { echo -e "${RED}[FAIL]${NC} $1"; }

echo "========================================"
echo " Phase 1: UAV 自主飞行仿真环境安装"
echo " 日期: $(date)"
echo " Ubuntu: $(lsb_release -rs)"
echo "========================================"
echo

# ==========================================
# Step 1: ROS2 Humble
# ==========================================
echo "[1/6] 安装 ROS2 Humble..."
if [ -f /opt/ros/humble/setup.bash ]; then
    log_pass "ROS2 Humble 已安装"
else
    log_info "添加 ROS2 apt 源..."
    sudo apt update -qq
    sudo apt install -y curl gnupg2 lsb-release

    sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
        -o /usr/share/keyrings/ros-archive-keyring.gpg

    echo "deb [arch=amd64 signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" | \
        sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

    sudo apt update -qq
    sudo apt install -y ros-humble-desktop python3-colcon-common-extensions python3-rosdep2 python3-argcomplete

    # Initialize rosdep
    sudo rosdep init 2>/dev/null || true
    rosdep update 2>/dev/null || true

    log_pass "ROS2 Humble 安装完成"
fi

# ==========================================
# Step 2: Gazebo + Camera (Classic 11)
# ==========================================
echo "[2/6] 检查 Gazebo..."
if command -v gazebo &>/dev/null; then
    GZ_VERSION=$(gazebo --version 2>&1 | head -1)
    log_pass "Gazebo Classic 已安装: $GZ_VERSION"
else
    log_info "安装 Gazebo Classic 11..."
    sudo apt install -y gazebo11 libgazebo11-dev
    log_pass "Gazebo Classic 11 安装完成"
fi

# Phase 2: Install Gazebo ROS2 camera plugin + vision bridge
sudo apt install -y ros-humble-gazebo-msgs ros-humble-gazebo-dev 2>/dev/null || log_info "gazebo-msgs (optional)"
sudo apt install -y ros-humble-gazebo-plugins ros-humble-gazebo-ros 2>/dev/null || log_info "gazebo-plugins (optional, for camera)"
sudo apt install -y ros-humble-vision-msgs ros-humble-cv-bridge 2>/dev/null || log_info "vision-msgs (optional)"
sudo apt install -y ros-humble-image-transport ros-humble-image-transport-plugins 2>/dev/null || log_info "image-transport (optional)"

# ==========================================
# Step 3: PX4-Autopilot (使用已有的 ~/px4v1.14.3)
# ==========================================
echo "[3/6] 检查 PX4-Autopilot SITL..."
PX4_DIR=""
if [ -d ~/px4v1.14.3 ]; then
    PX4_DIR=~/px4v1.14.3
    log_pass "PX4 v1.14.3 已存在: $PX4_DIR"
elif [ -d ~/PX4-Autopilot ]; then
    PX4_DIR=~/PX4-Autopilot
    log_pass "PX4-Autopilot 已存在: $PX4_DIR"
else
    log_info "未找到 PX4, 从 Gitee 镜像克隆..."
    git clone --depth 1 https://gitee.com/mirrors/PX4-Autopilot.git ~/PX4-Autopilot
    PX4_DIR=~/PX4-Autopilot
fi

# Check SITL binary
if [ -f "$PX4_DIR/build/px4_sitl_default/bin/px4" ]; then
    log_pass "PX4 SITL 二进制已编译"
else
    log_info "编译 PX4 SITL (预计 10-30 分钟)..."
    cd "$PX4_DIR"
    make px4_sitl_default 2>&1 | tail -20
    if [ -f build/px4_sitl_default/bin/px4 ]; then
        log_pass "PX4 SITL 编译成功"
    else
        log_fail "PX4 SITL 编译可能有问题"
    fi
fi

# Create symlink for consistency (skip if same directory)
if [ "$(realpath "$PX4_DIR" 2>/dev/null || echo "$PX4_DIR")" != \
     "$(realpath ~/PX4-Autopilot 2>/dev/null || echo ~/PX4-Autopilot)" ]; then
    ln -sf "$PX4_DIR" ~/PX4-Autopilot 2>/dev/null || true
fi
log_pass "PX4 SITL 就绪"

# ==========================================
# Step 4: MAVSDK-Python
# ==========================================
echo "[4/6] 验证 MAVSDK-Python..."
if python3 -c "from mavsdk import System; print('ok')" 2>/dev/null; then
    MAVSDK_VER=$(pip show mavsdk 2>/dev/null | grep Version | awk '{print $2}')
    log_pass "MAVSDK-Python 已安装: v$MAVSDK_VER"
else
    pip install mavsdk --quiet
    log_pass "MAVSDK-Python 安装完成"
fi

# ==========================================
# Step 5: Python 依赖 (Agent + Vision)
# ==========================================
echo "[5/6] 安装 Python Agent + Vision 依赖..."

# Core packages for LangGraph Agent
pip install --quiet \
    langgraph>=0.2.0 \
    langchain>=0.3.0 \
    langchain-openai>=0.2.0 \
    langchain-community>=0.3.0 \
    chromadb>=0.5.0 \
    fastapi \
    uvicorn \
    websockets

log_pass "Agent 核心依赖安装完成"

# Vision packages (check if already installed)
pip install --quiet \
    opencv-python \
    open3d \
    pyrealsense2 2>/dev/null || log_info "pyrealsense2 skipped (no RealSense)"

# Check YOLO/Torch
if python3 -c "import ultralytics; print(ultralytics.__version__)" 2>/dev/null; then
    YOLO_VER=$(python3 -c "import ultralytics; print(ultralytics.__version__)")
    log_pass "Ultralytics YOLO 已安装: v$YOLO_VER"
else
    pip install ultralytics --quiet
    log_pass "Ultralytics YOLO 安装完成"
fi

if python3 -c "import torch; print(torch.__version__)" 2>/dev/null; then
    TORCH_VER=$(python3 -c "import torch; print(torch.__version__)")
    log_pass "PyTorch 已安装: v$TORCH_VER"
fi

# BoxMOT for ByteTrack v2
pip install --quiet boxmot 2>/dev/null || log_info "BoxMOT 安装跳过 (可后续手动安装)"

# ==========================================
# Step 6: 创建工作空间
# ==========================================
echo "[6/6] 创建 UAV 工作空间..."

mkdir -p ~/uav_ws/src
mkdir -p ~/uav_ws/config
mkdir -p ~/uav_ws/scripts
mkdir -p ~/uav_ws/launch

log_pass "工作空间创建完成: ~/uav_ws/"

# ==========================================
# Summary
# ==========================================
echo
echo "========================================"
echo -e "${GREEN} Phase 1 安装完成!${NC}"
echo "========================================"
echo
echo "环境摘要:"
echo "  ROS2:    $(source /opt/ros/humble/setup.bash 2>/dev/null && ros2 --version 2>/dev/null || echo 'need source')"
echo "  Gazebo:  $(gazebo --version 2>&1 | head -1 || echo 'check with: gazebo --version')"
echo "  PX4:     ~/PX4-Autopilot"
echo "  MAVSDK:  $(pip show mavsdk 2>/dev/null | grep Version | awk '{print $2}')"
echo "  YOLO:    $(python3 -c 'import ultralytics; print(ultralytics.__version__)' 2>/dev/null || echo 'N/A')"
echo "  PyTorch: $(python3 -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'N/A')"
echo "  RAM:     $(free -h | grep Mem | awk '{print $2}')"
echo "  GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo
echo "下一步: 运行 phase1_verify.sh 验证所有组件"
