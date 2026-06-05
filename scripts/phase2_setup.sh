#!/bin/bash
# ============================================
# Phase 2: 视觉感知管道安装 & 验证
# 用法: bash phase2_setup.sh
# ============================================
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "========================================"
echo " Phase 2: 视觉感知管道安装"
echo " $(date)"
echo "========================================"
echo

# ─── 1. 安装 ROS2 相机插件包 ───
echo "[1/4] 安装 ROS2 Gazebo 相机插件..."
source /opt/ros/humble/setup.bash 2>/dev/null

sudo apt update -qq 2>/dev/null

echo "  安装 gazebo-plugins..."
sudo apt install -y ros-humble-gazebo-plugins 2>/dev/null && \
    echo -e "  ${GREEN}[OK] gazebo-plugins${NC}" || \
    echo -e "  ${YELLOW}[SKIP] gazebo-plugins (可能不需要)${NC}"

echo "  安装 gazebo-ros..."
sudo apt install -y ros-humble-gazebo-ros 2>/dev/null && \
    echo -e "  ${GREEN}[OK] gazebo-ros${NC}" || \
    echo -e "  ${YELLOW}[SKIP] gazebo-ros${NC}"

echo "  安装 vision-msgs..."
sudo apt install -y ros-humble-vision-msgs 2>/dev/null && \
    echo -e "  ${GREEN}[OK] vision-msgs${NC}" || \
    echo -e "  ${YELLOW}[SKIP] vision-msgs${NC}"

echo "  安装 cv-bridge..."
sudo apt install -y ros-humble-cv-bridge 2>/dev/null && \
    echo -e "  ${GREEN}[OK] cv-bridge${NC}" || \
    echo -e "  ${YELLOW}[SKIP] cv-bridge${NC}"

echo "  安装 image-transport..."
sudo apt install -y ros-humble-image-transport ros-humble-image-transport-plugins 2>/dev/null && \
    echo -e "  ${GREEN}[OK] image-transport${NC}" || \
    echo -e "  ${YELLOW}[SKIP] image-transport${NC}"

# ─── 2. 设置 Iris 相机模型 ───
echo
echo "[2/4] 设置 Iris 相机模型..."
bash "$SCRIPT_DIR/setup_iris_camera.sh"
echo

# ─── 3. 验证 Python 依赖 ───
echo "[3/4] 验证 Python 视觉依赖..."

check_py() {
    local name="$1"
    local code="$2"
    printf "  %-35s " "$name"
    if python3 -c "$code" 2>/dev/null; then
        echo -e "${GREEN}[OK]${NC}"
    else
        echo -e "${RED}[FAIL]${NC}"
    fi
}

check_py "Ultralytics YOLO" "from ultralytics import YOLO; print('ok')"
check_py "OpenCV" "import cv2; print('ok')"
check_py "NumPy" "import numpy; print('ok')"
check_py "PyTorch" "import torch; print('ok')"
check_py "Open3D" "import open3d; print('ok')"
check_py "scipy (clustering)" "from scipy import ndimage; print('ok')"
check_py "cv_bridge" "from cv_bridge import CvBridge; print('ok')"

# 验证 ROS2 + Gazebo 插件
echo
echo "  检查 libgazebo_ros_camera.so..."
if find /opt/ros/humble -name "libgazebo_ros_camera.so" 2>/dev/null | grep -q .; then
    PLUGIN_PATH=$(find /opt/ros/humble -name "libgazebo_ros_camera.so" 2>/dev/null | head -1)
    echo -e "  ${GREEN}[OK] 相机插件: $PLUGIN_PATH${NC}"
else
    echo -e "  ${YELLOW}[WARN] 未找到 libgazebo_ros_camera.so${NC}"
    echo "  如果 Iris 模型使用相机, 需要安装 ros-humble-gazebo-plugins"
fi

# ─── 4. 验证视觉管道 (导入测试) ───
echo
echo "[4/4] 验证视觉管道模块..."
cd "$PROJECT_DIR"

python3 -c "
import sys
sys.path.insert(0, 'src')
sys.path.insert(0, 'src/uav_perception')

print('  Testing imports...')
from uav_perception.vision_pipeline_node import UAVVisionPipeline, ByteTrackCore, DepthEstimator
from uav_perception.detector.yolo_detector import YOLODetectorNode
from uav_perception.tracker.bytetrack_tracker import ByteTrackTracker
from uav_perception.depth.depth_anything_v2 import DepthEstimator as DAv2
from uav_perception.keyframe.keyframe_selector import KeyframeSelector
from uav_planning.apf_planner.potential_field import PotentialFieldPlanner, depth_to_obstacles
print('  All imports OK!')
" && echo -e "  ${GREEN}[OK] 所有模块导入成功${NC}" || echo -e "  ${RED}[FAIL] 导入失败${NC}"

echo
echo "========================================"
echo -e "${GREEN} Phase 2 安装完成!${NC}"
echo "========================================"
echo
echo "组件摘要:"
echo "  相机模型: $(ls ~/px4v1.14.3/Tools/simulation/gazebo-classic/sitl_gazebo-classic/models/ | grep -E 'cam|vision' 2>/dev/null | tr '\n' ' ' || echo '需要运行 setup_iris_camera.sh')"
echo "  ROS2 插件: $(find /opt/ros/humble -name 'libgazebo_ros_camera.so' 2>/dev/null | head -1 || echo 'check gazebo-plugins')"
echo "  YOLO: $(python3 -c 'import ultralytics; print(ultralytics.__version__)' 2>/dev/null || echo 'N/A')"
echo "  PyTorch CUDA: $(python3 -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null || echo 'N/A')"
echo
echo "下一步:"
echo "  1. bash scripts/start_simulation.sh     # 启动仿真+视觉管道"
echo "  2. python3 src/test_phase2_integration.py --test all  # 跑集成测试"
echo "========================================"
