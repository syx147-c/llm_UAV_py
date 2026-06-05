#!/bin/bash
# ============================================
# UAV 仿真环境一键启动 (Phase 3 - 视觉闭环)
#
# 用法:
#   bash start_simulation.sh                           # 默认场景 (iris + 摄像头)
#   bash start_simulation.sh --world tracking_ground   # 目标检测跟踪场
#   bash start_simulation.sh --world obstacle_course   # 避障训练场
#   bash start_simulation.sh --world warehouse_search  # 仓库搜索
#   bash start_simulation.sh --headless               # 无 GUI
#
# 注意: Agent 服务器需要单独启动 (它内部集成了 MAVSDK + VisionBridge)
#       bash src/uav_agent/agent_server.py
# ============================================
set -e

if [ -d "$HOME/px4v1.14.3" ]; then
    PX4_DIR="$HOME/px4v1.14.3"
elif [ -d "$HOME/PX4-Autopilot" ]; then
    PX4_DIR="$HOME/PX4-Autopilot"
else
    echo "ERROR: PX4 not found"
    exit 1
fi
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# ══════════════════════════════════════════
# 参数解析
# ══════════════════════════════════════════
HEADLESS=false
WORLD_NAME=""

while [ $# -gt 0 ]; do
    case "$1" in
        --headless) HEADLESS=true; shift ;;
        --world)    WORLD_NAME="$2"; shift 2 ;;
        *) shift ;;
    esac
done

$HEADLESS && echo -e "${YELLOW}Headless mode${NC}"
[ -n "$WORLD_NAME" ] && echo -e "${GREEN}World: $WORLD_NAME${NC}"

echo "========================================"
echo -e "${GREEN} UAV 仿真环境 (Phase 3)${NC}"
echo "  PX4:    $PX4_DIR"
echo "  Project: $PROJECT_DIR"
echo "========================================"

# ══════════════════════════════════════════
# 0. 检测摄像头模型
# ══════════════════════════════════════════
MODEL_DIR="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/models"
SIM_MODEL="iris"

# 检查 iris.sdf 是否已有摄像头插件 (我们之前手动加的)
if grep -q "ros_cam_plugin" "$MODEL_DIR/iris/iris.sdf" 2>/dev/null; then
    SIM_MODEL="iris"
    echo -e "${GREEN}  使用 iris (已安装 ROS2 摄像头插件)${NC}"
elif [ -f "$MODEL_DIR/iris_vision/iris_vision.sdf" ]; then
    SIM_MODEL="iris_vision"
    echo -e "${GREEN}  使用 iris_vision${NC}"
elif [ -f "$MODEL_DIR/iris_cam/iris_cam.sdf" ]; then
    SIM_MODEL="iris_cam"
    echo -e "${GREEN}  使用 iris_cam${NC}"
else
    echo -e "${YELLOW}  未找到相机模型, 使用默认 iris (可能无 ROS2 相机)${NC}"
    echo -e "${YELLOW}  提示: 将 sensor 插件插入 iris.sdf 后重新运行${NC}"
fi

# ══════════════════════════════════════════
# 1. 启动 PX4 SITL + Gazebo
# ══════════════════════════════════════════
echo "[1/3] 启动 PX4 SITL + Gazebo Classic..."
cd "$PX4_DIR"

HEADLESS_FLAG=""
$HEADLESS && HEADLESS_FLAG="HEADLESS=1"

# 世界文件
if [ -n "$WORLD_NAME" ]; then
    # 先查项目目录
    WORLD_PATH="$PROJECT_DIR/gazebo_worlds/${WORLD_NAME}.world"
    if [ -f "$WORLD_PATH" ]; then
        export PX4_SITL_WORLD="$WORLD_PATH"
        echo -e "${GREEN}  场景: $WORLD_PATH${NC}"
    else
        # 查 PX4 内置
        WORLD_PATH="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds/${WORLD_NAME}.world"
        if [ -f "$WORLD_PATH" ]; then
            export PX4_SITL_WORLD="$WORLD_PATH"
            echo -e "${GREEN}  场景: $WORLD_PATH${NC}"
        else
            echo -e "${YELLOW}  场景 $WORLD_NAME 未找到, 使用默认世界${NC}"
        fi
    fi
fi

# 加载 ROS2 环境
source /opt/ros/humble/setup.bash 2>/dev/null || true
export GAZEBO_PLUGIN_PATH=/opt/ros/humble/lib:$GAZEBO_PLUGIN_PATH

make px4_sitl gazebo-classic PX4_SIM_MODEL="$SIM_MODEL" $HEADLESS_FLAG &
PX4_PID=$!
echo "  PID: $PX4_PID (model: $SIM_MODEL)"
sleep 12

if ! kill -0 $PX4_PID 2>/dev/null; then
    echo -e "${RED}错误: PX4 SITL 启动失败${NC}"
    exit 1
fi
echo -e "${GREEN}  PX4 SITL 运行中${NC}"

# ══════════════════════════════════════════
# 2. 等待 ROS2 相机话题
# ══════════════════════════════════════════
echo "[2/3] 等待相机话题..."
for i in $(seq 1 30); do
    if ros2 topic list 2>/dev/null | grep -qE "/(iris_fpv|camera)/image_raw"; then
        TOPIC=$(ros2 topic list 2>/dev/null | grep -E "/(iris_fpv|camera)/image_raw" | head -1)
        echo -e "${GREEN}  相机就绪: $TOPIC${NC}"
        break
    fi
    sleep 1
done

# ══════════════════════════════════════════
# 3. 部署训练场景到 PX4 worlds 目录
# ══════════════════════════════════════════
echo "[3/3] 部署训练场景..."
if [ -d "$PROJECT_DIR/gazebo_worlds" ]; then
    PX4_WORLDS="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds"
    for w in "$PROJECT_DIR/gazebo_worlds"/*.world; do
        name=$(basename "$w")
        if [ ! -f "$PX4_WORLDS/$name" ]; then
            cp "$w" "$PX4_WORLDS/$name" 2>/dev/null && echo "  + $name" || true
        fi
    done
fi

echo
echo "========================================"
echo -e "${GREEN} 仿真环境就绪!${NC}"
echo "========================================"
echo "  模型: $SIM_MODEL (PID $PX4_PID)"
echo "  相机话题已就绪"
echo ""
echo "  下一步 — 新开终端启动 Agent:"
echo "    source /opt/ros/humble/setup.bash"
echo "    cd $PROJECT_DIR"
echo "    export PYTHONPATH=src:\$PYTHONPATH"
echo "    python3 src/uav_agent/agent_server.py"
echo "========================================"

wait
