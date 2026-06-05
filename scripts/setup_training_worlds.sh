#!/bin/bash
# ============================================
# 训练场景部署脚本
# 将 gazebo_worlds/ 中的场景安装到 PX4 SITL
#
# 用法 (在 WSL2 内运行):
#   bash scripts/setup_training_worlds.sh
# ============================================
set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# 检测 PX4 路径
if [ -d "$HOME/px4v1.14.3" ]; then
    PX4_DIR="$HOME/px4v1.14.3"
elif [ -d "$HOME/PX4-Autopilot" ]; then
    PX4_DIR="$HOME/PX4-Autopilot"
else
    echo -e "${RED}[FAIL] PX4 未找到 ( ~/px4v1.14.3 或 ~/PX4-Autopilot )${NC}"
    exit 1
fi

PX4_WORLDS="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/worlds"
PX4_MODELS="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/models"
PROJECT_WORLDS="$PROJECT_DIR/gazebo_worlds"
PROJECT_MODELS="$PROJECT_DIR/gazebo_models"

echo "========================================"
echo " 训练场景部署"
echo " PX4: $PX4_DIR"
echo "========================================"

# ─── 1. 复制 World 文件 ───
echo "[1/3] 安装训练场景 world 文件..."
count=0
for world_file in "$PROJECT_WORLDS"/*.world; do
    if [ -f "$world_file" ]; then
        name=$(basename "$world_file")
        cp "$world_file" "$PX4_WORLDS/$name"
        echo -e "  ${GREEN}[OK]${NC} $name"
        count=$((count + 1))
    fi
done
echo "  安装 $count 个场景"

# ─── 2. 复制模型文件 ───
echo "[2/3] 安装训练模型..."
if [ -d "$PROJECT_MODELS" ]; then
    for model_dir in "$PROJECT_MODELS"/*/; do
        if [ -d "$model_dir" ]; then
            model_name=$(basename "$model_dir")
            # 跳过空模型目录 (只有 model.config 才复制)
            if [ -f "$model_dir/model.config" ]; then
                mkdir -p "$PX4_MODELS/$model_name"
                cp -r "$model_dir"/* "$PX4_MODELS/$model_name/"
                echo -e "  ${GREEN}[OK]${NC} $model_name"
            fi
        fi
    done
fi

# ─── 3. 验证 ───
echo "[3/3] 验证安装..."
echo ""
echo "可用训练场景:"
echo "  ───────────────────────────────────"
echo "  场景名                    | 用途"
echo "  ───────────────────────────────────"
for world_file in "$PROJECT_WORLDS"/*.world; do
    if [ -f "$world_file" ]; then
        name=$(basename "$world_file" .world)
        case "$name" in
            obstacle_course)   desc="APF 避障训练 (密集障碍+窄通道)" ;;
            tracking_ground)   desc="目标检测跟踪 (车辆+行人+彩色目标)" ;;
            warehouse_search)  desc="室内搜索 (货架通道+隐蔽目标+深度测试)" ;;
            *)                 desc="自定义场景" ;;
        esac
        if [ -f "$PX4_WORLDS/$(basename "$world_file")" ]; then
            printf "  ${GREEN}✓${NC} %-23s | %s\n" "$name" "$desc"
        else
            printf "  ${RED}✗${NC} %-23s | %s\n" "$name" "$desc"
        fi
    fi
done
echo "  ───────────────────────────────────"
echo ""
echo "使用方法:"
echo "  bash scripts/start_simulation.sh --world obstacle_course"
echo "  bash scripts/start_simulation.sh --world tracking_ground"
echo "  bash scripts/start_simulation.sh --world warehouse_search"
echo ""
echo -e "${GREEN}部署完成!${NC}"
