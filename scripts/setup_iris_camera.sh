#!/bin/bash
# ============================================
# Phase 2: 为 Gazebo Classic Iris 添加相机传感器
# 用法: bash setup_iris_camera.sh
# ============================================
set -e

PX4_DIR="${PX4_DIR:-$HOME/px4v1.14.3}"
MODEL_DIR="$PX4_DIR/Tools/simulation/gazebo-classic/sitl_gazebo-classic/models"
IRIS_DIR="$MODEL_DIR/iris"
IRIS_CAM_DIR="$MODEL_DIR/iris_cam"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo "========================================"
echo " Phase 2: 设置 Iris 相机模型"
echo " PX4: $PX4_DIR"
echo "========================================"
echo

[ ! -d "$PX4_DIR" ] && echo -e "${RED}PX4 目录不存在: $PX4_DIR${NC}" && exit 1
[ ! -f "$IRIS_DIR/iris.sdf" ] && echo -e "${RED}iris.sdf 不存在${NC}" && exit 1

# ─── 1. 检查 PX4 自带的相机模型 ───
for model in iris_vision iris_fpv_cam; do
    if [ -f "$MODEL_DIR/$model/$model.sdf" ]; then
        echo -e "${GREEN}发现 PX4 自带相机模型: $model${NC}"
        echo "无需创建新模型。"
        echo
        echo "启动方式:"
        echo "  export PX4_SIM_MODEL=$model"
        echo "  cd $PX4_DIR && make px4_sitl gazebo-classic"
        exit 0
    fi
done

# ─── 2. iris_cam 已存在则跳过 ───
if [ -d "$IRIS_CAM_DIR" ]; then
    echo -e "${YELLOW}iris_cam 已存在${NC}"
    echo "如需重建: rm -rf $IRIS_CAM_DIR && bash $0"
    exit 0
fi

# ─── 3. 创建 iris_cam ───
echo "复制 iris → iris_cam ..."
cp -r "$IRIS_DIR" "$IRIS_CAM_DIR"
mv "$IRIS_CAM_DIR/iris.sdf" "$IRIS_CAM_DIR/iris_cam.sdf"

# model.config
cat > "$IRIS_CAM_DIR/model.config" << 'EOF'
<?xml version="1.0"?>
<model>
  <name>iris_cam</name>
  <version>1.0</version>
  <sdf version="1.5">iris_cam.sdf</sdf>
  <author><name>UAV Agent Project</name></author>
  <description>Iris quadcopter with RGB camera for vision pipeline</description>
</model>
EOF

# ─── 4. 注入相机传感器到 SDF ───
python3 -c "
import os

sdf_path = os.path.expandvars('$IRIS_CAM_DIR/iris_cam.sdf')
with open(sdf_path, 'r') as f:
    content = f.read()

# 修改 model name
content = content.replace('<model name=\"iris\">', '<model name=\"iris_cam\">')

# 相机 block
camera_block = '''
    <!-- ===== Phase 2: RGB Camera ===== -->
    <link name=\"camera_link\">
      <pose>0.15 0 0.03 0 0.3 0</pose>
      <inertial>
        <mass>0.015</mass>
        <inertia>
          <ixx>1e-5</ixx><iyy>1e-5</iyy><izz>1e-5</izz>
          <ixy>0</ixy><ixz>0</ixz><iyz>0</iyz>
        </inertia>
      </inertial>
      <collision name=\"camera_collision\">
        <geometry><box><size>0.02 0.02 0.02</size></box></geometry>
      </collision>
      <visual name=\"camera_visual\">
        <geometry><box><size>0.02 0.02 0.02</size></box></geometry>
        <material><script>Gazebo/Red</script></material>
      </visual>
      <sensor name=\"camera_front\" type=\"camera\">
        <camera>
          <horizontal_fov>1.3962634</horizontal_fov>
          <image>
            <width>640</width><height>480</height>
            <format>R8G8B8</format>
          </image>
          <clip><near>0.1</near><far>200</far></clip>
          <noise>
            <type>gaussian</type><mean>0.0</mean><stddev>0.007</stddev>
          </noise>
        </camera>
        <plugin name=\"camera_ros2\" filename=\"libgazebo_ros_camera.so\">
          <ros>
            <namespace>camera</namespace>
            <remapping>image_raw:=image_raw</remapping>
            <remapping>camera_info:=camera_info</remapping>
          </ros>
          <camera_name>camera_front</camera_name>
          <frame_name>camera_link</frame_name>
          <update_rate>30.0</update_rate>
        </plugin>
        <update_rate>30</update_rate>
      </sensor>
    </link>
    <joint name=\"camera_joint\" type=\"fixed\">
      <parent>base_link</parent><child>camera_link</child>
    </joint>
'''

content = content.replace('</model>', camera_block + '\n</model>')
with open(sdf_path, 'w') as f:
    f.write(content)
print('OK: Camera sensor added to iris_cam.sdf')
"

echo
echo "========================================"
echo -e "${GREEN} Iris 相机模型创建完成!${NC}"
echo "========================================"
echo "  模型:     iris_cam ($IRIS_CAM_DIR)"
echo "  相机:     640x480 @ 30FPS (80 deg HFOV)"
echo "  ROS2:     /camera/image_raw + /camera/camera_info"
echo
echo "  启动命令:"
echo "    export PX4_SIM_MODEL=iris_cam"
echo "    cd $PX4_DIR && make px4_sitl gazebo-classic"
echo
echo "  注意: 需要 ros-humble-gazebo-plugins 包"
echo "========================================"
