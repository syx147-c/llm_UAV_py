#!/usr/bin/env python3
"""
动态目标生成器 — 在 Gazebo 中创建移动目标用于跟踪测试

通过 ROS2 /gazebo/spawn_entity 服务生成移动物体。
支持: 直线轨迹 / 圆形轨迹 / 随机游走

用法 (WSL2 内):
  python3 scripts/spawn_moving_targets.py --pattern circle --count 3
  python3 scripts/spawn_moving_targets.py --pattern line --count 2 --speed 3
"""
import math
import time
import threading
import argparse
import random

try:
    import rclpy
    from rclpy.node import Node
    from gazebo_msgs.srv import SpawnEntity, DeleteEntity
    from geometry_msgs.msg import Pose, Point, Quaternion
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    print("ROS2 not available, will generate position CSV for manual use")


class MovingTarget:
    """单个移动目标"""
    def __init__(self, target_id: int, pattern: str,
                 start_pose: list, speed_ms: float = 2.0,
                 radius_m: float = 10.0):
        self.id = target_id
        self.pattern = pattern
        self.pose = list(start_pose)  # [x, y, z]
        self.speed = speed_ms
        self.radius = radius_m
        self.angle = random.uniform(0, 2 * math.pi)
        self.direction = 1 if random.random() > 0.5 else -1
        self.t0 = time.time()

    def update(self, t: float) -> list:
        """返回 [x, y, z] 当前位置"""
        dt = t - self.t0
        if self.pattern == "circle":
            omega = self.speed / self.radius
            self.angle += omega * 0.05 * self.direction
            self.pose[0] = self.radius * math.cos(self.angle)
            self.pose[1] = self.radius * math.sin(self.angle)
        elif self.pattern == "line":
            self.pose[0] += self.speed * self.direction * 0.05
            if abs(self.pose[0]) > 30:
                self.direction *= -1
        elif self.pattern == "figure8":
            scale = self.radius
            self.pose[0] = scale * math.sin(self.angle)
            self.pose[1] = scale * math.sin(2 * self.angle) / 2
            self.angle += 0.02 * self.direction
        return self.pose


def spawn_entity(node, name: str, model_xml: str, pose: list) -> bool:
    """通过 ROS2 服务生成 Gazebo 实体"""
    if not ROS2_AVAILABLE:
        return False
    client = node.create_client(SpawnEntity, '/spawn_entity')
    if not client.wait_for_service(timeout_sec=2.0):
        return False

    req = SpawnEntity.Request()
    req.name = name
    req.xml = model_xml
    req.initial_pose = Pose(
        position=Point(x=pose[0], y=pose[1], z=pose[2]),
        orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
    )
    future = client.call_async(req)
    return True


def make_box_model(name: str, size: list, color: str) -> str:
    """生成 Gazebo 盒子模型 SDF"""
    r, g, b = {"red": (1, 0, 0), "blue": (0, 0, 1),
               "green": (0, 1, 0), "yellow": (1, 1, 0),
               "orange": (1, 0.5, 0)}.get(color, (0.5, 0.5, 0.5))
    return f"""<?xml version="1.0" ?>
<sdf version="1.6">
  <model name="{name}">
    <static>false</static>
    <link name="body">
      <collision name="collision">
        <geometry><box><size>{size[0]} {size[1]} {size[2]}</size></box></geometry>
      </collision>
      <visual name="visual">
        <geometry><box><size>{size[0]} {size[1]} {size[2]}</size></box></geometry>
        <material><ambient>{r} {g} {b} 1</ambient></material>
      </visual>
    </link>
  </model>
</sdf>"""


def spawn_targets(pattern: str, count: int, speed: float):
    """生成移动目标并持续更新位置 (CSV 模式, 供 Gazebo actor 使用)"""
    colors = ["red", "blue", "green", "yellow", "orange"]
    targets = []
    r = 15.0

    for i in range(count):
        angle = (i / count) * 2 * math.pi
        start = [r * math.cos(angle), r * math.sin(angle), 0.5]
        targets.append(MovingTarget(i, pattern, start, speed, r))

    # 输出轨迹 CSV (可转换为 Gazebo actor trajectory)
    print(f"# Moving targets: {count}, pattern: {pattern}, speed: {speed} m/s")
    print("# time,x,y,z")
    for t_step in range(200):
        t = t_step * 0.1
        for target in targets:
            pos = target.update(t)
            print(f"{t:.1f},{pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}")

    # ROS2 模式
    if ROS2_AVAILABLE:
        rclpy.init(args=[])
        node = Node("target_spawner")
        for i in range(count):
            model = make_box_model(f"moving_target_{i}", [1.5, 1.0, 0.8], colors[i])
            success = spawn_entity(node, f"moving_target_{i}", model,
                                   [targets[i].pose[0], targets[i].pose[1], 0.5])
            if success:
                print(f"  Spawned target_{i} ({colors[i]}) at {targets[i].pose[:2]}")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Spawn moving targets for UAV tracking")
    parser.add_argument("--pattern", choices=["circle", "line", "figure8"],
                        default="circle", help="Movement pattern")
    parser.add_argument("--count", type=int, default=2, help="Number of targets")
    parser.add_argument("--speed", type=float, default=2.0, help="Speed in m/s")
    args = parser.parse_args()

    spawn_targets(args.pattern, args.count, args.speed)
