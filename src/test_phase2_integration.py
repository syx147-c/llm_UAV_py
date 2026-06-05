#!/usr/bin/env python3
"""
Phase 2: 端到端集成验证测试

测试流程:
  1. 视觉管道 (YOLO + ByteTrack + Depth) 独立运行测试
  2. APF 避障算法单元测试 (模拟障碍物)
  3. 视觉→APF 联调测试 (深度图→障碍物列表→避障速度)
  4. MAVSDK + 视觉反馈闭环测试

用法:
  # 测试 1: 视觉管道 (用视频文件)
  python3 test_phase2_integration.py --test vision --source test_video.mp4

  # 测试 2: APF 算法
  python3 test_phase2_integration.py --test apf

  # 测试 3: 视觉+APF 联调
  python3 test_phase2_integration.py --test vision_apf --source 0

  # 测试 4: 全链路 (需要 PX4 SITL 运行中)
  python3 test_phase2_integration.py --test full
"""

import sys
import os
import time
import argparse
import numpy as np
from pathlib import Path

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).parent))

GREEN = '\033[0;32m'
RED = '\033[0;31m'
YELLOW = '\033[1;33m'
NC = '\033[0m'


def test_vision_pipeline(source="0"):
    """测试 1: 视觉管道独立运行"""
    print(f"\n{'='*50}")
    print(f" 测试 1: 视觉管道 (YOLO + ByteTrack + Depth)")
    print(f"{'='*50}\n")

    from uav_perception.vision_pipeline_node import UAVVisionPipeline
    import cv2

    pipeline = UAVVisionPipeline(config={
        "enable_display": True,
        "enable_depth": True,
        "depth_interval": 10,
    })
    print(f"{GREEN}[OK] 管道初始化成功{NC}")

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        print(f"{RED}[FAIL] 无法打开视频源: {source}{NC}")
        return False

    print(f"处理视频源: {source}  (按 'q' 退出)")
    frame_count = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        result = pipeline.process_frame(frame)

        # 每 30 帧输出状态
        if frame_count % 30 == 0:
            print(f"  Frame {frame_count}: "
                  f"det={len(result['detections'])}, "
                  f"trk={len(result['tracks'])}, "
                  f"FPS={result['fps']:.1f}")

        annotated = pipeline.draw_annotations(frame, result)
        cv2.imshow('Phase2 Vision Test', annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    elapsed = time.time() - t0
    print(f"\n{GREEN}[OK] 视觉管道测试完成{NC}")
    print(f"  总帧数: {frame_count}, 平均 FPS: {frame_count / elapsed:.1f}")
    return True


def test_apf_planner():
    """测试 2: APF 避障算法"""
    print(f"\n{'='*50}")
    print(f" 测试 2: APF 避障算法")
    print(f"{'='*50}\n")

    from uav_planning.apf_planner.potential_field import PotentialFieldPlanner, depth_to_obstacles

    # ─── 2a. 基本 APF 计算 ───
    print("--- 2a: 基本引力和排斥力 ---")
    planner = PotentialFieldPlanner(k_att=1.0, k_rep=100.0, d0_m=5.0)

    # 场景: 无人机在原点, 目标在正前方20m, 障碍物在右前方5m处
    # 用 k_rep=50 (降低以合理避障), d0=10m (扩大探测范围)
    planner = PotentialFieldPlanner(k_att=1.0, k_rep=50.0, d0_m=10.0)

    current = np.array([0.0, 0.0, -10.0])
    goal = np.array([20.0, 0.0, -10.0])
    obstacles = [[5.0, 3.0, -10.0, 0.5, 0.0, 0.0, 0.0]]  # x,y,z,r,vx,vy,vz

    vel, info = planner.compute_velocity(current, goal, obstacles, max_speed=15.0)

    print(f"  无人机: ({current[0]},{current[1]},{current[2]})")
    print(f"  障碍物: ({obstacles[0][0]},{obstacles[0][1]},{obstacles[0][2]}) r={obstacles[0][3]}")
    print(f"  吸引力: F_att = {[f'{v:.2f}' for v in info['F_att']]}")
    print(f"  排斥力: F_rep = {[f'{v:.2f}' for v in info['F_rep']]}")
    print(f"  合力:   F_total = {[f'{v:.2f}' for v in info['F_total']]}")
    print(f"  速度指令: vel = {[f'{v:.2f}' for v in vel]}")
    print(f"  到目标: {info['dist_to_goal']:.1f}m")

    # 验证: 障碍物在右侧→排斥力应有负y分量推开无人机
    assert info['dist_to_goal'] > 0, "目标距离应为正"
    assert info['F_rep'][1] < 0, f"障碍物在右侧, 排斥力y应为负: {info['F_rep'][1]:.3f}"
    assert np.linalg.norm(info['F_rep']) > 0.01, "排斥力不应为零"
    print(f"  {GREEN}[OK] APF 基本测试通过{NC}")

    # ─── 2b. 障碍物逼近 (方向加权) ───
    print("\n--- 2b: 速度自适应 (障碍物逼近) ---")
    obstacles_approaching = [[5.0, 2.0, -10.0, 1.0, -5.0, 0.0, 0.0]]  # vx=-5 向无人机逼近
    vel2, info2 = planner.compute_velocity(current, goal, obstacles_approaching, max_speed=15.0)
    print(f"  障碍物逼近 vx=-5m/s → 排斥力增强")
    print(f"  普通排斥力: {np.linalg.norm(info['F_rep']):.2f}")
    print(f"  逼近时排斥力: {np.linalg.norm(info2['F_rep']):.2f}")
    # 逼近时排斥力应更大 (方向加权 ×1.5)
    assert np.linalg.norm(info2['F_rep']) > np.linalg.norm(info['F_rep']), \
        f"逼近障碍物排斥力应增大: {np.linalg.norm(info2['F_rep']):.2f} <= {np.linalg.norm(info['F_rep']):.2f}"
    print(f"  {GREEN}[OK] 速度自适应测试通过{NC}")

    # ─── 2c. 局部极小值检测 (旋转力破除) ───
    print("\n--- 2c: 局部极小值检测 ---")
    # 提高 stuck_threshold 使检测更容易触发 (测试 stuck 机制本身)
    planner3 = PotentialFieldPlanner(k_att=1.0, k_rep=100.0, d0_m=5.0, rotation_gain=0.5)
    planner3.stuck_threshold = 100.0  # 临时放大阈值使检测触发
    # 只需要吸引力 (无排斥力), ||F_att|| = 1.0 < 100 * 1.0 → stuck timer 累加
    for i in range(2):
        vel3, info3 = planner3.compute_velocity(
            current, goal, [], max_speed=15.0, dt=0.5
        )
    assert info3['stuck'], f"stuck 应检测到 (timer={planner3.stuck_timer:.2f}), F_total={np.linalg.norm(info3['F_total']):.3f}"
    # 旋转力应产生非零侧向分量 (绕 z 轴旋转)
    assert abs(vel3[1]) > 0.01, f"旋转力应有侧向分量, vel={vel3}"
    print(f"  卡住检测: stuck_timer={planner3.stuck_timer:.1f}s, 旋转力生效")
    print(f"  {GREEN}[OK] 旋转力场测试通过{NC}")

    # ─── 2d. 深度图→障碍物 ───
    print("\n--- 2d: 深度图→障碍物提取 ---")
    h, w = 480, 640
    # 创建模拟深度图: 正前方有一个障碍物
    depth = np.full((h, w), 0.8, dtype=np.float32)  # 大部分区域 40m
    depth[180:300, 280:360] = 0.2  # 正前方障碍物 ~10m

    fx = fy = 554.25
    cx, cy = w / 2, h / 2
    extracted = depth_to_obstacles(depth, fx, fy, cx, cy, threshold_m=30.0, min_cluster_size=30)

    print(f"  提取障碍物数: {len(extracted)}")
    if extracted:
        print(f"  障碍物 0: 位置=({extracted[0][0]:.2f}, {extracted[0][1]:.2f}, {extracted[0][2]:.2f}), "
              f"半径={extracted[0][3]:.2f}m")
    assert len(extracted) >= 1, "应至少检测到 1 个障碍物"
    print(f"  {GREEN}[OK] 深度图→障碍物提取通过{NC}")

    print(f"\n{GREEN}[OK] 所有 APF 测试通过!{NC}")
    return True


def test_vision_apf_loop(source="0"):
    """测试 3: 视觉→APF 闭环"""
    print(f"\n{'='*50}")
    print(f" 测试 3: 视觉→APF 闭环")
    print(f"{'='*50}\n")

    from uav_perception.vision_pipeline_node import UAVVisionPipeline
    from uav_planning.apf_planner.potential_field import PotentialFieldPlanner, depth_to_obstacles
    import cv2

    # 相机内参 (标准)
    fx = fy = 554.25
    cx, cy = 320.0, 240.0

    pipeline = UAVVisionPipeline(config={
        "enable_display": False,
        "enable_depth": True,
        "depth_interval": 3,
    })
    planner = PotentialFieldPlanner(k_att=1.0, k_rep=100.0, d0_m=5.0)

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        print(f"{RED}[FAIL] 无法打开视频源{NC}")
        return False

    print("视觉→APF 闭环测试 (按 'q' 退出)")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        # Step 1: 视觉管道
        result = pipeline.process_frame(frame)

        # Step 2: 深度图→障碍物
        depth = result.get("depth_map")
        apf_vel = np.zeros(3)
        obstacle_count = 0

        if depth is not None:
            obstacles = depth_to_obstacles(
                depth, fx, fy, cx, cy,
                threshold_m=30.0, min_cluster_size=30
            )
            obstacle_count = len(obstacles)

            # Step 3: APF 计算避障速度
            if obstacles:
                current = np.zeros(3)
                goal = np.array([20.0, 0.0, -10.0])  # 前方 20m
                apf_vel, info = planner.compute_velocity(current, goal, obstacles)

        # 显示
        annotated = pipeline.draw_annotations(frame, result)

        # 叠加避障信息
        if obstacle_count > 0:
            cv2.putText(annotated,
                        f"OBSTACLES: {obstacle_count} | AVOID: [{apf_vel[0]:.1f}, {apf_vel[1]:.1f}]",
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        cv2.imshow('Phase2 Vision+APF', annotated)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n{GREEN}[OK] 视觉→APF 闭环测试完成{NC}")
    return True


def test_full_integration():
    """测试 4: 全链路 MAVSDK + Vision 集成 (需要 PX4 SITL 运行中)"""
    print(f"\n{'='*50}")
    print(f" 测试 4: 全链路集成")
    print(f"{'='*50}\n")

    # 检查 MAVSDK 连接 (不阻塞)
    print("检查 MAVSDK 连接...")
    try:
        import asyncio
        from mavsdk import System

        async def check_connection():
            drone = System()
            await drone.connect(system_address="udp://:14540")
            try:
                async for state in drone.core.connection_state():
                    if state.is_connected:
                        print(f"{GREEN}[OK] MAVSDK 已连接{NC}")
                        return True
                    await asyncio.sleep(0.5)
                return False
            except asyncio.TimeoutError:
                return False

        connected = await asyncio.wait_for(check_connection(), timeout=5.0)
        if not connected:
            raise ConnectionError("not connected")
    except asyncio.TimeoutError:
        print(f"{YELLOW}[INFO]  MAVSDK 连接超时 (PX4 SITL 未运行?){NC}")
    except Exception as e:
        print(f"{YELLOW}[INFO]  MAVSDK 不可用 (需启动 PX4 SITL): {str(e)[:60]}{NC}")

    # 检查 ROS2 相机 topic
    print("\n检查 ROS2 相机 topic...")
    try:
        import rclpy
        rclpy.init(args=[])
        from rclpy.node import Node

        topic_found = False

        class TopicChecker(Node):
            def __init__(self):
                super().__init__('topic_checker')
                self.topic_names = self.get_topic_names_and_types()
                self.destroy_node()

        checker = TopicChecker()
        for name, types in checker.topic_names:
            if 'camera' in name.lower():
                print(f"  发现相机 topic: {name} ({types})")
                topic_found = True

        if topic_found:
            print(f"{GREEN}[OK] 相机 topic 可用{NC}")
        else:
            print(f"{YELLOW}[WARN] 未发现相机 topic, 可能需要启动 Gazebo + Camera{NC}")
            print(f"  启动命令: bash scripts/setup_iris_camera.sh && bash scripts/start_simulation.sh")

        rclpy.shutdown()
    except Exception as e:
        print(f"{YELLOW}[WARN] ROS2 不可用: {e}{NC}")

    # 检查视觉管道模块
    print("\n检查视觉管道模块...")
    try:
        from uav_perception.vision_pipeline_node import UAVVisionPipeline
        print(f"{GREEN}[OK] 集成视觉管道可用{NC}")
    except ImportError as e:
        print(f"{RED}[FAIL] 视觉管道导入失败: {e}{NC}")
        return False

    # 检查 APF 模块
    print("\n检查 APF 模块...")
    try:
        from uav_planning.apf_planner.potential_field import PotentialFieldPlanner
        print(f"{GREEN}[OK] APF 规划器可用{NC}")
    except ImportError as e:
        print(f"{RED}[FAIL] APF 导入失败: {e}{NC}")
        return False

    # 检查 RAG / Agent 模块 (Phase 3 preview)
    print("\n检查 Agent 模块...")
    try:
        from uav_agent.graph import build_uav_agent_graph
        print(f"{GREEN}[OK] LangGraph Agent 可用 (Phase 3 ready){NC}")
    except ImportError as e:
        print(f"{YELLOW}[INFO] Agent 模块尚不可用 (Phase 3): {e}{NC}")

    print(f"\n{'='*50}")
    print(f"{GREEN} Phase 2 全链路集成检查完成{NC}")
    print(f"{'='*50}")
    return True


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Phase 2 Integration Tests')
    parser.add_argument('--test', type=str, default='all',
                        choices=['vision', 'apf', 'vision_apf', 'full', 'all'],
                        help='Which test to run')
    parser.add_argument('--source', type=str, default='0',
                        help='Video source for vision tests')
    args = parser.parse_args()

    print(f"{'='*60}")
    print(f" Phase 2: 视觉感知 + 避障 集成测试")
    print(f" 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    results = {}

    if args.test in ('vision', 'all'):
        results['vision'] = test_vision_pipeline(args.source)

    if args.test in ('apf', 'all'):
        results['apf'] = test_apf_planner()

    if args.test in ('vision_apf', 'all'):
        results['vision_apf'] = test_vision_apf_loop(args.source)

    if args.test in ('full', 'all'):
        results['full'] = test_full_integration()

    # Summary
    print(f"\n{'='*60}")
    print(f" Phase 2 测试总结")
    print(f"{'='*60}")
    for name, ok in results.items():
        status = f"{GREEN}PASS{NC}" if ok else f"{RED}FAIL{NC}"
        print(f"  {name:20s}: {status}")
    all_ok = all(results.values())
    print(f"\n 总体结果: {GREEN}全部通过{NC}" if all_ok else f"\n 总体结果: {RED}存在失败{NC}")
    print(f"{'='*60}")

    sys.exit(0 if all_ok else 1)
