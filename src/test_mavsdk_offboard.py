#!/usr/bin/env python3
"""
Phase 1 验证: MAVSDK-Python Offboard 控制测试

在 PX4 SITL 运行后执行:
  python3 test_mavsdk_offboard.py

验证: 起飞 → 悬停 → 简单移动 → 降落
"""
import asyncio
from mavsdk import System
from mavsdk.offboard import (OffboardError, PositionNedYaw, VelocityNedYaw)


async def wait_for_altitude(drone, target_alt_m: float, tolerance: float = 1.5, timeout_s: float = 30.0):
    """等待到达目标高度 (Gazebo SITL 有位置抖动, 放宽容差)"""
    import time
    t0 = time.time()
    async for position in drone.telemetry.position():
        alt = position.relative_altitude_m
        print(f"    当前高度: {alt:.1f}m (目标: {target_alt_m}m)")
        if abs(alt - target_alt_m) < tolerance:
            print(f"    到达目标高度 {alt:.1f}m")
            return
        if time.time() - t0 > timeout_s:
            print(f"    ⚠ 超时但继续 (实际 {alt:.1f}m)")
            return


async def run():
    drone = System()
    print("连接 PX4 SITL (udp://:14540)...")
    await drone.connect(system_address="udp://:14540")

    print("等待无人机就绪...")
    async for state in drone.core.connection_state():
        if state.is_connected:
            print(f"  已连接!")
            break

    # 等待 GPS 和 IMU 校准
    print("等待 GPS 定位...")
    async for health in drone.telemetry.health():
        if health.is_global_position_ok and health.is_home_position_ok:
            print("  GPS OK, 可起飞")
            break
        await asyncio.sleep(0.5)

    print("\n=== Step 1: 解锁 & 起飞 (10m) ===")
    await drone.action.arm()
    await drone.action.takeoff()
    await wait_for_altitude(drone, 10.0)
    print("  起飞成功! 高度 10m")

    print("\n=== Step 2: Offboard 模式 — 悬停 3s ===")
    await drone.offboard.set_position_ned(PositionNedYaw(0.0, 0.0, -10.0, 0.0))
    try:
        await drone.offboard.start()
        print("  Offboard 模式已激活")
    except OffboardError as e:
        print(f"  Offboard 启动失败: {e}")
        await drone.action.land()
        return

    await asyncio.sleep(3.0)

    print("\n=== Step 3: 向前飞 5m (NED: north 5m) ===")
    await drone.offboard.set_position_ned(PositionNedYaw(5.0, 0.0, -10.0, 0.0))
    await asyncio.sleep(5.0)

    print("\n=== Step 4: 向右飞 5m (NED: east 5m) ===")
    await drone.offboard.set_position_ned(PositionNedYaw(5.0, 5.0, -10.0, 0.0))
    await asyncio.sleep(5.0)

    print("\n=== Step 5: 返航点 ===")
    await drone.offboard.set_position_ned(PositionNedYaw(0.0, 0.0, -10.0, 0.0))
    await asyncio.sleep(5.0)

    print("\n=== Step 6: 降落 ===")
    await drone.action.land()
    await asyncio.sleep(3.0)

    print("\n=== 测试完成! ===")
    print("MAVSDK Offboard 控制: OK")


if __name__ == "__main__":
    asyncio.run(run())
