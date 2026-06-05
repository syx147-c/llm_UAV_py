"""
MAVSDK-Python 服务端

提供全局 MAVSDK System 实例，连接 PX4 SITL。
Agent 通过此模块与飞控通信。

在 agent_server.py 启动时调用 init_mavsdk() 初始化连接。
"""
import asyncio
from typing import Optional
from mavsdk import System

# ═══════════════════════════════════════════════
# 全局单例
# ═══════════════════════════════════════════════
_drone: Optional[System] = None
_connected: bool = False


async def init_mavsdk(address: str = "udp://:14540") -> bool:
    """
    初始化 MAVSDK 连接 (必须在使用前调用一次)。

    在 asyncio event loop 中运行，连接到 PX4 SITL。
    超时 10 秒, 避免阻塞服务器启动。
    """
    global _drone, _connected
    if _connected:
        return True

    if _drone is None:
        _drone = System()

    print(f"[MAVSDK] Connecting to PX4 SITL at {address} ...")
    try:
        await _drone.connect(system_address=address)

        connected = await asyncio.wait_for(_await_connection(), timeout=10.0)
        if connected:
            _connected = True
            print("[MAVSDK] ✓ Connected to PX4 SITL")
        return connected
    except asyncio.TimeoutError:
        print("[MAVSDK] Connection timeout (PX4 not running?), continuing without MAVSDK")
        return False
    except Exception as e:
        print(f"[MAVSDK] Connect failed: {e}")
        return False


def get_mavsdk_drone() -> System:
    """
    获取全局 MAVSDK drone 实例。

    需先调用 init_mavsdk() 建立连接。
    """
    global _drone
    if _drone is None:
        _drone = System()
    return _drone


async def _await_connection() -> bool:
    """等待 MAVSDK 连接状态变为 True (超时由调用方处理)"""
    global _drone
    async for state in _drone.core.connection_state():
        if state.is_connected:
            return True
        await asyncio.sleep(0.2)
    return False


def is_connected() -> bool:
    return _connected


async def connect_mavsdk(address: str = "udp://:14540",
                         timeout_s: float = 30.0) -> bool:
    """
    连接到 PX4 SITL MAVLink。

    Args:
        address: PX4 MAVLink 地址 (默认 SITL udp://:14540)
        timeout_s: 连接超时

    Returns:
        是否连接成功
    """
    global _drone, _connected

    if _drone is None:
        _drone = System()

    print(f"Connecting to PX4 at {address}...")
    await _drone.connect(system_address=address)

    # 等待连接
    try:
        async for state in _drone.core.connection_state():
            if state.is_connected:
                _connected = True
                print("MAVSDK connected!")
                return True
            await asyncio.sleep(0.1)
    except asyncio.TimeoutError:
        print(f"Connection timeout after {timeout_s}s")
        return False

    return False


async def wait_for_readiness(drone: Optional[System] = None) -> bool:
    """
    等待无人机就绪 (GPS + IMU 校准完成)。

    Returns:
        是否就绪
    """
    if drone is None:
        drone = get_mavsdk_drone()

    print("Waiting for drone readiness...")

    try:
        async for health in drone.telemetry.health():
            if health.is_global_position_ok and health.is_home_position_ok:
                print("Drone ready (GPS + Home OK)")
                return True
            await asyncio.sleep(0.5)
    except Exception as e:
        print(f"Readiness check failed: {e}")
        return False

    return False


async def close_mavsdk():
    """关闭 MAVSDK 连接"""
    global _drone, _connected
    if _drone:
        await _drone.close()
        _drone = None
        _connected = False
        print("MAVSDK disconnected")


# ═══════════════════════════════════════════════
# 独立运行测试
# ═══════════════════════════════════════════════
async def main():
    ok = await connect_mavsdk()
    if not ok:
        print("Failed to connect")
        return

    ready = await wait_for_readiness()
    if not ready:
        print("Drone not ready")
        return

    print("Connection test passed!")
    await close_mavsdk()


if __name__ == "__main__":
    asyncio.run(main())
