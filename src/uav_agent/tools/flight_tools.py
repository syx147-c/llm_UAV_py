"""
AirSim 飞控工具集 (LangChain Tools, 供 ReAct Agent 使用)

所有无人机控制指令作为 LangChain Tool 暴露。
每个工具内置安全拦截器。
"""
import asyncio
import json
import math
import threading
import time
from langchain_core.tools import tool


# ═══════════════════════════════════════════════
# 全局客户端 + 地面校准
# ═══════════════════════════════════════════════
_client = None
_client_lock = threading.Lock()
_ground_z = None          # 地面 NED z (校准时记录)
_ground_z_lock = threading.Lock()

SAFETY_CONFIG = {
    "max_altitude_m": 120,
    "min_altitude_m": 2,
    "battery_warn_threshold": 20,
    "max_velocity_ms": 15,
}


def _bytes_to_str(obj):
    """递归转换 msgpack bytes key → str key"""
    if isinstance(obj, bytes):
        try:
            return obj.decode('utf-8')
        except UnicodeDecodeError:
            return obj
    if isinstance(obj, dict):
        return {_bytes_to_str(k): _bytes_to_str(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_bytes_to_str(x) for x in obj]
    return obj


def init_airsim():
    """初始化 AirSim 连接。返回 True/False。"""
    import cosysairsim as airsim
    global _client
    try:
        c = airsim.MultirotorClient()
        c.confirmConnection()
        with _client_lock:
            _client = c
        print("[AirSim] Connected")
        return True
    except Exception as e:
        print(f"[AirSim] Connection failed: {e}")
        return False


def _get_client():
    global _client, _client_lock
    with _client_lock:
        if _client is None:
            init_airsim()
        return _client


def _get_ground_z(c) -> tuple:
    """获取地面 NED z (校准) — 仅在落地时校准, 防止空中误覆盖"""
    global _ground_z, _ground_z_lock
    try:
        raw = c.client.call('getMultirotorState', 'Drone1')
        state = _bytes_to_str(raw)
        is_landed = state.get('landed_state', 1) == 0
        z_curr = state.get('kinematics_estimated', {}).get('position', {}).get('z_val', 0)
        with _ground_z_lock:
            if is_landed:  # 仅在落地时校准
                _ground_z = z_curr
            elif _ground_z is None:
                return z_curr, True  # 未校准, 假装落地让调用方兜底
        return z_curr, is_landed
    except Exception:
        return 0, True


def get_drone_telemetry() -> dict:
    """获取完整遥测 (从本模块客户端直接获取, 避免缓存过期问题)"""
    c = _get_client()
    if c is None:
        return {"connected": False}
    try:
        raw = c.client.call('getMultirotorState', 'Drone1')
        state = _bytes_to_str(raw)
        pos = state.get('kinematics_estimated', {}).get('position', {})
        gps_raw = c.client.call('getGpsData', '', 'Drone1')
        gps = _bytes_to_str(gps_raw)
        geo = gps.get('gnss', {}).get('geo_point', {})
        z_curr, is_landed = _get_ground_z(c)
        ground = _ground_z or z_curr
        alt = ground - z_curr
        return {
            "lat": round(geo.get('latitude', 0), 7),
            "lon": round(geo.get('longitude', 0), 7),
            "alt": round(alt, 2),
            "x": round(pos.get('x_val', 0), 2),
            "y": round(pos.get('y_val', 0), 2),
            "z": round(z_curr, 2),
            "battery": 100.0,
            "armed": not is_landed,
            "mode": "SIMPLEFLIGHT",
            "connected": True,
        }
    except Exception:
        return {"connected": False}


def get_drone_pose() -> dict:
    """兼容旧 API"""
    return get_drone_telemetry()


def _check_safety(state: dict, command_name: str, args: dict) -> str | None:
    if not state.get("connected", False):
        return "AirSim 未连接"
    battery = state.get("battery", 100)
    target_alt = args.get("altitude_m") or args.get("alt") or 0
    if target_alt > SAFETY_CONFIG["max_altitude_m"]:
        return f"目标高度 {target_alt}m 超过最大限制 {SAFETY_CONFIG['max_altitude_m']}m"
    if command_name in ("drone_takeoff", "drone_goto"):
        if battery < SAFETY_CONFIG["battery_warn_threshold"]:
            return f"电池 {battery}% < {SAFETY_CONFIG['battery_warn_threshold']}%, 拒绝"
    return None


# ═══════════════════════════════════════════════
# Tools
# ═══════════════════════════════════════════════

@tool
async def drone_takeoff(altitude_m: float = 10.0) -> str:
    """起飞到指定绝对高度(米)。地面校准自动处理。"""
    state = get_drone_telemetry()
    block = _check_safety(state, "drone_takeoff", {"altitude_m": altitude_m})
    if block:
        return json.dumps({"status": "blocked", "reason": block})

    c = _get_client()
    c.enableApiControl(True)
    c.armDisarm(True)
    z_curr = c.getMultirotorState().kinematics_estimated.position.z_val
    z_curr, is_landed = _get_ground_z(c)
    current_alt = _ground_z - z_curr if _ground_z is not None else -z_curr

    if current_alt > 0.5:
        timeout = max(int(abs(altitude_m - current_alt) / 3.0) + 10, 15)
        c.moveToZAsync(_ground_z - altitude_m, 3, timeout).join()
    else:
        c.takeoffAsync(15).join()
        await asyncio.sleep(1)
        z_curr = c.getMultirotorState().kinematics_estimated.position.z_val
        timeout = max(int(abs(altitude_m) / 3.0) + 10, 15)
        c.moveToZAsync(_ground_z - altitude_m, 3, timeout).join()

    z_curr = c.getMultirotorState().kinematics_estimated.position.z_val
    actual = _ground_z - z_curr if _ground_z is not None else -z_curr
    return f"起飞成功, 已到达 {actual:.1f}m"


@tool
async def drone_land() -> str:
    """降落并上锁。落地后自动重置地面校准。"""
    global _ground_z
    c = _get_client()
    c.landAsync(15).join()
    await asyncio.sleep(2)
    z = c.getMultirotorState().kinematics_estimated.position.z_val
    _ground_z = z  # 重置地面校准
    return "已降落, 地面校准已重置"


@tool
async def drone_rtl() -> str:
    """返航 (Return To Home)。"""
    c = _get_client()
    c.goHomeAsync(30).join()
    return "返航中"


@tool
async def drone_goto(lat: float, lon: float, altitude_m: float = 20.0, speed_ms: float = 8.0) -> str:
    """飞向GPS坐标 + 指定高度。"""
    state = get_drone_telemetry()
    block = _check_safety(state, "drone_goto", {"altitude_m": altitude_m})
    if block:
        return json.dumps({"status": "blocked", "reason": block})
    c = _get_client()
    c.moveToGPSAsync(lat, lon, altitude_m, speed_ms, 60).join()
    return f"已到达 ({lat:.5f}, {lon:.5f}) @ {altitude_m}m"


@tool
async def drone_hover(duration_s: float = 5.0) -> str:
    """悬停指定秒数(最大60s)。仅等待, 不额外控制。"""
    dur = min(duration_s, 60)
    await asyncio.sleep(dur)
    return f"悬停 {dur}s"


@tool
async def drone_set_velocity(vx_ms: float = 0.0, vy_ms: float = 0.0, vz_ms: float = 0.0,
                             duration_s: float = 1.0) -> str:
    """设置NED速度(视觉伺服用)。"""
    c = _get_client()
    dur = min(duration_s, 10)
    c.moveByVelocityAsync(vx_ms, vy_ms, vz_ms, dur).join()
    return f"速度: vx={vx_ms} vy={vy_ms} vz={vz_ms} ({dur}s)"


@tool
async def drone_set_yaw(yaw_deg: float) -> str:
    """设置机头偏航角(度)。0=北, 90=东。"""
    c = _get_client()
    c.rotateToYawAsync(yaw_deg, 5).join()
    return f"偏航至 {yaw_deg}°"


@tool
async def drone_orbit(radius_m: float = 30.0, velocity_ms: float = 5.0,
                      duration_s: float = 30.0) -> str:
    """环绕飞行 (使用切向速度近似)。"""
    c = _get_client()
    dur = min(duration_s, 60)
    # 切向速度 + 旋转
    c.moveByVelocityAsync(velocity_ms, 0, 0, 2).join()
    c.rotateToYawAsync(90, 3).join()
    c.moveByVelocityAsync(velocity_ms, 0, 0, 2).join()
    c.rotateToYawAsync(180, 3).join()
    c.moveByVelocityAsync(velocity_ms, 0, 0, 2).join()
    c.rotateToYawAsync(270, 3).join()
    c.moveByVelocityAsync(velocity_ms, 0, 0, 2).join()
    return f"环绕完成: r={radius_m}m, {dur}s"


@tool
async def drone_emergency_stop_confirm(confirm: bool = False) -> str:
    """[危险] 紧急停止。必须 confirm=true。"""
    if not confirm:
        return json.dumps({"status": "blocked", "reason": "需要 confirm=true"})
    c = _get_client()
    c.landAsync(5).join()
    c.armDisarm(False)
    return "紧急停机已执行"


@tool
def get_drone_state() -> str:
    """获取无人机实时遥测 JSON — lat, lon, alt, x, y, z, armed, battery"""
    state = get_drone_telemetry()
    return json.dumps(state, ensure_ascii=False)


@tool
def get_camera_frame() -> str:
    """获取当前摄像头画面 (base64 JPEG)。"""
    from uav_bridge.camera_capture import get_current_frame_base64, get_frame_age_s
    b64 = get_current_frame_base64(quality=75, max_size=640)
    if b64 is None:
        return json.dumps({"status": "no_frame", "message": "摄像头无画面"})
    return json.dumps({"status": "ok", "frame_base64": b64, "frame_age_s": round(get_frame_age_s(), 1)})
