"""
共享 AirSim 基础设施 — 线程安全客户端管理 + 地面校准 + 工具函数

code_agent, visual_navigation, flight_tools 均通过此模块访问 AirSim,
避免多个模块各自维护独立客户端/地面校准导致的不一致。
"""
import threading
from typing import Optional


# ═══════════════════════════════════════════════
# 线程安全客户端管理
# ═══════════════════════════════════════════════
_CLIENTS: dict = {}
_CLIENTS_LOCK = threading.Lock()


def get_client():
    """
    获取当前线程的 AirSim 客户端 (线程安全, 延迟创建, 连接复用+断线重建)。
    """
    import cosysairsim as airsim
    import asyncio
    tid = threading.current_thread().ident
    with _CLIENTS_LOCK:
        if tid in _CLIENTS:
            c = _CLIENTS[tid]
            try:
                # 快速检查连接, msgpackrpc 无响应时 2s 超时
                import socket
                old_timeout = socket.getdefaulttimeout()
                socket.setdefaulttimeout(2.0)
                try:
                    c.client.call('getServerVersion')
                    return c
                finally:
                    socket.setdefaulttimeout(old_timeout)
            except Exception:
                del _CLIENTS[tid]
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        c = airsim.MultirotorClient()
        c.confirmConnection()
        _CLIENTS[tid] = c
        return c


# ═══════════════════════════════════════════════
# 共享地面校准 (持久化到磁盘, 服务器重启不丢)
# ═══════════════════════════════════════════════
_GROUND_Z: Optional[float] = None
_GROUND_Z_LOCK = threading.Lock()
_GROUND_Z_FILE = None


def _get_ground_z_file() -> str:
    """地面校准持久化文件路径"""
    import os
    from pathlib import Path
    global _GROUND_Z_FILE
    if _GROUND_Z_FILE is None:
        cache_dir = Path(__file__).resolve().parents[2] / ".cache"
        cache_dir.mkdir(exist_ok=True)
        _GROUND_Z_FILE = str(cache_dir / "ground_calibration.json")
    return _GROUND_Z_FILE


def _load_persisted_ground_z() -> Optional[float]:
    """从磁盘恢复上次的地面校准值"""
    import json, os
    fpath = _get_ground_z_file()
    if os.path.exists(fpath):
        try:
            with open(fpath, 'r') as f:
                data = json.load(f)
            return float(data.get('ground_z', 0))
        except Exception:
            pass
    return None


def _save_persisted_ground_z(z: float):
    """持久化地面校准值到磁盘"""
    import json
    try:
        with open(_get_ground_z_file(), 'w') as f:
            json.dump({'ground_z': z}, f)
    except Exception:
        pass


# 模块导入时尝试从磁盘恢复
_persisted = _load_persisted_ground_z()
if _persisted is not None:
    _GROUND_Z = _persisted


def get_ground_z(client=None) -> float:
    """
    获取地面 NED z 值。
    落地时总是重新校准 (覆盖过期磁盘值), 空中不校准。
    """
    global _GROUND_Z, _GROUND_Z_LOCK
    if client is None:
        client = get_client()
    try:
        # 落地校准必须强制刷新 (读最新状态), 空中用缓存
        raw = client.client.call('getMultirotorState', 'Drone1')
        state = _bytes_to_str(raw)
        z = state.get('kinematics_estimated', {}).get('position', {}).get('z_val', 0)
        landed = state.get('landed_state', 0) == 0
        with _GROUND_Z_LOCK:
            if landed:
                _GROUND_Z = z
                _save_persisted_ground_z(z)
            elif _GROUND_Z is None:
                restored = _load_persisted_ground_z()
                if restored is not None and restored != 0.0:
                    _GROUND_Z = restored
                    print(f"[GroundZ] 磁盘恢复: {_GROUND_Z}")
                else:
                    return None
        return _GROUND_Z
    except Exception:
        with _GROUND_Z_LOCK:
            return _GROUND_Z


# ═══════════════════════════════════════════════
# 状态缓存 — 避免短时间内重复 RPC 调用
# ═══════════════════════════════════════════════
_STATE_CACHE = {"ts": 0, "data": None}
_STATE_CACHE_LOCK = threading.Lock()
_STATE_CACHE_TTL = 0.1  # 100ms


def _get_cached_state(client=None):
    """获取 MultirotorState, 100ms 内重复调用返回缓存"""
    import time as _time
    now = _time.time()
    with _STATE_CACHE_LOCK:
        if now - _STATE_CACHE["ts"] < _STATE_CACHE_TTL and _STATE_CACHE["data"] is not None:
            return _STATE_CACHE["data"]
    if client is None:
        client = get_client()
    raw = client.client.call('getMultirotorState', 'Drone1')
    state = _bytes_to_str(raw)
    with _STATE_CACHE_LOCK:
        _STATE_CACHE["ts"] = _time.time()
        _STATE_CACHE["data"] = state
    return state


def get_drone_yaw(client=None) -> float:
    """获取无人机当前偏航角 (度, 0=北, 90=东)"""
    import math
    try:
        state = _get_cached_state(client)
        orient = state.get('kinematics_estimated', {}).get('orientation', {})
        w = orient.get('w_val', 1.0)
        x = orient.get('x_val', 0.0)
        y = orient.get('y_val', 0.0)
        z = orient.get('z_val', 0.0)
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
        return yaw % 360.0
    except Exception:
        return 0.0


# ═══════════════════════════════════════════════
# 硬安全限制 (LLM 无法绕过, 飞控层强制执行)
# ═══════════════════════════════════════════════

SAFETY = {
    "max_altitude_m": 120.0,       # 绝对最大高度
    "max_distance_from_home_m": 300.0,  # 离起飞点最远距离
    "min_altitude_m": 1.0,         # 最低安全高度 (降落除外)
    "max_single_step_m": 50.0,     # 单步最大移动距离 (防LLM生成超长跳)
    "auto_rtl_on_violation": True, # 突破限制时自动返航
}

_HOME_POSITION = None       # 起飞点 (NED x, y, z)
_HOME_LOCK = threading.Lock()


def set_home_position(x: float, y: float, z: float):
    """记录起飞点 (首次起飞时调用)"""
    global _HOME_POSITION
    with _HOME_LOCK:
        if _HOME_POSITION is None:
            _HOME_POSITION = (x, y, z)


def get_home_position():
    """获取起飞点"""
    with _HOME_LOCK:
        return _HOME_POSITION


def get_drone_position(client=None):
    """获取无人机当前 NED 位置 {x, y, z, alt, landed}"""
    if client is None:
        client = get_client()
    raw = client.client.call('getMultirotorState', 'Drone1')
    state = _bytes_to_str(raw)
    pos = state.get('kinematics_estimated', {}).get('position', {})
    x = pos.get('x_val', 0)
    y = pos.get('y_val', 0)
    z = pos.get('z_val', 0)
    ground = get_ground_z(client) or 0.0
    return {
        'x': round(x, 2),
        'y': round(y, 2),
        'z': round(z, 2),
        'alt': round(ground - z, 2),
        'landed': state.get('landed_state', 1) == 0,
    }


def check_safety(target_x: float, target_y: float, target_z: float,
                 client=None) -> str | None:
    """
    硬安全拦截。检查目标位置是否突破限制。
    返回 None = 安全, 返回 str = 被拦截的原因。
    此函数在飞控层调用，LLM 生成的任何代码都无法绕过。
    """
    pos = get_drone_position(client)
    home = get_home_position()

    # 高度检查
    ground = get_ground_z(client) or 0.0
    target_alt = ground - target_z
    if target_alt > SAFETY['max_altitude_m']:
        return f"SAFETY_BLOCK: 目标高度 {target_alt:.1f}m > 最大 {SAFETY['max_altitude_m']}m"

    # 距离检查 (仅当已设 home 时)
    if home:
        dist = ((target_x - home[0])**2 + (target_y - home[1])**2)**0.5
        if dist > SAFETY['max_distance_from_home_m']:
            return f"SAFETY_BLOCK: 目标距起飞点 {dist:.0f}m > 最大 {SAFETY['max_distance_from_home_m']}m"

    # 最低高度 (非降落)
    if target_alt < SAFETY['min_altitude_m'] and target_alt > 0.3:
        return f"SAFETY_BLOCK: 目标高度 {target_alt:.1f}m < 最低 {SAFETY['min_altitude_m']}m"

    # 速度/加速度动态检查 (借鉴 NavRL 安全屏障机制)
    if pos:
        dx = target_x - pos['x']
        dy = target_y - pos['y']
        dz = target_z - pos['z']
        step_dist = (dx**2 + dy**2 + dz**2)**0.5
        if step_dist > SAFETY.get('max_single_step_m', 50.0):
            return f"SAFETY_BLOCK: 单步移动 {step_dist:.0f}m > 最大 {SAFETY['max_single_step_m']}m, 请分段飞行"

    return None


def emergency_stop(client=None) -> str:
    """
    紧急: 立即强制降落。可在任意时刻调用, 绕过 LLM。
    """
    if client is None:
        client = get_client()
    try:
        ground = get_ground_z(client) or 0.0
        pos = get_drone_position(client)
        # 先悬停稳定
        client.hoverAsync().join()
        # 强制下降到地面
        client.moveToZAsync(ground, 2, 10).join()
        import time
        time.sleep(2)
        # 上锁
        client.armDisarm(False)
        return f"EMERGENCY_STOP: 已迫降至 z={ground:.1f}, 位置 x={pos['x']} y={pos['y']}"
    except Exception as e:
        return f"EMERGENCY_STOP: 失败 ({e})"


# ═══════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════

def bytes_to_str(obj):
    """递归转换 msgpack bytes key → str key"""
    if isinstance(obj, bytes):
        try:
            return obj.decode('utf-8')
        except UnicodeDecodeError:
            return obj
    if isinstance(obj, dict):
        return {bytes_to_str(k): bytes_to_str(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [bytes_to_str(x) for x in obj]
    return obj


def extract_json(text: str) -> Optional[dict]:
    """从 LLM 响应中安全提取最外层 JSON 对象 (栈式括号匹配, 处理嵌套)"""
    import json
    start = text.find('{')
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i+1])
                    except json.JSONDecodeError:
                        break  # 解析失败, 尝试下一个 {
        start = text.find('{', start + 1)
    return None


# ═══════════════════════════════════════════════
# 内部函数
# ═══════════════════════════════════════════════

def _bytes_to_str(obj):
    """bytes_to_str 的私有别名, 供本模块内部使用"""
    return bytes_to_str(obj)
