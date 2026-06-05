"""
摄像头帧捕获 — 通过 AirSim simGetImages API

将最新帧存入内存缓存, 供 VLA Agent 和视觉工具读取。
"""
import base64
import time
import threading
import numpy as np
from typing import Optional


# 最新帧缓存
_latest_frame: Optional[np.ndarray] = None
_latest_frame_time: float = 0
_lock = threading.Lock()


def set_latest_frame(frame: np.ndarray):
    """更新最新帧缓存"""
    global _latest_frame, _latest_frame_time
    with _lock:
        _latest_frame = frame.copy()
        _latest_frame_time = time.time()


def get_latest_frame() -> Optional[np.ndarray]:
    """获取最新原始帧 (RGB numpy array)"""
    with _lock:
        return _latest_frame.copy() if _latest_frame is not None else None


def get_current_frame_base64(quality: int = 75, max_size: int = 640) -> Optional[str]:
    """
    获取当前摄像头帧的 base64 JPEG 编码。
    优先从内存缓存, 不可用时从 AirSim 直接拉取。

    Returns:
        "data:image/jpeg;base64,xxxx" 或 None
    """
    import cv2
    frame = get_latest_frame()
    if frame is None:
        # 从 AirSim 直接拉取一帧
        frame = _capture_frame_from_airsim()
        if frame is not None:
            set_latest_frame(frame)

    if frame is None:
        return None
    try:
        h, w = frame.shape[:2]
        if max(w, h) > max_size:
            scale = max_size / max(w, h)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        # frame is RGB, imencode expects BGR
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode('.jpg', frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        b64 = base64.b64encode(buf).decode('utf-8')
        return f"data:image/jpeg;base64,{b64}"
    except Exception:
        return None


def get_frame_age_s() -> float:
    """获取最新帧的年龄 (秒)"""
    with _lock:
        if _latest_frame_time == 0:
            return 999.0
        return time.time() - _latest_frame_time


def _capture_frame_from_airsim() -> Optional[np.ndarray]:
    """从 AirSim 拉取摄像头画面。优先用 simGetImage (高分辨率 PNG), 回退到 simGetImages"""
    import cosysairsim as airsim
    import io as _io
    try:
        c = _get_or_create_camera_client()
        if c is None:
            return None

        # 方法1: simGetImage 返回 PNG, 用 cv2 解码 (可能分辨率更高)
        try:
            png_data = c.simGetImage("0", airsim.ImageType.Scene)
            if png_data and len(png_data) > 100:
                import cv2
                img_bgr = cv2.imdecode(np.frombuffer(png_data, np.uint8), cv2.IMREAD_COLOR)
                if img_bgr is not None:
                    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            pass

        # 方法2: 回退到 simGetImages (低分辨率)
        responses = c.simGetImages([
            airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)
        ])
        if responses and len(responses) > 0 and responses[0].height > 0:
            data = responses[0].image_data_uint8
            h, w = responses[0].height, responses[0].width
            channels = len(data) // (h * w) if h * w > 0 else 0
            if channels in (1, 3, 4):
                img = data.reshape(h, w, channels)
                if channels == 4:
                    img = img[:, :, :3]  # RGBA→RGB
                elif channels == 1:
                    img = np.repeat(img, 3, axis=2)  # Gray→RGB
                return img
            elif channels > 0:
                return data.reshape(h, w, min(channels, 3))[:, :, :3]
    except Exception:
        pass
    return None


# ═══════════════════════════════════════════════
# AirSim 帧轮询 (后台线程, 每500ms拉一帧)
# ═══════════════════════════════════════════════
_polling_active = False
_poll_thread = None


def start_airsim_camera_polling(interval_s: float = 0.5):
    """启动后台 AirSim 摄像头轮询"""
    global _polling_active, _poll_thread
    if _polling_active:
        return
    _polling_active = True
    _poll_thread = threading.Thread(target=_camera_poll_loop,
                                    args=(interval_s,), daemon=True)
    _poll_thread.start()
    print(f"[AirSimCamera] Polling started ({interval_s}s interval)")


_camera_client = None
_camera_client_lock = threading.Lock()


def _get_or_create_camera_client():
    """获取或创建摄像头专用 AirSim 客户端 (独立于 flight_tools, 避免跨线程 msgpackrpc 冲突)"""
    import cosysairsim as airsim
    global _camera_client
    with _camera_client_lock:
        if _camera_client is None:
            import io as _io, os as _os
            try:
                _camera_client = airsim.MultirotorClient()
                _camera_client.confirmConnection()
                print("[AirSimCamera] Camera client connected")
            except Exception as e:
                print(f"[AirSimCamera] Camera client connection failed: {e}")
                _camera_client = None
        return _camera_client


_frame_poll_count = 0
def _camera_poll_loop(interval_s: float):
    global _polling_active, _frame_poll_count
    while _polling_active:
        try:
            frame = _capture_frame_from_airsim()
            if frame is not None:
                set_latest_frame(frame)
                _frame_poll_count += 1
                if _frame_poll_count == 1:
                    print(f"[AirSimCamera] First frame captured! Shape: {frame.shape}")
                if _frame_poll_count % 20 == 0:
                    print(f"[AirSimCamera] {_frame_poll_count} frames captured")
        except Exception as e:
            if _frame_poll_count == 0:
                print(f"[AirSimCamera] Frame capture error: {e}")
        time.sleep(interval_s)


def stop_airsim_camera_polling():
    global _polling_active
    _polling_active = False
