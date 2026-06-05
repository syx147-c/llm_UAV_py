"""检查分辨率"""
import sys, time
sys.path.insert(0, 'src')
from uav_bridge.camera_capture import start_airsim_camera_polling, get_latest_frame
start_airsim_camera_polling(0.5)
time.sleep(3)
f = get_latest_frame()
if f is not None:
    print(f"分辨率: {f.shape}")
else:
    print("无帧")
