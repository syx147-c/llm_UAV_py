"""测试本地 Grounding DINO - 通过 modelscope 下载"""
import sys, time, cv2
sys.path.insert(0, 'src')

from uav_bridge.camera_capture import start_airsim_camera_polling, get_latest_frame
start_airsim_camera_polling(0.5)
time.sleep(3)

frame = get_latest_frame()
if frame is None:
    print("无帧, 先启动UE5")
    exit()
print(f"帧: {frame.shape}")

# 通过 modelscope 下载模型 (国内可访问)
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from uav_perception.local_detector import detect_objects
objs = detect_objects(frame, "tree . road . building . car . fountain . water", 0.2)
print(f"检测到 {len(objs)} 个物体:")
for o in objs:
    b = [int(v) for v in o["bbox"]]
    print(f"  {o['category']} score={o['score']:.2f} bbox={b}")
