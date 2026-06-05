import sys, os, time, numpy as np, cv2
sys.path.insert(0, 'src')
os.environ["ARK_API_KEY"] = "ark-379433ca-4aa7-42ac-b6c0-c4dd5638dd37-d5b98"
os.environ["DINO_X_API_TOKEN"] = "2bc1f0e067be9f2975a6aee75bd80af3"

from uav_bridge.camera_capture import start_airsim_camera_polling, get_latest_frame
start_airsim_camera_polling(0.5)
time.sleep(3)

# 拿内存帧 (432x768, 被上采样了), 缩小回原始分辨率测试
frame_big = get_latest_frame()
print(f"内存帧: {frame_big.shape}")
frame_raw = cv2.resize(frame_big, (256, 144), interpolation=cv2.INTER_AREA)
print(f"缩小回原始: {frame_raw.shape}")

from uav_perception.grounding_detector import init_detector, detect_objects
init_detector("2bc1f0e067be9f2975a6aee75bd80af3")

# 测试不同阈值
for th in [0.10, 0.12, 0.15, 0.20]:
    objs = detect_objects(frame_raw, "tree . road . building . car . fountain . water . bench . grass", bbox_threshold=th)
    print(f"th={th:.2f}: {len(objs)} objects", end="")
    if objs:
        cats = set(o['category'] for o in objs)
        print(f" -> {cats}")
    else:
        print()

# 也用上采样后的测一下
print("\n--- 上采样后 432x768 ---")
for th in [0.10, 0.12, 0.15]:
    objs = detect_objects(frame_big, "tree . road . building . car . fountain . water . bench . grass", bbox_threshold=th)
    print(f"th={th:.2f}: {len(objs)} objects", end="")
    if objs:
        cats = set(o['category'] for o in objs)
        print(f" -> {cats}")
    else:
        print()
