"""测试本地 Grounding DINO (GPU)"""
import sys
sys.path.insert(0, 'src')
import cv2
import numpy as np
import time

# 生成测试图像：绿矩形 + 蓝矩形
img = np.ones((480, 640, 3), dtype=np.uint8) * 180
cv2.rectangle(img, (100, 200), (200, 350), (0, 140, 0), -1)   # 绿色
cv2.rectangle(img, (350, 180), (500, 300), (120, 50, 0), -1)  # 蓝色

from uav_perception.local_detector import detect_objects, detect_single

print("=== 多目标检测 ===")
t0 = time.time()
objs = detect_objects(img, "green object . blue object", 0.2)
print(f"{len(objs)} 个物体, 耗时 {time.time() - t0:.1f}s")
for o in objs:
    b = [int(v) for v in o["bbox"]]
    print(f"  {o['category']}: {o['score']:.2f} bbox={b}")

print()
print("=== 单目标检测 ===")
r = detect_single(img, "green", 0.15)
if r:
    print(f"找到: {r['category']} score={r['score']:.2f}")
else:
    print("未找到")

print()
print("=== 纯推理速度 Benchmark (3轮) ===")
for i in range(3):
    t0 = time.time()
    objs = detect_objects(img, "car . tree . road", 0.2)
    dt = time.time() - t0
    print(f"  第{i+1}轮: {dt:.1f}s ({len(objs)} 个检测)")

print("测试通过!")
