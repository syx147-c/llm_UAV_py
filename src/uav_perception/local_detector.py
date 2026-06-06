"""
检测器 — Grounding DINO 统一入口 (本地/云端自适应)

设置 GDINO_CLOUD_URL 环境变量可切换云端推理:
  export GDINO_CLOUD_URL=http://your-gpu-server:8765

不设置则使用本地 GPU/CPU。
提供与 DINO-X 完全相同的输出格式。
"""
import os
import numpy as np
from typing import Optional

_DETECTOR = None
_CLOUD_URL = os.getenv("GDINO_CLOUD_URL", "")


def _load_detector(device: str = "cuda"):
    """加载 Grounding DINO 模型 (懒加载, 默认GPU) — 仅本地模式"""
    global _DETECTOR
    if _DETECTOR is not None:
        return _DETECTOR

    import torch
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from transformers import pipeline
    model_id = "IDEA-Research/grounding-dino-base"
    _DETECTOR = pipeline(
        "zero-shot-object-detection",
        model=model_id,
        device=device,
        local_files_only=True
    )
    print(f"[GDINO] 模型已加载: {model_id} on {device}")

    return _DETECTOR


def _cloud_detect(image_rgb, text_prompt: str, bbox_threshold: float,
                  max_size: int) -> list:
    """通过 HTTP 调用云端 GDINO 服务"""
    import base64
    import cv2

    # RGB → JPEG → base64
    _, buf = cv2.imencode('.jpg', cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                          [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64 = base64.b64encode(buf).decode('utf-8')

    import urllib.request
    import json as _json
    body = _json.dumps({
        "image_base64": img_b64,
        "labels": text_prompt.replace(".", ","),
        "threshold": bbox_threshold,
        "max_size": max_size,
    }).encode('utf-8')

    req = urllib.request.Request(
        f"{_CLOUD_URL}/detect",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = _json.loads(resp.read().decode('utf-8'))
    return data.get("objects", [])


def _to_pil(image_rgb):
    """RGB numpy array → PIL Image (输入已是RGB, 不做转换)"""
    from PIL import Image
    return Image.fromarray(image_rgb)


def _parse_labels(text_prompt: str) -> list:
    """'tree . road . building' → ['tree', 'road', 'building']"""
    return [s.strip() for s in text_prompt.replace(" . ", ",").replace(".", ",").split(",") if s.strip()]


def _filter_objects(objects: list, frame_h: int, frame_w: int,
                    max_area_ratio: float = 0.65,
                    min_confidence: float = 0.0) -> list:
    """过滤误检:
    - bbox 面积 > max_area_ratio * 帧面积 → 全帧幻觉, 丢弃
    - confidence < min_confidence → 丢弃
    - 重叠 bbox (IoU > 0.8) 保留置信度更高的
    """
    if not objects:
        return []
    frame_area = frame_w * frame_h
    # 1. 过滤全帧和低置信度
    valid = []
    for o in objects:
        x1, y1, x2, y2 = o["bbox"]
        area = (x2 - x1) * (y2 - y1)
        if area > frame_area * max_area_ratio:
            continue  # 全帧幻觉
        if o.get("score", 0) < min_confidence:
            continue
        valid.append(o)
    if not valid:
        return []
    # 2. NMS 去重 (贪心, 按置信度排序)
    valid.sort(key=lambda o: o.get("score", 0), reverse=True)
    kept = []
    for o in valid:
        x1, y1, x2, y2 = o["bbox"]
        overlap = False
        for k in kept:
            kx1, ky1, kx2, ky2 = k["bbox"]
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            if ix1 < ix2 and iy1 < iy2:
                i_area = (ix2 - ix1) * (iy2 - iy1)
                o_area = (x2 - x1) * (y2 - y1)
                if o_area > 0 and i_area / o_area > 0.8:
                    overlap = True
                    break
        if not overlap:
            kept.append(o)
    return kept


def detect_objects(image_rgb, text_prompt: str, bbox_threshold: float = 0.2,
                   max_size: int = 640) -> list:
    """
    检测入口 — 根据 GDINO_CLOUD_URL 自动选择云端/本地推理。

    Returns:
        [{"bbox": [x1,y1,x2,y2], "category": str, "score": float}, ...]
    """
    if image_rgb is None:
        return []

    h, w = image_rgb.shape[:2]  # 原始尺寸, 用于过滤和 bbox 映射

    # === 云端模式 ===
    if _CLOUD_URL:
        import time as _time
        _t0 = _time.time()
        print(f"[GDINO] 云端推理 {_CLOUD_URL} ...")
        try:
            results = _cloud_detect(image_rgb, text_prompt, bbox_threshold, max_size)
            before = len(results)
            if before > 0:
                print(f"[GDINO] 原始结果: {[(o['category'], o['score'], [int(v) for v in o['bbox']]) for o in results[:5]]}")
            results = _filter_objects(results, h, w)
            print(f"[GDINO] 云端完成 ({_time.time() - _t0:.1f}s), 检出{len(results)}个 (过滤前{before}个)")
        except Exception as e:
            print(f"[GDINO] 云端失败: {e}")
            return []
        return results

    # === 本地模式 ===
    scale = 1.0
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        import cv2
        image_rgb = cv2.resize(image_rgb, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)

    pil_img = _to_pil(image_rgb)
    labels = _parse_labels(text_prompt)

    import time as _time
    _t0 = _time.time()
    print(f"[GDINO] 推理中... (输入{image_rgb.shape[1]}x{image_rgb.shape[0]}, 标签:{labels})")
    detector = _load_detector()
    results = detector(pil_img, candidate_labels=labels, threshold=bbox_threshold)
    print(f"[GDINO] 推理完成 ({_time.time() - _t0:.1f}s), 检出{len(results)}个")

    objects = []
    inv_scale = 1.0 / scale if scale != 1.0 else 1.0
    for r in results:
        objects.append({
            "bbox": [
                round(r["box"]["xmin"] * inv_scale, 1),
                round(r["box"]["ymin"] * inv_scale, 1),
                round(r["box"]["xmax"] * inv_scale, 1),
                round(r["box"]["ymax"] * inv_scale, 1),
            ],
            "category": r["label"],
            "score": round(r["score"], 2),
        })
    return _filter_objects(objects, h, w)


def detect_single(image_rgb, target_name: str, bbox_threshold: float = 0.25) -> Optional[dict]:
    """检测单个目标, 返回最佳匹配"""
    objects = detect_objects(image_rgb, target_name, bbox_threshold=bbox_threshold)
    if not objects:
        return None
    # 过滤超大 bbox (>80% 画面)
    h, w = image_rgb.shape[:2]
    frame_area = w * h
    valid = [o for o in objects
             if (o["bbox"][2] - o["bbox"][0]) * (o["bbox"][3] - o["bbox"][1]) < frame_area * 0.8]
    if not valid:
        return None
    # 严格匹配
    target_lower = target_name.lower()
    matches = [o for o in valid if target_lower in o["category"].lower()]
    if matches:
        return max(matches, key=lambda o: o["score"])
    return max(valid, key=lambda o: o["score"])  # 宽松匹配
