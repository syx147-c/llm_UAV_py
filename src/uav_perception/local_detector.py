"""
本地检测器 — Grounding DINO (免费, GPU/CPU, DINO-X 平替)

提供与 DINO-X 完全相同的输出格式, 零 API 成本。
"""
import os
import numpy as np
from typing import Optional

_DETECTOR = None


def _load_detector(device: str = "cuda"):
    """加载 Grounding DINO 模型 (懒加载, 默认GPU)"""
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


def _to_pil(image_bgr):
    """BGR numpy array → PIL RGB Image"""
    import cv2
    from PIL import Image
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _parse_labels(text_prompt: str) -> list:
    """'tree . road . building' → ['tree', 'road', 'building']"""
    return [s.strip() for s in text_prompt.replace(" . ", ",").replace(".", ",").split(",") if s.strip()]


def detect_objects(image_bgr, text_prompt: str, bbox_threshold: float = 0.2) -> list:
    """
    本地检测, 输出格式与 DINO-X API 完全一致。

    Returns:
        [{"bbox": [x1,y1,x2,y2], "category": str, "score": float}, ...]
    """
    if image_bgr is None:
        return []

    pil_img = _to_pil(image_bgr)
    labels = _parse_labels(text_prompt)

    detector = _load_detector()
    results = detector(pil_img, candidate_labels=labels, threshold=bbox_threshold)

    objects = []
    for r in results:
        objects.append({
            "bbox": [
                r["box"]["xmin"], r["box"]["ymin"],
                r["box"]["xmax"], r["box"]["ymax"]
            ],
            "category": r["label"],
            "score": round(r["score"], 2),
        })
    return objects


def detect_single(image_bgr, target_name: str, bbox_threshold: float = 0.15) -> Optional[dict]:
    """检测单个目标, 返回最佳匹配"""
    objects = detect_objects(image_bgr, target_name, bbox_threshold=bbox_threshold)
    if not objects:
        return None
    # 过滤超大 bbox (>80% 画面)
    h, w = image_bgr.shape[:2]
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
