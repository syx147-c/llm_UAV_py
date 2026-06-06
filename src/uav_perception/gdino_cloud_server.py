"""
GDINO 云端推理服务 — 部署在 AutoDL / 任何 GPU 服务器

启动:  python gdino_cloud_server.py --port 8765
       (首次启动自动下载模型, 约 2-3 分钟)

依赖:  pip install fastapi uvicorn transformers torch pillow numpy opencv-python

API:
  POST /detect   body: {"image_base64": "...", "labels": "car . tree", "threshold": 0.2}
  GET  /health   返回: {"status": "ready", "model": "grounding-dino-base", "device": "cuda"}

推荐 AutoDL 配置: T4/16GB, PyTorch 镜像, 按量~1.5元/小时
"""
import os
import io
import base64
import argparse
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional

# ═══════════════════════════════════════
# 全局模型单例 (启动时加载, 常驻 GPU)
# ═══════════════════════════════════════
_DETECTOR = None
_DEVICE = "cuda"


def _load_model():
    global _DETECTOR
    if _DETECTOR is not None:
        return
    import torch
    from transformers import pipeline
    print(f"[Startup] CUDA available: {torch.cuda.is_available()}")
    print(f"[Startup] GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    _DETECTOR = pipeline(
        "zero-shot-object-detection",
        model="IDEA-Research/grounding-dino-base",
        device=0 if torch.cuda.is_available() else -1,
    )
    print("[Startup] GDINO model loaded.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(title="GDINO Cloud Detector", lifespan=lifespan)


class DetectRequest(BaseModel):
    image_base64: str
    labels: str  # "car . tree . building"
    threshold: float = 0.2
    max_size: int = 640


class DetectionResult(BaseModel):
    bbox: List[float]  # [x1, y1, x2, y2]
    category: str
    score: float


@app.get("/health")
async def health():
    import torch
    return {
        "status": "ready" if _DETECTOR is not None else "loading",
        "model": "IDEA-Research/grounding-dino-base",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.post("/detect")
async def detect(req: DetectRequest):
    if _DETECTOR is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    import cv2
    from PIL import Image

    # 解码 base64 → numpy RGB
    try:
        img_bytes = base64.b64decode(req.image_base64)
        img_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid image")
        image_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image decode error: {e}")

    # 缩放
    h, w = image_rgb.shape[:2]
    scale = 1.0
    if max(w, h) > req.max_size:
        scale = req.max_size / max(w, h)
        image_rgb = cv2.resize(image_rgb, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)

    # 解析标签
    labels = [s.strip() for s in req.labels.replace(" . ", ",").replace(".", ",").split(",") if s.strip()]

    # 推理
    import time as _time
    t0 = _time.time()
    results = _DETECTOR(Image.fromarray(image_rgb), candidate_labels=labels, threshold=req.threshold)
    dt = round(_time.time() - t0, 2)

    # 映射回原始坐标
    inv_scale = 1.0 / scale if scale != 1.0 else 1.0
    objects = []
    for r in results:
        objects.append(DetectionResult(
            bbox=[
                round(r["box"]["xmin"] * inv_scale, 1),
                round(r["box"]["ymin"] * inv_scale, 1),
                round(r["box"]["xmax"] * inv_scale, 1),
                round(r["box"]["ymax"] * inv_scale, 1),
            ],
            category=r["label"],
            score=round(r["score"], 2),
        ))

    print(f"[Detect] {len(objects)} objects in {dt}s | labels={labels}")
    return {"objects": [o.model_dump() for o in objects], "time_s": dt}


if __name__ == "__main__":
    import uvicorn
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()
    print(f"Starting GDINO Cloud Server on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
