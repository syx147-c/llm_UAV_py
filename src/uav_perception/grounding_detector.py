"""
DINO-X 开放词汇目标检测 — 通过云 API 获得精确 bbox

返回格式: [{"bbox": [x1,y1,x2,y2], "category": str, "score": float}, ...]
"""
import os, cv2, time, threading
from typing import Optional


_CLIENT = None
_API_TOKEN = None
_client_lock = threading.Lock()


def init_detector(api_token: str):
    """初始化 DINO-X 客户端 (线程安全)"""
    global _CLIENT, _API_TOKEN, _client_lock
    os.environ.setdefault("NO_PROXY",
        "ark.cn-beijing.volces.com,dashscope.aliyuncs.com,cloud.deepdataspace.com")
    with _client_lock:
        if _CLIENT is not None:
            return _CLIENT
        _API_TOKEN = api_token
        from dds_cloudapi_sdk import Config, Client
        _CLIENT = Client(Config(api_token))
        print("[DINO-X] Client initialized")
        return _CLIENT


def _get_client():
    global _CLIENT, _API_TOKEN, _client_lock
    with _client_lock:
        if _CLIENT is not None:
            return _CLIENT
    token = _API_TOKEN or os.getenv("DINO_X_API_TOKEN")
    if not token:
        raise RuntimeError("DINO-X token not set. Call init_detector(token) first.")
    return init_detector(token)


def detect_objects(image_bgr, text_prompt: str,
                   bbox_threshold: float = 0.2,
                   iou_threshold: float = 0.5) -> list:
    """
    用 DINO-X 检测画面中的目标物体。

    Args:
        image_bgr: OpenCV BGR 图像 (numpy array)
        text_prompt: 要检测的物体, 用 ". " 分隔, 如 "tree . road . car . fountain"
        bbox_threshold: 最低置信度
        iou_threshold: NMS 重叠阈值

    Returns:
        [{"bbox": [x1,y1,x2,y2], "category": str, "score": float}, ...]
    """
    from dds_cloudapi_sdk.tasks.v2_task import create_task_with_local_image_auto_resize
    import tempfile

    if image_bgr is None:
        return []
    client = _get_client()

    # 写临时文件
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        tmp_path = f.name
    cv2.imwrite(tmp_path, image_bgr)

    try:
        task = create_task_with_local_image_auto_resize(
            api_path="/v2/task/dinox/detection",
            api_body_without_image={
                "model": "DINO-X-1.0",
                "prompt": {"type": "text", "text": text_prompt},
                "targets": ["bbox"],
                "bbox_threshold": bbox_threshold,
                "iou_threshold": iou_threshold,
            },
            image_path=tmp_path,
        )
        client.run_task(task)
        result = task.result
        if result is None or "objects" not in result:
            return []
        return result["objects"]
    except Exception as e:
        print(f"[DINO-X] Detection failed: {e}")
        return []
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


# 中文 → 英文翻译表 (DINO-X 对英文更敏感)
_CN2EN = {
    "喷泉": "fountain . water_fountain",
    "道路": "road . path . trail",
    "树": "tree",
    "树木": "tree",
    "建筑": "building . house",
    "车": "car . vehicle",
    "汽车": "car . vehicle",
    "人": "person . human",
    "水": "water",
    "水域": "water . lake . pond",
    "湖": "lake",
    "草地": "grass . lawn",
    "长椅": "bench . chair",
    "路灯": "lamp . streetlight",
    "桥": "bridge",
    "石头": "rock . stone",
    "空地": "open_ground . clearing",
    "天空": "sky",
}


def _expand_prompt(target_name: str) -> str:
    """
    将目标名称扩展为 DINO-X 友好的英文 prompt。
    简单英文直接使用，中文/复杂描述调用 LLM 翻译。
    """
    # 纯英文简单词 → 直接使用, 不加背景类 (节省DINO-X token)
    if target_name.isascii() and len(target_name.split()) <= 2:
        return target_name.replace(" ", "_")

    # 硬编码词典快速查找
    cn_lower = target_name.lower().strip()
    en_terms = _CN2EN.get(cn_lower, "")
    if not en_terms:
        for cn_key, en_val in _CN2EN.items():
            if cn_key in cn_lower or cn_lower in cn_key:
                en_terms = en_val
                break

    if not en_terms:
        # 调用 Qwen 翻译
        en_terms = _translate_to_dino_prompt(target_name)

    return f"{en_terms}"


def _translate_to_dino_prompt(chinese_target: str) -> str:
    """
    调用 Doubao (火山方舟) 将中文目标翻译为 DINO-X 检测用的英文关键词。
    返回格式: "keyword1 . keyword2 . keyword3"
    """
    import os as _os, re
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage

    api_key = _os.getenv("ARK_API_KEY")
    if not api_key:
        return chinese_target.replace(" ", "_")

    try:
        llm = ChatOpenAI(
            model="doubao-seed-2-0-pro-260215",
            temperature=0.0,
            max_tokens=50,
            api_key=api_key,
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            timeout=8,
        )
        msg = HumanMessage(content=(
            f"Translate this object description into 2-4 English keywords for an object detection model. "
            f"Use periods as separators. Include synonyms and broader/specific terms.\n\n"
            f"Chinese: {chinese_target}\n"
            f"Keywords (ONLY output the keywords, nothing else):"
        ))
        resp = llm.invoke([msg])
        result = str(resp.content).strip().lower()
        cleaned = re.sub(r'[^a-z._ ]', '', result)
        if cleaned and len(cleaned) > 2:
            print(f"[LLM翻译] '{chinese_target}' → '{cleaned}'")
            return cleaned
    except Exception as e:
        print(f"[LLM翻译] 失败: {e}")

    return chinese_target.replace(" ", "_")


def detect_single(image_bgr, target_name: str,
                  bbox_threshold: float = 0.15) -> Optional[dict]:
    """
    检测单个目标, 返回置信度最高的精确匹配 (或 None)。
    自动将中文目标名翻译为 DINO-X 友好 prompt。

    Returns:
        {"bbox": [x1,y1,x2,y2], "category": str, "score": float} or None
    """
    prompt = _expand_prompt(target_name)
    print(f"[DINO-X] prompt: '{prompt}'")

    objects = detect_objects(image_bgr, prompt, bbox_threshold=bbox_threshold)
    if not objects:
        return None

    # 过滤全画面 bbox (>70%)
    h, w = image_bgr.shape[:2]
    frame_area = w * h
    objects = [o for o in objects if (o["bbox"][2] - o["bbox"][0]) * (o["bbox"][3] - o["bbox"][1]) < frame_area * 0.7]

    if not objects:
        return None

    # 匹配: 用词边界匹配, 避免子串误匹配 (car vs race_car, ground vs playground)
    target_lower = target_name.lower().replace(" ", "_")
    en_terms = _CN2EN.get(target_lower, target_lower).replace(" . ", " ").split()
    search_terms = set(en_terms + [target_lower])

    def _word_match(cat: str, term: str) -> bool:
        """词级匹配: 避免 'car' 匹配 'race_car'"""
        cat_parts = cat.replace("_", " ").split()
        term_parts = term.replace("_", " ").split()
        # 所有 term 词都必须在 cat 中出现 (完整词匹配)
        return all(any(t == c for c in cat_parts) for t in term_parts)

    matches = [o for o in objects
               for term in search_terms
               if _word_match(o["category"].lower(), term)]

    if not matches:
        return None

    return max(matches, key=lambda o: o["score"])
