"""
VLA (Vision-Language-Action) 模型客户端

主模型: Doubao-Seed-2.0-Pro (火山方舟)
通过 OpenAI 兼容接口发送图像+文本, 接收决策+工具调用。
"""
import os
import threading
from langchain_openai import ChatOpenAI

_VL_MODEL = None
_VL_LOCK = threading.Lock()


def get_vl_model() -> ChatOpenAI:
    """获取 VL 多模态模型单例 (线程安全)"""
    global _VL_MODEL, _VL_LOCK
    if _VL_MODEL is not None:
        return _VL_MODEL
    with _VL_LOCK:
        if _VL_MODEL is not None:
            return _VL_MODEL
        ark_key = os.getenv("ARK_API_KEY")
        if not ark_key:
            raise RuntimeError("ARK_API_KEY 环境变量未设置。火山方舟 API Key 必需。")
        _VL_MODEL = ChatOpenAI(
            model="doubao-seed-2-0-pro-260215",
            temperature=0.1,
            max_tokens=4096,
            api_key=ark_key,
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            timeout=60,
        )
        return _VL_MODEL


def build_multimodal_message(user_text: str, frame_base64: str | None = None) -> list:
    """
    构建多模态消息 (文本 + 可选图像)。

    Args:
        user_text: 用户自然语言指令
        frame_base64: 摄像头帧的 base64 JPEG 编码 (含 data:image/jpeg;base64, 前缀)

    Returns:
        HumanMessage content list
    """
    content = [{"type": "text", "text": user_text}]
    if frame_base64:
        content.append({
            "type": "image_url",
            "image_url": {"url": frame_base64}
        })
    return content
