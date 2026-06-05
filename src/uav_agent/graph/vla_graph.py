"""
VLA Vision Pipeline — 借鉴 Prompting-LLMs-for-Aerial-Navigation + airsim_agent

模式: VL模型看画面 → 生成分析(含检测/定位结果) → 文本Agent用结果飞控
避免 async 死锁: 视觉不做飞行, 飞行不调视觉
"""
import json
import re
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from ..vla_client import get_vl_model
from ..prompts.uav_knowledge_base import UAV_KNOWLEDGE_BASE

# 全局单例
_VLA_MODEL = None
_MEMORY = MemorySaver()


def _get_vla():
    global _VLA_MODEL
    if _VLA_MODEL is None:
        _VLA_MODEL = get_vl_model()
    return _VLA_MODEL


async def run_vla_vision(user_message: str, session_id: str = "vla_default"):
    """
    VLA 纯视觉分析 — 不控制飞行, 只看画面 + 返回结构化的检测结果。

    借鉴 airsim_agent: LLM 分析画面并输出结构化的 Python 字典格式,
    由调用方决定如何使用结果。
    """
    from uav_bridge.camera_capture import get_current_frame_base64, get_frame_age_s

    model = _get_vla()
    frame_b64 = get_current_frame_base64(quality=75, max_size=640)
    frame_age = get_frame_age_s()
    config = {"configurable": {"thread_id": session_id}}

    # 构建系统提示 (借鉴 Question-Reason-Code 范式)
    sys_msg = """你是一个无人机视觉分析AI。你可以看到FPV摄像头画面。

请分析画面并以严格的JSON格式返回。不要编造, 只说画面里真实存在的:

```json
{
  "observation": "对画面的简短中文描述(30字内)",
  "detections": [
    {"class": "物体类别", "color": "颜色", "confidence": 0.0, "position_in_frame": "left/center/right/top/bottom", "estimated_size": "small/medium/large"}
  ],
  "spatial_analysis": "空间关系描述(如果有多个物体, 描述它们的相对位置)",
  "next_action_suggestion": "基于当前画面, 建议的下一步动作(中文, 20字内)"
}
```
如果画面中没有任何物体, detection 为空列表, observation 如实描述(如"画面为空旷天空")。
"""

    # 构建多模态消息
    if frame_b64 and frame_age < 10.0:
        content = [
            {"type": "text", "text": f"{UAV_KNOWLEDGE_BASE}\n\n{sys_msg}\n\n[用户指令] {user_message}\n[帧年龄: {frame_age:.1f}s]\n请以JSON格式返回分析结果:"},
            {"type": "image_url", "image_url": {"url": frame_b64}},
        ]
    else:
        content = f"{sys_msg}\n\n[用户指令] {user_message}\n[注意: 无有效摄像头帧(年龄{frame_age:.0f}s)]\n请返回: {{\"observation\": \"无画面\", \"detections\": [], \"spatial_analysis\": \"\", \"next_action_suggestion\": \"检查摄像头连接\"}}"

    result = await model.ainvoke(
        [HumanMessage(content=content)],
        config=config,
    )
    reply_text = str(result.content) if hasattr(result, "content") else str(result)

    # 解析 JSON 并转为友好文本 + 飞控提示
    return _parse_vision_result(reply_text, session_id)


def _parse_vision_result(llm_response: str, session_id: str) -> dict:
    """解析 VL 模型返回的 JSON, 同时生成飞控友好的结构化数据"""
    result = {
        "reply": llm_response[:200],
        "session_id": session_id,
        "vision_data": {},
    }

    # 提取 JSON
    json_match = re.search(r'\{[\s\S]*"observation"[\s\S]*\}', llm_response)
    if json_match:
        try:
            data = json.loads(json_match.group())
            result["vision_data"] = data

            # 生成自然语言回复
            obs = data.get("observation", "")
            dets = data.get("detections", [])
            suggestion = data.get("next_action_suggestion", "")
            spatial = data.get("spatial_analysis", "")

            parts = [f"画面: {obs}"]
            if dets:
                descs = []
                for d in dets[:5]:
                    parts_list = []
                    if d.get("color"): parts_list.append(d["color"])
                    parts_list.append(d.get("class", "物体"))
                    if d.get("confidence"): parts_list.append(f"{d['confidence']:.0%}")
                    if d.get("position_in_frame"): parts_list.append(f"在{d['position_in_frame']}")
                    descs.append("".join(parts_list))
                parts.append("检测到: " + ", ".join(descs))
            if spatial:
                parts.append(f"空间: {spatial}")
            if suggestion:
                parts.append(f"建议: {suggestion}")

            result["reply"] = " | ".join(parts)
        except json.JSONDecodeError:
            pass

    # 如果 VL 模型返回的不是 JSON，直接用作回复
    if not result["vision_data"]:
        result["reply"] = llm_response[:300]

    return result
