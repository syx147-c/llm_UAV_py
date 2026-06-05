"""测试 VL 模型 — 用和 visual_scan 完全一致的 prompt"""
import sys, os
sys.path.insert(0, 'src')
os.environ["ARK_API_KEY"] = "ark-379433ca-4aa7-42ac-b6c0-c4dd5638dd37-d5b98"

from uav_bridge.camera_capture import get_current_frame_base64
from uav_agent.vla_client import get_vl_model
from langchain_core.messages import HumanMessage

b64 = get_current_frame_base64(quality=60, max_size=640)
print(f"Frame: {len(b64)} chars")

vl = get_vl_model()

# 跟 visual_scan 完全一样的 prompt
prompt = """分析这张无人机FPV画面。描述场景并列出所有可见的特征/物体。

返回JSON: {"scene": "场景简述(15字内)", "objects": [{"name": "名称", "color": "颜色", "grid": "top-left/top-center/.../bottom-right", "size": "small/medium/large"}]}
可以是人造物体(车/建筑/长椅/路灯)或自然特征(树/岩石/水域/道路/空地)。只要画面中真实存在、可以飞过去的东西都列出来。最多8个。如果全是天空或水面没有特征, objects为空数组。
只输出JSON:"""

print(f"Prompt length: {len(prompt)}")
print("---")

resp = vl.invoke([HumanMessage(content=[
    {'type': 'text', 'text': prompt},
    {'type': 'image_url', 'image_url': {'url': b64}},
])])
raw = str(resp.content)
print('=== VL RAW RESPONSE ===')
print(repr(raw))
print()
print('=== Readable ===')
print(raw[:500])

# Test extract_json
from uav_agent.airsim_shared import extract_json
data = extract_json(raw)
print()
print('=== extract_json result ===')
print(data)
