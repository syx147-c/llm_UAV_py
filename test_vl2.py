import sys, os, time
sys.path.insert(0, 'src')
os.environ["ARK_API_KEY"] = "ark-379433ca-4aa7-42ac-b6c0-c4dd5638dd37-d5b98"

from uav_bridge.camera_capture import start_airsim_camera_polling, get_current_frame_base64
start_airsim_camera_polling(0.5)
time.sleep(3)

from uav_agent.vla_client import get_vl_model
from langchain_core.messages import HumanMessage
from uav_agent.airsim_shared import extract_json

b64 = get_current_frame_base64(quality=60, max_size=640)
print(f"b64 len: {len(b64) if b64 else 0}")

vl = get_vl_model()

# 跟 panoramic_scan 一样的 prompt
prompt = '无人机朝向北方(0°)。列出画面中可见的物体/特征。返回JSON: {"objects":[{"name":"名称","color":"颜色","count":1}]} 树/道路/建筑/车辆/喷泉/长椅/路灯/水域/草地都可以。只输出JSON:'

resp = vl.invoke([HumanMessage(content=[
    {"type":"text","text":prompt},
    {"type":"image_url","image_url":{"url":b64}},
])])
raw = str(resp.content)
print(f"RAW: {raw[:300]}")

data = extract_json(raw)
print(f"Parsed: {data}")
