"""直接测试 fly_to_object — 打印每一步的 ground_z + 坐标"""
import sys, os, time
sys.path.insert(0, 'src')
os.environ["ARK_API_KEY"] = "ark-379433ca-4aa7-42ac-b6c0-c4dd5638dd37-d5b98"

from uav_agent.airsim_shared import get_client, get_ground_z, bytes_to_str, get_drone_yaw

c = get_client()
ground = get_ground_z(c)
print(f"[INIT] Ground Z = {ground}")

# 看当前状态
raw = c.client.call('getMultirotorState', 'Drone1')
st = bytes_to_str(raw)
p = st['kinematics_estimated']['position']
z = p['z_val']
yaw = get_drone_yaw(c)
landed = st.get('landed_state', 1) == 0
print(f"[INIT] Drone: x={p['x_val']:.1f} y={p['y_val']:.1f} z={z:.1f} alt={ground-z:.1f} yaw={yaw:.0f} landed={landed}")

# 先起飞到20m
if landed:
    print("\n=== 起飞到20m ===")
    c.enableApiControl(True)
    c.armDisarm(True)
    ground = get_ground_z(c)
    target_z = ground - 20
    print(f"ground={ground:.2f}, z_before={z:.2f}, target_z={target_z:.2f}")
    c.moveToZAsync(target_z, 3, 15).join()
    time.sleep(1)
    z_after = c.getMultirotorState().kinematics_estimated.position.z_val
    ground2 = get_ground_z(c)
    print(f"z_after={z_after:.2f}, ground2={ground2}, alt={ground2-z_after:.1f}")

# 测试 look_for
print("\n=== 测试 look_for('道路') ===")
from uav_bridge.camera_capture import get_current_frame_base64
from uav_agent.vla_client import get_vl_model
from uav_agent.airsim_shared import extract_json
from langchain_core.messages import HumanMessage

frame_b64 = get_current_frame_base64(quality=60, max_size=640)
print(f"Frame: {len(frame_b64)} chars")

vl = get_vl_model()

# 用 look_for 完全相同的 prompt
target_name = "道路"
prompt = f"""你是无人机视觉定位系统。在FPV画面中找到目标: "{target_name}"。

目标可以是具体物体、抽象概念或描述性语言。将画面分为3x3九宫格(top/center/bottom × left/center/right)。

返回JSON: {{"found": true或false, "grid": "top-left/.../bottom-right", "size": "small/medium/large", "distance": "near/medium/far", "description": "简述(15字内)"}}
top=远处, bottom=近处, small=<10%, large=>30%, near=可能在上方, far=需前进。有多个时选最近最大的。未找到则found=false。
只输出JSON:"""

resp = vl.invoke([HumanMessage(content=[
    {'type': 'text', 'text': prompt},
    {'type': 'image_url', 'image_url': {'url': frame_b64}},
])])
text = str(resp.content)
print(f"VL RAW: {repr(text)[:300]}")

data = extract_json(text)
print(f"Parsed: {data}")

if data and data.get('found'):
    grid = data.get('grid', '?')
    size = data.get('size', '?')
    dist = data.get('distance', '?')
    print(f"FOUND: grid={grid}, size={size}, distance={dist}")

    # 测试 _is_above_target
    from uav_agent.visual_navigation import _is_above_target
    above = _is_above_target(grid, size, dist)
    print(f"_is_above_target({grid}, {size}, {dist}) = {above}")
else:
    print("NOT FOUND - 应该进入搜索模式")
    if data:
        print(f"desc={data.get('description', '?')}")
