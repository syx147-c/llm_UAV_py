"""
LLM 代码生成 Agent — AirSim 版 v3

架构借鉴:
  - airsim_agent: LLM→Python code→exec() 模式
  - Mellinger & Kumar 2011: 最小 snap 轨迹 (planner.py)
  - Kamel et al. 2017: MPC 重规划 — 每步执行后验证状态
  - Richter et al. 2016: 航点时间优化

核心原则:
  1. 每步执行后获取真实状态 (get_position) 确认结果
  2. 错误时输出具体数值, 供 LLM 下次决策参考
  3. 所有高度均为相对地面, 由 _GROUND_Z 自动校准
"""
import re
import io
import sys
import json
import contextlib
import datetime
import threading
import time as _time
from langchain_core.messages import HumanMessage, SystemMessage

from .prompts.uav_knowledge_base import UAV_KNOWLEDGE_BASE
from .visual_navigation import fly_to_object as _fly_to_object
from .visual_navigation import visual_scan as _visual_scan
from .visual_navigation import panoramic_scan as _panoramic_scan
from .airsim_shared import get_client as _get_client
from .airsim_shared import get_ground_z as _get_ground_z
from .airsim_shared import bytes_to_str as _bytes_to_str_rpc
from .airsim_shared import check_safety as _check_safety
from .airsim_shared import set_home_position as _set_home_position
from .airsim_shared import emergency_stop as _emergency_stop

# ═══════════════════════════════════════════════
# 日志 (code_agent 专用)
# ═══════════════════════════════════════════════
_LOG_FILE = None
_LOG_LOCK = threading.Lock()


def _log(msg: str):
    global _LOG_FILE, _LOG_LOCK
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with _LOG_LOCK:
        if _LOG_FILE:
            try:
                _LOG_FILE.write(line + "\n")
                _LOG_FILE.flush()
            except Exception:
                pass


def _init_log():
    global _LOG_FILE
    import os
    log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
    os.makedirs(log_dir, exist_ok=True)
    with _LOG_LOCK:
        if _LOG_FILE is None:
            _LOG_FILE = open(os.path.join(log_dir, "agent.log"), "a", encoding="utf-8")


# ═══════════════════════════════════════════════
# LLM 可见函数签名
# ═══════════════════════════════════════════════
DRONE_FUNCTIONS = """
# ─── 飞行 Skill API ───
def takeoff(altitude_m):
    \"\"\"飞到绝对离地高度(米)。不是增量。\"\"\"

def land():
    \"\"\"原地降落并等着陆确认。\"\"\"

def move_by(x_m=0, y_m=0, z_m=0, speed_ms=5):
    \"\"\"NED相对移动(米)。x=北, y=东, z=上(正值上升)。
    '向北20米' → move_by(x_m=20)。不是GPS!\"\"\"

def fly_path(waypoints, speed_ms=5):
    \"\"\"飞过多个航点。waypoints = [(x1,y1,z1), (x2,y2,z2), ...]
    每个航点是绝对NED坐标(从get_position获取后计算)。\"\"\"

def hover(duration_s=5):
    \"\"\"原地悬停。\"\"\"

# ─── 视觉导航 API (VL模型开放词汇识别, 不限YOLO类别) ───
def fly_to_object(target_name, search_altitude=20, max_iterations=4):
    \"\"\"DINO-X精确导航(省token: 最多4次调用)。先 panoramic_scan 扫描获取方向, 再定向飞行。
    fly_to_object(\"喷泉\")  fly_to_object(\"东北方向的树\")
    返回 {\"success\": bool, \"message\": str, \"iterations\": int}\"\"\"

def visual_scan():
    \"\"\"扫描当前FPV画面, 列出所有可见物体(VL开放词汇识别)。
    → {\"scene\": str, \"objects\": [{name,color,grid,size}, ...]}\"\"\"

def panoramic_scan(yaw_steps=8):
    \"\"\"360°全景扫描: 每45°停一次(8方向全覆盖无死角), DINO-X检测。
    返回 {"directions": {"北": {objects}, "东北": {...}, ...}, "summary": [{direction, name, count}, ...]}
    每个物体标注所属方向, 如 \"北: 树×3, 道路×1\"。
    后续可用 fly_to_object(\"东北方向的树\") 精确导航。\"\"\"

# ─── 感知 Skill API ───
def get_position():
    \"\"\"→ {\"x\":北米, \"y\":东米, \"alt\":离地高度米}\"\"\"

def get_altitude():
    \"\"\"→ 当前离地高度(米)\"\"\"

def detect_objects(target_class=\"\", target_color=\"\"):
    \"\"\"检测画面物体。YOLO优先→VL回退。
    → [{class,color,confidence,depth_m,bbox,position}, ...]\"\"\"
"""

CODE_AGENT_PROMPT = """你是无人机飞行助手。用户用自然语言跟你对话, 你理解意图后生成 Python 代码操控无人机。

## 你的角色
- 理解用户的中文自然语言, 翻译成无人机操作。
- 用户说"看看周围" → detect_objects() (免费GPU检测, 前视) 或 panoramic_scan() (360度全景)
- 用户说"检测前方有什么" → detect_objects() (优先免费本地模型)
- 用户说"飞到那个喷泉上面" → fly_to_object("喷泉")
- 用户说"往前飞一段" → move_by(x_m=30)
- 不需要用户说精确指令, 你负责理解意图。

## 工具选择策略 (按成本从低到高)
1. detect_objects() — 免费GPU检测(YOLO→GDINO→VL), 只检测正前方
2. fly_to_object("名称") — 免费GDINO精确导航到物体上方, 支持"东北方向的树"
3. visual_scan() — VL付费API场景描述, 物体明细比detect_objects更丰富
4. panoramic_scan() — 360°全景(VL付费API), 仅需要全局感知时使用
**原则: 能 detect_objects 解决的不调 visual_scan; 能 forward-only 不调 panoramic**

## 大脑-小脑双层架构
你是"大脑"(LLM决策), 无人机飞控是"小脑"(执行层)。你的职责:
1. 理解用户自然语言意图, 生成高层决策
2. 调用感知工具(detect_objects/visual_scan/panoramic_scan)获取环境信息
3. 调用飞控工具(takeoff/move_by/fly_to_object/land)执行决策
4. 每步执行后验证结果, 偏差>1m时修正
"小脑"(飞控+安全层)会自动处理底层稳定、硬安全拦截(高度/距离限制), 你无需担心。

## 思维链推理 (Chain-of-Thought)
生成代码前, 先用 ```# [推理]``` 注释简述你的决策思路:
- 当前高度和目标差异多大？需要起飞/下降还是直接移动？
- 用户想看周围还是看前方？选全景扫描还是 detect_objects？
- 物体在哪个方向？用 fly_to_object 还是 move_by？
- 如果上一步失败了, 回退策略是什么？

## 输出格式
用 # [推理] 注释写思考, # [行动] 写回复。然后输出```python代码块:

# [推理] (1-2行决策思路)
# [行动] 简短中文回复
```python
(函数调用代码)
```

例如 "飞到8米高":
# [推理] 当前地面高度0m, 直接起飞到8m。
# [行动] 好的,起飞到8米
```python
takeoff(8)
```

例如 "检测正前方有什么":
# [推理] 当前已起飞, 直接调用 detect_objects 检测。
# [行动] 好的,检测一下正前方
```python
objs = detect_objects()
if objs:
    print(f"前方发现{len(objs)}个物体:")
    for obj in objs[:5]:
        print(f"  {obj.get('class', '?')}")
else:
    print("前方未检测到明显物体")
```

例如 "看看周围有什么":
# [推理] 需要360度全景感知,调用panoramic_scan。
# [行动] 好的,我转一圈看看周围
```python
scan = panoramic_scan()
print(scan.get("summary", "扫描完成"))
```

**注意: ```python 代码块内必须包含实际的函数调用, 不能只有注释!**

## 飞行规则
- takeoff(altitude_m) = 飞到离地多少米(绝对值, 非增量)。当前高度够高时不要重复起飞
- move_by(x_m=前, y_m=右, z_m=上) = 相对移动(米), 不是GPS
- "上升5米" → move_by(z_m=5); "下降3米" → move_by(z_m=-3)
- 飞行后用 get_position() 或 get_altitude() 验证
- 全景扫描: panoramic_scan() 获取 360° 物体分布

## Skill APIs
{functions}

## Constraints (硬限制, 无法绕过)
- **最大高度 120m**, 超限会自动拦截并打印 "SAFETY_BLOCK"。
- **最远距离起飞点 300m**, 超限自动拦截。
- **单步最大移动 50m**, 超长飞行会被拦截, 请分段 (如 3次 move_by(x_m=40) 完成120m)。
- 首次起飞自动记录 home 点, 后续所有移动受距离限制约束。
- **紧急停止**: 说 "emergency_stop" 或 "紧急停止" 会立即迫降。
- 水平移动后必须 hover(2) 等稳定再测位置。
- 高度变化 >5m: hover(3); <5m: hover(1)。
- 如发现实际位置与命令不符, 输出实际值并继续。

## Current State (当前状态)
{drone_state}

## Examples (示例)

Q: "飞到25米, 北移20米, 降到15米, 降落"
```
# [推理] 地面起飞→25m→北移20m→降到15m→降落。当前地面,先起飞。
# [行动] 好的,执行多段飞行任务
```python
takeoff(25)
hover(3)
print(f"高度: {get_altitude():.1f}m")

move_by(x_m=20, y_m=0)
hover(2)
p = get_position()
print(f"位置: x={p['x']:.1f} y={p['y']:.1f}")

takeoff(15)  # 降到15m (绝对值)
hover(2)
print(f"高度: {get_altitude():.1f}m")

land()
print("完成")
```

Q: "检测前方能飞到什么物体"
```
# [推理] 用户要看前方, 用 detect_objects (免费GPU)。当前已起飞, 直接检测。
# [行动] 好的,检测正前方物体
```python
objs = detect_objects()
if objs:
    print(f"前方发现{len(objs)}个物体:")
    for obj in objs:
        print(f"  {obj.get('class', '?')}")
else:
    print("前方无明显物体,可以试试panoramic_scan看周围")
```

Q: "搜索红色物体并飞到上方"
```
# [推理] 需搜索特定物体, fly_to_object会自动探测+导航。先确保高度≥15m再搜索。
# [行动] 起飞到15米搜索红色物体
```python
takeoff(15)
hover(2)
result = fly_to_object("红色物体", search_altitude=15)
if result["success"]:
    print(f"已到达上方, 用了{result['iterations']}步")
else:
    print(f"未找到: {result['message']}")
land()
```

Q: "扫描周围环境有什么"
```python
takeoff(15)
hover(2)
scan = panoramic_scan()
print(f"=== 全景扫描 ({len(scan['summary'])}种物体) ===")
for s in scan["summary"]:
    print(f"  {s['direction']}方向: {s['name']}×{s['count']}")
# scan['directions'] 里每个方向还有详细bbox
```

Q: "飞到喷泉正上方"
```python
takeoff(20)
hover(2)
# 先扫描确定方向
scan = panoramic_scan()
for s in scan["summary"]:
    if "喷泉" in s["name"]:
        print(f"喷泉在{s['direction']}方向")

result = fly_to_object("喷泉", search_altitude=20)
if result["success"]:
    pos = get_position()
    print(f"已在喷泉上方: alt={pos['alt']:.1f}m, 用了{result['iterations']}步")
```

Q: "飞一个正方形"
```python
takeoff(10)
hover(2)
for _ in range(4):
    move_by(x_m=10, y_m=0)
    hover(1)
    move_by(x_m=0, y_m=10)
    hover(1)
land()
```
"""


# ═══════════════════════════════════════════════
# 遥测 + 视觉 (状态注入 LLM context)
# ═══════════════════════════════════════════════
def _get_drone_state_text() -> str:
    try:
        c = _get_client()
        raw = c.client.call('getMultirotorState', 'Drone1')
        state = _bytes_to_str_rpc(raw)
        pos = state.get('kinematics_estimated', {}).get('position', {})
        landed = state.get('landed_state', 0)

        ground_z = _get_ground_z(c) or pos.get('z_val', 0)

        alt = ground_z - pos.get('z_val', 0)
        s = "停在地面" if landed == 0 else "已起飞"
        return f"高度={alt:.1f}m(离地) x={pos.get('x_val',0):.1f} y={pos.get('y_val',0):.1f} {s}"
    except Exception as e:
        return f"遥测失败:{e}"


def _get_camera_description_text() -> str:
    """视觉 + 物体位置映射 (借鉴论文 Object Dictionary 模式)"""
    try:
        from uav_bridge.ros2_subscriber import get_latest_detections
        dets = get_latest_detections()
        if dets:
            obj_map = []
            for d in dets[:10]:
                obj_map.append({"name": d.get("class", "?"), "color": d.get("color", "?"),
                    "conf": round(d.get("confidence", 0), 2), "depth": d.get("depth_m"),
                    "offset": d.get("offset_px"), "gps": d.get("gps")})
            return json.dumps(obj_map, ensure_ascii=False)
        from uav_bridge.camera_capture import get_frame_age_s
        return f"# 画面{get_frame_age_s():.1f}s, YOLO空"
    except Exception as e:
        return f"# 视觉:{e}"


# ═══════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════
async def run_code_agent(user_message: str, session_id: str = "code_default"):
    model = _get_code_llm()
    drone_state = _get_drone_state_text()
    prompt = CODE_AGENT_PROMPT.replace("{functions}", DRONE_FUNCTIONS).replace("{drone_state}", drone_state)
    response = await model.ainvoke([
        SystemMessage(content=UAV_KNOWLEDGE_BASE),
        HumanMessage(content=f"{prompt}\n\n用户指令: {user_message}\n请生成代码:")
    ])
    return _process_code_response(response, user_msg=user_message)


_CODE_LLM = None

def _get_code_llm():
    """LLM 单例, 避免每次请求创建新客户端"""
    global _CODE_LLM
    if _CODE_LLM is None:
        from langchain_openai import ChatOpenAI
        import os as _os
        ark_key = _os.getenv("ARK_API_KEY")
        if not ark_key:
            raise RuntimeError("ARK_API_KEY 环境变量未设置, 请在环境变量中配置火山方舟 API Key")
        _CODE_LLM = ChatOpenAI(
            model="deepseek-v4-pro-260425",
            temperature=0.1,
            max_tokens=2048,
            api_key=ark_key,
            base_url="https://ark.cn-beijing.volces.com/api/v3",
            timeout=60,
        )
    return _CODE_LLM


def run_code_agent_sync(user_message: str, session_id: str = "code_default"):
    _log(f"REQ: {user_message[:80]}")

    # simPause: 冻结仿真获取同步快照, 然后立即恢复
    try:
        from .airsim_shared import get_client
        c_pause = get_client()
        if c_pause is not None:
            c_pause.simPause(True)
    except Exception:
        c_pause = None

    drone_state = _get_drone_state_text()
    camera_desc = _get_camera_description_text()
    _log(f"状态: {drone_state} | 视觉: {camera_desc[:100]}")

    try:
        if c_pause is not None:
            c_pause.simPause(False)
    except Exception:
        pass

    try:
        model = _get_code_llm()
        prompt = CODE_AGENT_PROMPT.replace("{functions}", DRONE_FUNCTIONS).replace("{drone_state}", drone_state)
        _log("LLM...")
        obj_context = f"# 检测到的物体 (可直接用下标引用, 如 objs[0]['offset_px'])\nobjects = {camera_desc}" if camera_desc.startswith('[') else f"# {camera_desc}"
        try:
            from .environment_memory import get_memory_summary
            env_memory = get_memory_summary()
        except Exception:
            env_memory = ""
        response = model.invoke([
            SystemMessage(content=UAV_KNOWLEDGE_BASE),
            HumanMessage(content=f"{prompt}\n\n## 视觉感知\n{obj_context}\n\n{env_memory}\n\n## 用户说\n{user_message}")
        ])
        _log("LLM ok")
        result = _process_code_response(response, user_msg=user_message)
        result["vision"] = camera_desc
        return result
    except Exception as e:
        import traceback
        _log(f"LLM FAIL: {traceback.format_exc()}")
        return {"reply": f"LLM调用失败: {str(e)[:200]}", "code": None, "output": ""}


# ═══════════════════════════════════════════════
# 预执行安全校验器 (DroneFlow Safety Gate 模式)
# ═══════════════════════════════════════════════
_BLOCKED_PATTERNS = [
    # 禁止绕过 AirSim 客户端
    r'\bMultirotorClient\b', r'\bget_client\b', r'\b_call\b',
    # 禁止文件系统破坏
    r'\bos\.remove\b', r'\bos\.unlink\b', r'\bshutil\.rmtree\b', r'\bos\.rmdir\b',
    # 禁止系统命令
    r'\bos\.system\b', r'\bsubprocess\b', r'\bpopen\b', r'\beval\b', r'\bexec\b(?!\s*\(\))',
    # 禁止动态导入
    r'\b__import__\b', r'\bimportlib\b',
    # 禁止网络绕过
    r'\bsocket\.', r'\brequests\.(?:get|post|put|delete)\b',
]
_ALLOWED_NAMES = frozenset({
    'takeoff', 'land', 'move_by', 'fly_path', 'hover', 'goto',
    'get_position', 'get_altitude', 'get_state',
    'detect_objects', 'fly_to_object', 'visual_scan', 'panoramic_scan',
    'emergency_stop', 'print', 'len', 'range', 'int', 'float', 'str', 'bool',
    'list', 'dict', 'tuple', 'set', 'max', 'min', 'sum', 'abs', 'round',
    'enumerate', 'zip', 'sorted', 'reversed', 'isinstance', 'type',
    'time', 'json', 'math',
})


def _validate_code(code: str) -> str | None:
    """扫描代码中的危险模式, 返回拦截原因 (None=安全)"""
    import re
    for pat in _BLOCKED_PATTERNS:
        m = re.search(pat, code)
        if m:
            return f"SAFETY_GATE: 禁止操作 '{m.group()}' (匹配: {pat})"
    return None


def _process_code_response(response, user_msg=""):
    _init_log()
    raw = str(response.content) if hasattr(response, "content") else str(response)
    code = _extract_code(raw)

    # 提取 CoT 推理和自然语言回复
    reply_text = ""
    cot_reasoning = ""
    if "```" in raw:
        pre_block = raw.split("```")[0].strip()
        for line in pre_block.split("\n"):
            line_s = line.strip()
            if line_s.startswith("# [推理]") or line_s.startswith("# [行动]"):
                cot_reasoning += line_s + "\n"
            else:
                reply_text += line + "\n"
        reply_text = reply_text.strip()
    # 从代码中也提取推理注释
    for line in code.split("\n") if code else []:
        line_s = line.strip()
        if line_s.startswith("# [推理]") or line_s.startswith("# [行动]"):
            cot_reasoning += line_s + "\n"
    if cot_reasoning:
        _log(f"COT:\n{cot_reasoning.strip()}")

    if not code:
        return {"reply": reply_text or raw[:300], "code": None, "output": ""}
    _log(f"CODE:\n{code}")

    # 空代码检测: LLM 有时只生成注释忘了写实际调用
    non_comment_lines = [l for l in code.split("\n") if l.strip() and not l.strip().startswith("#")]
    if not non_comment_lines:
        _log("EMPTY_CODE: 代码块只有注释无实际调用, 触发修正")
        try:
            fix_model = _get_code_llm()
            from langchain_core.messages import HumanMessage
            fix_prompt = f"""你上次输出只有注释没写实际代码。请根据用户指令生成可执行的Python代码。

可用函数:
{DRONE_FUNCTIONS}

用户指令: {user_msg}

请只在```python块中写出实际函数调用。"""
            fix_resp = fix_model.invoke([HumanMessage(content=fix_prompt)])
            fix_code_str = _extract_code(str(fix_resp.content))
            if fix_code_str and [l for l in fix_code_str.split("\n") if l.strip() and not l.strip().startswith("#")]:
                code = fix_code_str
                _log(f"RETRY CODE:\n{code}")
                # 从修正代码提取自然语言回复
                pre_block = str(fix_resp.content).split("```")[0].strip()
                for line in pre_block.split("\n"):
                    line_s = line.strip()
                    if not line_s.startswith("#"):
                        reply_text += line + "\n"
                reply_text = reply_text.strip()
            else:
                return {"reply": "指令已理解但未能生成有效代码, 请换个说法重试", "code": None, "output": ""}
        except Exception as e:
            _log(f"EMPTY_CODE retry failed: {e}")
            return {"reply": f"代码生成失败: {e}", "code": None, "output": ""}

    # Safety Gate: 预执行扫描 (DroneFlow模式)
    safety_violation = _validate_code(code)
    if safety_violation:
        _log(f"SAFETY_GATE: {safety_violation}")
        return {"reply": f"[安全拦截] {safety_violation}", "code": code[:300], "output": safety_violation}

    output = io.StringIO()
    try:
        with contextlib.redirect_stdout(output):
            exec(code, _build_exec_namespace(), {})
        exec_out = output.getvalue().strip() or "完成"
        _log(f"OK: {exec_out[:200]}")
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        exec_out = f"执行错误: {e}"
        _log(f"FAIL: {e}\n{tb[-300:]}")

        # Reflexion 自我修正: 让 LLM 基于错误修正代码
        try:
            fix_model = _get_code_llm()
            from langchain_core.messages import HumanMessage
            fix_prompt = f"""代码执行时报错:
```python
{code}
```
错误: {e}
用户请求: {user_msg}

可用函数:
{DRONE_FUNCTIONS}

修正代码, 重新输出```python块。只调用以上可用函数, 不要导入外部库。"""
            fix_resp = fix_model.invoke([HumanMessage(content=fix_prompt)])
            fix_code_str = _extract_code(str(fix_resp.content))
            if fix_code_str:
                _log(f"RETRY CODE:\n{fix_code_str[:200]}")
                output2 = io.StringIO()
                try:
                    with contextlib.redirect_stdout(output2):
                        exec(fix_code_str, _build_exec_namespace(), {})
                    exec_out = output2.getvalue().strip() or "完成(修正)"
                    _log(f"RETRY OK: {exec_out[:200]}")
                except Exception as e2:
                    exec_out += f"\n[修正后仍失败: {e2}]"
        except Exception:
            pass

    full_reply = reply_text + "\n\n" + exec_out if reply_text else exec_out
    return {"reply": full_reply[:3000], "code": code, "output": exec_out[:500]}


def _build_exec_namespace():
    return {
        "takeoff": _make_takeoff(),
        "land": _make_land(),
        "move_by": _make_move_by(),
        "fly_path": _make_fly_path(),
        "hover": _make_hover(),
        "goto": _make_goto(),
        "get_position": _make_get_position(),
        "get_altitude": _make_get_altitude(),
        "get_state": _make_get_state(),
        "detect_objects": _make_detect_objects(),
        "fly_to_object": _fly_to_object,
        "visual_scan": _visual_scan,
        "panoramic_scan": _panoramic_scan,
        "emergency_stop": _emergency_stop,
    }


# ═══════════════════════════════════════════════
# 飞控函数工厂 — 每步含前置状态确认 (MPC 重规划)
# ═══════════════════════════════════════════════

def _smooth_move_to_z(c, target_z_ned, max_speed=2.5, tol=0.3, timeout=30):
    """平滑升降: 比例速度环替代 .join() 解决卡顿"""
    t0 = _time.time()
    last_z, stall_count = None, 0
    while _time.time() - t0 < timeout:
        cur = c.getMultirotorState().kinematics_estimated.position
        err = target_z_ned - cur.z_val
        if abs(err) < tol:
            break
        speed = max(0.5, min(max_speed, abs(err) * 1.2))
        vz = speed if err > 0 else -speed
        c.moveByVelocityAsync(0, 0, vz, 0.3)
        _time.sleep(0.15)
        if last_z is not None and abs(cur.z_val - last_z) < 0.02:
            stall_count += 1
            if stall_count > 10:
                print("[smooth] stall detected, breaking")
                break
        else:
            stall_count = 0
        last_z = cur.z_val
    c.hoverAsync().join()


def _make_takeoff():
    def takeoff(altitude_m=10):
        c = _get_client()
        c.enableApiControl(True)
        c.armDisarm(True)

        # 读取当前状态
        raw = c.client.call('getMultirotorState', 'Drone1')
        state = _bytes_to_str_rpc(raw)
        pos = state.get('kinematics_estimated', {}).get('position', {})
        z_before = pos.get('z_val', 0)

        # 地面校准 (airsim_shared 自动检测着陆状态)
        ground = _get_ground_z(c) or z_before
        alt_before = ground - z_before

        # 记录起飞点 (首次起飞)
        _set_home_position(pos.get('x_val', 0), pos.get('y_val', 0), z_before)

        # 硬安全拦截
        target_z_ned = ground - altitude_m
        violation = _check_safety(pos.get('x_val', 0), pos.get('y_val', 0), target_z_ned, c)
        if violation:
            print(f"!!! {violation} !!!")
            return

        # 计算运动参数
        delta = altitude_m - alt_before
        if abs(delta) < 0.3:
            print(f"已在 {alt_before:.1f}m, 无需调整")
            return

        timeout = max(int(abs(delta) / 2.5) + 10, 15)
        _log(f"[起飞] {alt_before:.1f}m→{altitude_m}m Δ={delta:+.1f}m t/o={timeout}s")

        if alt_before < 0.5:
            _smooth_move_to_z(c, z_before - 5, max_speed=2.0)
            _time.sleep(0.5)

        z_target = ground - altitude_m
        _smooth_move_to_z(c, z_target, max_speed=2.5)

        # 验证结果
        z_after = c.getMultirotorState().kinematics_estimated.position.z_val
        alt_after = ground - z_after
        err = alt_after - altitude_m
        print(f"已到达 {alt_after:.1f}m (目标{altitude_m}m, 误差{err:+.1f}m)")
        if abs(err) > 1.0:
            _log(f"[起飞] 精度不足, 修正: {err:+.1f}m")
            _smooth_move_to_z(c, z_target, max_speed=2.0)
            z_after = c.getMultirotorState().kinematics_estimated.position.z_val
            alt_after = ground - z_after
            print(f"修正后: {alt_after:.1f}m")
    return takeoff


def _make_land():
    def land():
        c = _get_client()
        _log("[降落] 开始降落...")
        # 先尝试 landAsync
        c.landAsync(10).join()
        _time.sleep(2)
        # 检查是否真的在下降
        z_before = c.getMultirotorState().kinematics_estimated.position.z_val
        _time.sleep(2)
        z_after = c.getMultirotorState().kinematics_estimated.position.z_val
        # 如果没下降, 用 moveToZAsync 强制降到地面
        if abs(z_after - z_before) < 0.2:
            ground = _get_ground_z(c) or z_before
            _log(f"[降落] landAsync 无效, 强制 moveToZ 到地面 z={ground:.1f}")
            c.moveToZAsync(ground, 2, 15).join()
        # 确认着陆后才 disarm
        landed_confirmed = False
        for i in range(15):
            _time.sleep(1)
            raw = c.client.call('getMultirotorState', 'Drone1')
            st = _bytes_to_str_rpc(raw)
            if st.get('landed_state', 1) == 0:
                z = st.get('kinematics_estimated', {}).get('position', {}).get('z_val', 0)
                _log(f"[降落] 确认着陆 z={z:.1f}")
                landed_confirmed = True
                break
        if landed_confirmed:
            c.armDisarm(False)
            print("已降落并上锁")
        else:
            print("警告: 15秒内未确认着陆, 请手动检查")
    return land


def _make_move_by():
    def move_by(x_m=0, y_m=0, z_m=0, speed_ms=5):
        c = _get_client()
        p0 = c.getMultirotorState().kinematics_estimated.position
        tx, ty = p0.x_val + x_m, p0.y_val + y_m
        tz = p0.z_val - z_m  # NED up = -z
        # 硬安全拦截
        violation = _check_safety(tx, ty, tz, c)
        if violation:
            print(f"!!! {violation} !!!")
            return
        dist = (x_m**2 + y_m**2 + z_m**2)**0.5
        timeout = max(int(dist / speed_ms) + 8, 10)
        _log(f"[move] Δ=({x_m:.1f},{y_m:.1f},{z_m:.1f}) dist={dist:.1f}m timeout={timeout}s")
        if abs(z_m) > 0.5 and abs(x_m) < 0.3 and abs(y_m) < 0.3:
            _smooth_move_to_z(c, tz, max_speed=min(speed_ms, 3.0))
        else:
            c.moveToPositionAsync(tx, ty, tz, speed_ms, timeout).join()
        p1 = c.getMultirotorState().kinematics_estimated.position
        dx, dy = p1.x_val - p0.x_val, p1.y_val - p0.y_val
        print(f"移动: dx={dx:.1f}m dy={dy:.1f}m (请求{x_m:.1f},{y_m:.1f})")
    return move_by


def _make_fly_path():
    def fly_path(waypoints, speed_ms=5):
        """飞过多个航点。借鉴 Prompting-LLMs-for-Aerial-Navigation 的 fly_path 模式"""
        c = _get_client()
        for i, wp in enumerate(waypoints):
            x, y, z = wp[0], wp[1], wp[2] if len(wp) > 2 else (_get_ground_z(c) or 0) - 15
            _log(f"[path] wp{i}: ({x:.1f},{y:.1f},{z:.1f})")
            c.moveToPositionAsync(x, y, z, speed_ms, 20).join()
            _time.sleep(0.5)
        print(f"航点序列完成: {len(waypoints)}个航点")
    return fly_path

def _make_hover():
    def hover(duration_s=5):
        c = _get_client()
        c.hoverAsync().join()
        _time.sleep(min(duration_s, 60))
        print(f"悬停 {min(duration_s, 60)}s")
    return hover


def _make_goto():
    def goto(lat, lon, altitude_m=20, speed_ms=8):
        c = _get_client()
        _log(f"[goto] GPS({lat:.5f},{lon:.5f}) @{altitude_m}m")
        c.moveToGPSAsync(lat, lon, altitude_m, speed_ms, 30).join()
        print(f"到达 GPS({lat:.5f},{lon:.5f}) @{altitude_m}m")
    return goto


def _make_get_position():
    def get_position():
        c = _get_client()
        raw = c.client.call('getMultirotorState', 'Drone1')
        pos = _bytes_to_str_rpc(raw).get('kinematics_estimated', {}).get('position', {})
        ground = _get_ground_z(c) or pos.get('z_val', 0)
        alt = ground - pos.get('z_val', 0)
        result = {"x": round(pos.get('x_val', 0), 1),
                  "y": round(pos.get('y_val', 0), 1),
                  "alt": round(alt, 1)}
        print(f"位置: x={result['x']:.1f} y={result['y']:.1f} alt={result['alt']:.1f}m")
        return result
    return get_position


def _make_get_altitude():
    def get_altitude():
        c = _get_client()
        raw = c.client.call('getMultirotorState', 'Drone1')
        pos = _bytes_to_str_rpc(raw).get('kinematics_estimated', {}).get('position', {})
        ground = _get_ground_z(c) or pos.get('z_val', 0)
        alt = round(ground - pos.get('z_val', 0), 1)
        print(f"高度: {alt:.1f}m")
        return alt
    return get_altitude


def _make_get_state():
    def get_state():
        c = _get_client()
        raw = c.client.call('getMultirotorState', 'Drone1')
        st = _bytes_to_str_rpc(raw)
        pos = st.get('kinematics_estimated', {}).get('position', {})
        ground = _get_ground_z(c) or pos.get('z_val', 0)
        info = {"alt": round(ground - pos.get('z_val', 0), 1),
                "x": round(pos.get('x_val', 0), 1),
                "y": round(pos.get('y_val', 0), 1),
                "landed": st.get('landed_state', 0) == 0}
        print(json.dumps(info, ensure_ascii=False))
        return info
    return get_state


def _make_detect_objects():
    def detect_objects(target_class="", target_color=""):
        from uav_bridge.ros2_subscriber import get_latest_detections
        dets = get_latest_detections()
        if target_class:
            dets = [d for d in dets if d.get("class") == target_class]
        if target_color:
            dets = [d for d in dets if d.get("color") == target_color]
        if dets:
            print(f"YOLO {len(dets)}个:")
            for d in dets[:5]:
                print(f"  {d.get('color','')} {d.get('class','')} c={d.get('confidence',0):.0%} d={d.get('depth_m','?')}m")
            return dets

        # Grounding DINO (免费本地GPU, 开放词汇, 主力检测器)
        try:
            from uav_perception.local_detector import detect_objects as gdino_detect
            from uav_bridge.camera_capture import get_latest_frame
            frame = get_latest_frame()
            if frame is not None:
                labels = "tree . grass . building . road . vehicle . person . rock . water"
                objs = gdino_detect(frame, labels, 0.20)
                if objs:
                    dets = [{"class": o["category"], "color": "", "confidence": o["score"],
                             "bbox": o["bbox"]} for o in objs]
                    print(f"GDINO {len(dets)}个:")
                    for d in dets[:5]:
                        b = d["bbox"]
                        print(f"  {d['class']} c={d['confidence']:.0%} bbox=[{b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f}]")
                else:
                    print("GDINO: 未检出物体")
                return dets  # GDINO 是最终答案, 不再回退VL
        except Exception as e:
            print(f"GDINO失败: {e}, 回退VL...")

        print(f"共{len(dets)}个" if dets else "未检出物体")
        return dets
    return detect_objects


def _extract_code(text: str) -> str | None:
    m = re.search(r'```(?:python)?\s*([\s\S]*?)```', text)
    return m.group(1).strip() if m else None
