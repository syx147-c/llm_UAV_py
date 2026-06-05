"""
工具函数: JSON 解析、Agent 输出清理
"""
import re
import json


def _extract_json_object(text: str) -> str:
    """用括号计数提取最外层合法 JSON 对象 {...}"""
    try:
        idx = text.index("{")
    except ValueError:
        return ""
    depth = 0
    in_string = False
    escape = False
    for i in range(idx, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if c == '\\' and in_string:
            escape = True
            continue
        if c == '"':
            in_string = not in_string
        elif not in_string:
            if c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    return text[idx:i + 1]
    return ""


def extract_json_block(text: str) -> str:
    """
    从 LLM 输出中提取 JSON，容忍 markdown 代码块包裹。

    优先级:
      1. ```json ... ```
      2. ``` ... ```
      3. 第一个匹配的 JSON 数组或对象
      4. fallback: 返回原始文本
    """
    if not text:
        return "{}"

    # 1. ```json ``` 包裹
    match = re.search(r'```json\s*([\s\S]*?)\s*```', text)
    if match:
        return match.group(1).strip()

    # 2. ``` ``` 包裹
    match = re.search(r'```\s*([\s\S]*?)\s*```', text)
    if match:
        return match.group(1).strip()

    # 3. 匹配 JSON 对象 (优先, 因为 intent 输出是对象格式)
    # 使用非贪婪匹配 + 嵌套括号计数来精确提取
    json_str = _extract_json_object(text.strip())
    if json_str:
        return json_str
    # 备选: 匹配 JSON 数组
    match = re.search(r'\[[\s\S]*\]', text.strip())
    if match:
        return match.group(0)

    return text.strip()


def parse_agent_response(text: str) -> dict:
    """
    解析 Step 4 (指令生成) 的 LLM 输出。

    LLM 输出混合了:
      - JSON 指令序列
      - 用户可见的一行消息

    Returns:
        {"commands": [...], "user_message": "..."}
    """
    json_str = extract_json_block(text)

    try:
        commands = json.loads(json_str)
        if isinstance(commands, dict):
            commands = [commands]
        elif not isinstance(commands, list):
            commands = []
    except json.JSONDecodeError:
        commands = []

    # 非 JSON 部分作为用户消息
    user_message = text
    # 移除 JSON 部分
    if json_str != text.strip():
        user_message = text.replace(json_str, "")
    # 清理 markdown 标记
    for tag in ["```json", "```", "`"]:
        user_message = user_message.replace(tag, "")
    # 清理冗余词
    for filler in ["好的", "收到，", "正在为您执行，", "请注意安全"]:
        user_message = user_message.replace(filler, "")
    user_message = user_message.strip()

    if not user_message and commands:
        cmds = [c.get("cmd", "?") for c in commands[:3]]
        user_message = f"执行: {', '.join(cmds)}"

    return {"commands": commands, "user_message": user_message}


def safe_json_parse(text: str, default: any = None) -> any:
    """安全 JSON 解析, 失败返回 default"""
    json_str = extract_json_block(text)
    try:
        return json.loads(json_str)
    except (json.JSONDecodeError, TypeError):
        return default if default is not None else {}
