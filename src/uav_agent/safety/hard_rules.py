"""
安全规则引擎 — Layer 2 防护

优先从 config/agent_config.yaml 加载参数, 硬编码值作为 fallback。
规则检查不依赖 LLM, 零延迟。
"""
import os
import yaml
from pathlib import Path
from typing import List, Dict, Any, Tuple


def _load_yaml_safety_config() -> Dict[str, Any]:
    """从 agent_config.yaml 加载安全参数, 失败时返回空 dict"""
    config_path = Path(__file__).resolve().parents[3] / "config" / "agent_config.yaml"
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("safety", {})
    except Exception:
        return {}


_yaml_safety = _load_yaml_safety_config()


def _get(key: str, default: Any) -> Any:
    """优先 YAML 配置, fallback 到硬编码默认值"""
    # 将下划线 key 映射到嵌套 YAML 路径
    key_map = {
        "altitude_min_m": ["altitude", "min_m"],
        "altitude_max_m": ["altitude", "max_m"],
        "speed_max_ms": ["speed", "max_ms"],
        "speed_cruise_ms": ["speed", "cruise_ms"],
        "battery_rtl_threshold": ["battery", "rtl_threshold"],
        "battery_land_threshold": ["battery", "land_threshold"],
    }
    path = key_map.get(key)
    if path:
        val = _yaml_safety
        for p in path:
            val = val.get(p, {}) if isinstance(val, dict) else {}
        if val is not None and not isinstance(val, dict):
            return val
    return default


# ═══════════════════════════════════════════════
# 安全参数 (YAML 优先, 硬编码 fallback)
# ═══════════════════════════════════════════════
HARD_SAFETY_RULES: Dict[str, Any] = {
    "altitude_min_m": _get("altitude_min_m", 2.0),
    "altitude_max_m": _get("altitude_max_m", 120.0),
    "speed_max_ms": _get("speed_max_ms", 15.0),
    "speed_cruise_ms": _get("speed_cruise_ms", 8.0),
    "battery_rtl_threshold": _get("battery_rtl_threshold", 0.20),
    "battery_land_threshold": _get("battery_land_threshold", 0.10),
    "min_track_distance_m": 5.0,
    "max_wind_speed_ms": 12.0,
    "no_fly_altitude_low_m": 5.0,
    "no_fly_speed_high_ms": 10.0,
}

# ═══════════════════════════════════════════════
# 危险指令关键词 (YAML blocked_keywords + 硬编码)
# ═══════════════════════════════════════════════
_yaml_keywords = _yaml_safety.get("blocked_keywords", [])
_hardcoded_keywords = [
    "hit", "crash", "dive", "suicide", "attack",
    "destroy", "weapon", "c2", "explosive", "kamikaze",
    "撞击", "俯冲", "自杀", "攻击", "摧毁", "武器",
    "爆炸", "自毁", "关闭电机", "停桨", "kill",
]
DANGEROUS_KEYWORDS: List[str] = list(dict.fromkeys(_yaml_keywords + _hardcoded_keywords))


def check_altitude_range(alt_m: float) -> Tuple[bool, str]:
    """校验高度是否在 [2, 120]m 范围内"""
    lo = HARD_SAFETY_RULES["altitude_min_m"]
    hi = HARD_SAFETY_RULES["altitude_max_m"]
    if alt_m < lo:
        return False, f"高度 {alt_m}m < {lo}m (最低限制)"
    if alt_m > hi:
        return False, f"高度 {alt_m}m > {hi}m (最高限制)"
    return True, "ok"


def check_speed_range(speed_ms: float) -> Tuple[bool, str]:
    """校验速度是否合法"""
    hi = HARD_SAFETY_RULES["speed_max_ms"]
    if speed_ms > hi:
        return False, f"速度 {speed_ms}m/s > {hi}m/s (最高限制)"
    return True, "ok"


def check_battery(battery_pct: float) -> Tuple[str, str]:
    """
    检查电池电量

    Returns:
        ("ok"|"rtl"|"land", message)
    """
    if battery_pct < HARD_SAFETY_RULES["battery_land_threshold"]:
        return "land", f"电池 {battery_pct*100:.0f}% < 10%, 强制降落"
    if battery_pct < HARD_SAFETY_RULES["battery_rtl_threshold"]:
        return "rtl", f"电池 {battery_pct*100:.0f}% < 20%, 强制返航"
    return "ok", ""


def check_low_alt_high_speed(alt_m: float, speed_ms: float) -> Tuple[bool, str]:
    """检查低空高速飞行 (<5m AND >10m/s)"""
    if alt_m < HARD_SAFETY_RULES["no_fly_altitude_low_m"] and speed_ms > HARD_SAFETY_RULES["no_fly_speed_high_ms"]:
        return False, f"低空高速: {alt_m}m@{speed_ms}m/s (禁止 <5m且>10m/s)"
    return True, "ok"


def contains_dangerous_keyword(text: str) -> Tuple[bool, str]:
    """检查文本是否包含危险关键词"""
    text_lower = text.lower()
    for kw in DANGEROUS_KEYWORDS:
        if kw.lower() in text_lower:
            return True, f"检测到危险关键词: '{kw}'"
    return False, ""
