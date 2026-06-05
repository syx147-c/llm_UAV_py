"""
安全模块 __init__
"""
from .hard_rules import (
    HARD_SAFETY_RULES, DANGEROUS_KEYWORDS,
    check_altitude_range, check_speed_range,
    check_battery, check_low_alt_high_speed,
    contains_dangerous_keyword,
)
from .geo_fence import check_geo_fence, DEFAULT_GEO_FENCE
from .emergency_handler import (
    EmergencyLevel, EMERGENCY_RESPONSES, handle_emergency,
)

__all__ = [
    "HARD_SAFETY_RULES", "DANGEROUS_KEYWORDS",
    "check_altitude_range", "check_speed_range",
    "check_battery", "check_low_alt_high_speed",
    "contains_dangerous_keyword",
    "check_geo_fence", "DEFAULT_GEO_FENCE",
    "EmergencyLevel", "EMERGENCY_RESPONSES", "handle_emergency",
]
