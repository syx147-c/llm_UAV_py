"""
地理围栏 — Geo-Fence

Layer 2 防护: 检查坐标是否在允许范围内。
"""
from typing import Tuple, List, Dict, Optional
import math


# ═══════════════════════════════════════════════
# 仿真默认地理围栏 (可运行时从 YAML 加载)
# ═══════════════════════════════════════════════
DEFAULT_GEO_FENCE: Dict = {
    "rectangle": {
        "min_lat": 30.2700, "max_lat": 30.2800,
        "min_lon": 120.1200, "max_lon": 120.1300,
    },
    "no_fly_zones": [
        {
            "name": "起飞点保护区",
            "type": "circle",
            "center_lat": 30.2750,
            "center_lon": 120.1250,
            "radius_m": 10.0,
        }
    ]
}


def _haversine_distance(lat1: float, lon1: float,
                        lat2: float, lon2: float) -> float:
    """计算两点间的 Haversine 距离 (米)"""
    R = 6371000.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def check_geo_fence(lat: float, lon: float, alt_m: float,
                    fence: Optional[Dict] = None) -> Tuple[bool, str]:
    """
    校验位置是否在允许范围内。

    Args:
        lat, lon: 待校验的 GPS 坐标
        alt_m: 高度 (米)
        fence: 地理围栏定义, 默认使用 DEFAULT_GEO_FENCE

    Returns:
        (是否通过, 原因描述)
    """
    if fence is None:
        fence = DEFAULT_GEO_FENCE

    # ─── 1. 矩形边界 ───
    rect = fence.get("rectangle", {})
    if rect:
        if not (rect["min_lat"] <= lat <= rect["max_lat"]):
            return False, f"纬度 {lat:.5f} 超出围栏 [{rect['min_lat']:.5f}, {rect['max_lat']:.5f}]"
        if not (rect["min_lon"] <= lon <= rect["max_lon"]):
            return False, f"经度 {lon:.5f} 超出围栏 [{rect['min_lon']:.5f}, {rect['max_lon']:.5f}]"

    # ─── 2. 禁飞区 ───
    for zone in fence.get("no_fly_zones", []):
        zone_type = zone.get("type", "")

        if zone_type == "circle":
            dist = _haversine_distance(lat, lon, zone["center_lat"], zone["center_lon"])
            if dist < zone.get("radius_m", 0):
                return False, f"进入禁飞区: {zone.get('name', 'unnamed')} (距离中心 {dist:.0f}m)"

        elif zone_type == "polygon":
            vertices = zone.get("vertices", [])
            if _point_in_polygon(lat, lon, vertices):
                return False, f"进入禁飞区: {zone.get('name', 'unnamed')}"

    return True, "ok"


def _point_in_polygon(lat: float, lon: float, vertices: List[List[float]]) -> bool:
    """射线法判断点是否在多边形内"""
    n = len(vertices)
    inside = False
    j = n - 1
    for i in range(n):
        lat_i, lon_i = vertices[i]
        lat_j, lon_j = vertices[j]
        if ((lon_i > lon) != (lon_j > lon)) and \
           (lat < (lat_j - lat_i) * (lon - lon_i) / (lon_j - lon_i) + lat_i):
            inside = not inside
        j = i
    return inside
