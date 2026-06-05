"""
视觉导航模块 — VL模型开放词汇检测 + 迭代视觉伺服

核心流程:
  1. VL模型看画面 → 识别目标物体的网格位置 + 大小
  2. 根据位置 + 无人机当前偏航角计算移动方向 + 步长
  3. 执行移动 → 再看 → 再调
  4. 直到悬停在目标正上方

可用函数:
  - fly_to_object(target_name)      飞到指定物体正上方
  - look_for(target_name)           检测物体在画面中的位置
  - approach_target(target_name)    单步逼近目标 (迭代伺服)
  - panoramic_scan()                360°全景扫描四周环境
  - visual_scan()                   扫描当前画面所有物体
"""

import time
import math
import sys
import threading
from typing import Optional
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage

# 共享 AirSim 基础设施 (统一客户端管理 + 地面校准)
from .airsim_shared import get_client, get_ground_z, get_drone_yaw
from .airsim_shared import bytes_to_str, extract_json


# ═══════════════════════════════════════════════
# VL 模型目标定位 (核心感知)
# ═══════════════════════════════════════════════

def look_for(target_name: str) -> dict:
    """
    用 VL 模型检测当前摄像头画面中的目标物体。

    Args:
        target_name: 目标名称, 如 "喷泉", "红色汽车", "fountain"

    Returns:
        {
          "found": bool,
          "grid": "top-left|top-center|...|bottom-right",  # 3x3网格位置
          "size": "small|medium|large",
          "distance": "near|medium|far",
          "description": "VL模型对画面的简短描述",
          "nav_hint": "move_forward|move_left|move_right|above|search"
        }
    """
    from uav_bridge.camera_capture import get_latest_frame, get_frame_age_s

    age = get_frame_age_s()
    if age > 10:
        return {"found": False, "error": f"帧过旧({age:.0f}s)", "nav_hint": "search"}

    frame = get_latest_frame()
    if frame is None:
        return {"found": False, "error": "无摄像头帧", "nav_hint": "search"}

    # 直接用本地 Grounding DINO (免费GPU)
    from uav_perception.local_detector import detect_single
    result = detect_single(frame, target_name, bbox_threshold=0.15)
    if result:
        b = result["bbox"]
        cx = (b[0] + b[2]) / 2 / frame.shape[1]
        cy = (b[1] + b[3]) / 2 / frame.shape[0]
        gw = "left" if cx < 0.33 else ("right" if cx > 0.66 else "center")
        gh = "top" if cy < 0.33 else ("bottom" if cy > 0.66 else "center")
        grid = f"{gh}-{gw}"
        w = b[2] - b[0]
        size = "large" if w > frame.shape[1]*0.3 else ("small" if w < frame.shape[1]*0.1 else "medium")
        return {
            "found": True,
            "grid": grid,
            "size": size,
            "distance": "near" if size == "large" else ("medium" if size == "medium" else "far"),
            "description": f"{target_name}",
            "nav_hint": _grid_to_nav_hint(grid, "medium"),
        }
    return {"found": False, "error": "GDINO未检测到", "nav_hint": "search"}


def _grid_to_nav_hint(grid: str, distance: str) -> str:
    """将网格位置映射为导航方向"""
    if "top" in grid and "left" in grid:
        return "forward_left"
    elif "top" in grid and "right" in grid:
        return "forward_right"
    elif "top" in grid:
        return "forward"
    elif "center" in grid and "left" in grid:
        return "left"
    elif "center" in grid and "right" in grid:
        return "right"
    elif "bottom" in grid and "left" in grid:
        return "above_left" if distance == "near" else "left"
    elif "bottom" in grid and "right" in grid:
        return "above_right" if distance == "near" else "right"
    elif "bottom" in grid:
        return "above" if distance == "near" else "forward_slow"
    else:
        return "forward"  # center


# ═══════════════════════════════════════════════
# 导航执行 (迭代视觉伺服)
# ═══════════════════════════════════════════════

def approach_target(target_name: str) -> dict:
    """
    单步逼近目标: 看一眼 → 算方向 → 移一步 → 返回状态。
    由 fly_to_object() 循环调用, 也可单独使用做手动控制。

    Returns:
        {"status": "moving|above|not_found|error", "detail": str, "detection": dict}
    """
    detection = look_for(target_name)

    if detection.get("error"):
        return {"status": "error", "detail": detection["error"], "detection": detection}

    if not detection.get("found"):
        return {"status": "not_found", "detail": f"未在画面中发现 {target_name}", "detection": detection}

    grid = detection.get("grid", "center")
    size = detection.get("size", "medium")
    distance = detection.get("distance", "medium")

    # 读当前高度
    c = get_client()
    ground = get_ground_z(c)
    current_alt = (ground - c.getMultirotorState().kinematics_estimated.position.z_val) if ground else 20.0

    # 判断是否已在正上方 — 必须高度 < 8m 才算
    if _is_above_target(grid, size, distance):
        if current_alt < 8.0:
            return {"status": "above", "detail": f"已在{target_name}正上方 (高度{current_alt:.1f}m)", "detection": detection}
        else:
            # VL 说在下方但高度太高，先下降再判断
            body_dx, body_dy = 0.0, 0.0
            dz = -min(current_alt * 0.3, 5.0)  # 下降30%, 最多5m
            print(f"[调整] {target_name}在画面下方, 高度{current_alt:.1f}m, 先下降{abs(dz):.1f}m")
    else:
        # 正常计算移动方向
        body_dx, body_dy, dz = _compute_move_delta(grid, size, distance)

    # 偏航旋转: 机体 → NED
    yaw = get_drone_yaw(c)
    dx, dy = _rotate_body_to_ned(body_dx, body_dy, yaw)

    # 执行移动
    try:
        from .airsim_shared import check_safety
        p0 = c.getMultirotorState().kinematics_estimated.position
        ground = get_ground_z(c)
        tx = p0.x_val + dx
        ty = p0.y_val + dy
        tz = p0.z_val - dz  # NED: up = -z

        violation = check_safety(tx, ty, tz, c)
        if violation:
            print(f"!!! {violation} !!!")
            return {"status": "blocked", "detail": violation, "detection": detection}

        dist = (dx**2 + dy**2 + dz**2) ** 0.5
        timeout = max(int(dist / 3.0) + 5, 8)
        speed = 3.0 if dist < 5 else 5.0

        print(f"[接近] {target_name} 在{grid} {size}/{distance} alt={current_alt:.1f}m → Δx={dx:.1f} Δy={dy:.1f} Δz={dz:.1f}")
        c.moveToPositionAsync(tx, ty, tz, speed, timeout).join()
        time.sleep(1)

        return {
            "status": "moving",
            "detail": f"向{grid}方向移动 dx={dx:.1f} dy={dy:.1f} dz={dz:.1f}",
            "detection": detection,
        }
    except Exception as e:
        return {"status": "error", "detail": f"移动失败: {e}", "detection": detection}


def _is_above_target(grid: str, size: str, distance: str) -> bool:
    """判断无人机是否已在目标正上方"""
    # 目标在画面底部 + 近 → 在上方 (无论大小)
    if "bottom" in grid and distance == "near":
        return True
    # 目标在画面底部中心 + 中/大尺寸 + 近 → 在上方
    if grid == "bottom-center" and size in ("medium", "large"):
        return True
    # 目标居中 + 大尺寸 + 近 → 可能在上方
    if grid == "center" and size == "large" and distance == "near":
        return True
    return False


def _compute_move_delta(grid: str, size: str, distance: str) -> tuple:
    """
    计算机体坐标系移动增量 (body_dx=前, body_dy=右, dz=上升)。
    调用方通过 tz = p0.z_val - dz 转换到 NED。

    body_dx = 前向 (画面top方向)
    body_dy = 右向 (画面right方向)
    dz = 上升量 (正值=上升, NED: z减小=高度增加)
    """
    # 基础步长 (米) — 根据物体在画面中的大小和距离自适应
    if size == "large" and distance == "near":
        base_forward = 0.5
        base_lateral = 0.3
        base_vertical = 1.0
    elif size == "medium" and distance == "near":
        base_forward = 1.5
        base_lateral = 0.8
        base_vertical = 1.5
    elif size == "small" and distance == "near":
        base_forward = 3.0
        base_lateral = 1.5
        base_vertical = 2.0
    elif size == "large" and distance == "medium":
        base_forward = 2.0
        base_lateral = 1.0
        base_vertical = 2.0
    elif size == "medium" and distance == "medium":
        base_forward = 4.0
        base_lateral = 2.0
        base_vertical = 2.0
    elif size == "small" and distance == "medium":
        base_forward = 6.0
        base_lateral = 3.0
        base_vertical = 3.0
    elif distance == "far":
        base_forward = 8.0
        base_lateral = 4.0
        base_vertical = 3.0
    else:
        base_forward = 3.0
        base_lateral = 1.5
        base_vertical = 1.5

    body_dx = body_dy = dz = 0.0

    # 前向分量 (top = 远处, 需要前进)
    if "top" in grid:
        body_dx = base_forward
    elif "bottom" in grid:
        body_dx = base_forward * 0.2
    elif "center" in grid:
        body_dx = base_forward * 0.5

    # 侧向分量 (左= -body_y, 右= +body_y)
    if "left" in grid:
        body_dy = -base_lateral
    elif "right" in grid:
        body_dy = base_lateral

    # 垂直分量 (下降接近目标)
    if distance == "near" and "bottom" in grid:
        dz = -base_vertical

    return round(body_dx, 1), round(body_dy, 1), round(dz, 1)


def _rotate_body_to_ned(body_dx: float, body_dy: float, yaw_deg: float) -> tuple:
    """
    将机体坐标系移动向量旋转到 NED 坐标系。

    机体: body_dx=前(画面top方向), body_dy=右(画面right方向)
    NED:  x=北, y=东
    yaw_deg: 0=北, 90=东
    """
    yaw = math.radians(yaw_deg)
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    # 旋转矩阵: [cos, -sin; sin, cos] 应用于 [body_dx, body_dy]
    ned_dx = body_dx * cos_y - body_dy * sin_y
    ned_dy = body_dx * sin_y + body_dy * cos_y
    return round(ned_dx, 1), round(ned_dy, 1)


# ═══════════════════════════════════════════════
# 高层 API: 完整视觉导航任务
# ═══════════════════════════════════════════════

def fly_to_object(target_name: str, search_altitude: float = 20.0,
                  max_iterations: int = 15, descend_above: bool = True) -> dict:
    """
    自动搜索并飞到目标物体正上方。

    完整流程:
      1. 起飞到搜索高度
      2. 循环: VL看画面 → 判断位置 → 移动 → 再看
      3. 到达正上方后可选下降

    Args:
        target_name: 目标物体名称 (如 "喷泉", "红色汽车", "fountain")
        search_altitude: 搜索高度(米), 默认20m
        max_iterations: 最大迭代次数, 默认15
        descend_above: 到达正上方后是否下降到低空, 默认True

    Returns:
        {"success": bool, "message": str, "iterations": int, "final_state": dict}
    """
    c = get_client()
    ground = get_ground_z(c)

    print(f"\n{'='*50}")
    print(f"[视觉导航] 目标: {target_name}")
    print(f"[视觉导航] 搜索高度: {search_altitude}m, 最大迭代: {max_iterations}")
    print(f"{'='*50}")

    # ── 第1步: 起飞 ──
    c.enableApiControl(True)
    c.armDisarm(True)

    raw = c.client.call('getMultirotorState', 'Drone1')
    state = bytes_to_str(raw)
    pos = state.get('kinematics_estimated', {}).get('position', {})
    z_before = pos.get('z_val', 0)
    alt_before = (ground - z_before) if ground else -z_before

    print(f"[视觉导航] GroundZ={ground:.1f}, 当前z={z_before:.1f}, alt={alt_before:.1f}m")
    print(f"[起飞] 当前高度: {alt_before:.1f}m → 目标: {search_altitude}m")

    # 如果已在目标高度 (±2m), 跳过起飞
    if abs(alt_before - search_altitude) < 2.0:
        print(f"[起飞] 已在目标高度 {alt_before:.1f}m, 跳过")
    else:
        if alt_before < 0.5:
            c.takeoffAsync(15).join()
            time.sleep(1)

        target_z = (ground or z_before) - search_altitude
        delta = abs(search_altitude - alt_before)
        timeout = max(int(delta / 2.5) + 10, 15)
        c.moveToZAsync(target_z, 3, timeout).join()
        time.sleep(1)

        z_after = c.getMultirotorState().kinematics_estimated.position.z_val
        alt_after = (ground or z_before) - z_after
        print(f"[起飞] 到达 {alt_after:.1f}m")

        # 起飞高度验证
        if abs(alt_after - search_altitude) > 3:
            print(f"[警告] 高度偏差大, 重试...")
            c.moveToZAsync(target_z, 2, 15).join()
            time.sleep(1)

    # ── 第2步: 迭代视觉伺服 ──
    search_steps = 0       # 连续未发现计数
    total_search_steps = 0  # 总搜索步数 (防止无限循环)

    for i in range(max_iterations):
        print(f"\n[迭代 {i+1}/{max_iterations}] 检测 {target_name}...")

        result = approach_target(target_name)
        status = result["status"]
        detection = result.get("detection", {})

        if status == "error":
            print(f"[错误] {result['detail']}")
            time.sleep(1)
            continue

        if status == "above":
            print(f"\n{'='*50}")
            print(f"[成功] 已到达 {target_name} 正上方!")

            # 获取最终状态 (重新读取, 避免用缓存值)
            raw = c.client.call('getMultirotorState', 'Drone1')
            st = bytes_to_str(raw)
            p = st.get('kinematics_estimated', {}).get('position', {})
            gz = get_ground_z(c)
            if gz is None:
                print("[错误] 无法读取地面高度!")
                gz = p.get('z_val', 0)
            final_alt = gz - p.get('z_val', 0)
            print(f"位置: x={p.get('x_val',0):.1f} y={p.get('y_val',0):.1f} alt={final_alt:.1f}m (ground_z={gz:.1f})")
            print(f"{'='*50}")

            # 可选: 下降到目标上方
            if descend_above and final_alt > 5:
                descend_alt = max(search_altitude * 0.25, 5.0)
                print(f"[下降] 从 {final_alt:.1f}m 降到 {descend_alt:.0f}m...")
                c.moveToZAsync(gz - descend_alt, 2, 15).join()
                time.sleep(1)
                z_final = c.getMultirotorState().kinematics_estimated.position.z_val
                gz2 = get_ground_z(c) or gz
                print(f"[下降] 最终高度: {gz2 - z_final:.1f}m")

            return {
                "success": True,
                "message": f"已到达{target_name}正上方",
                "iterations": i + 1,
                "final_state": {
                    "x": round(p.get('x_val', 0), 1),
                    "y": round(p.get('y_val', 0), 1),
                    "alt": round(final_alt, 1),
                }
            }

        if status == "not_found":
            search_steps += 1
            total_search_steps += 1
            desc = detection.get("description", "无画面描述")
            print(f"[搜索] 第{search_steps}次未发现 (总计{total_search_steps}): {desc}")

            if search_steps == 1:
                # 第1次: 前进一点扩大视野
                print("[搜索] 前进5m扩大视野...")
                p = c.getMultirotorState().kinematics_estimated.position
                c.moveToPositionAsync(p.x_val + 5, p.y_val, target_z, 3, 10).join()
                time.sleep(1)
            elif search_steps == 2:
                # 第2次: 360°全景扫描, 每90°停一下用VL看一眼
                print("[搜索] 开始360°全景扫描...")
                found_in_scan = False
                for yaw in [90, 180, 270]:
                    print(f"[扫描] 旋转到 {yaw}°...")
                    c.rotateToYawAsync(yaw, 8).join()
                    time.sleep(2)
                    scan_result = look_for(target_name)
                    if scan_result.get("found"):
                        print(f"[扫描] 在 {yaw}° 方向发现 {target_name}!")
                        found_in_scan = True
                        break
                if not found_in_scan:
                    print("[扫描] 未发现, 转回0°继续...")
                    c.rotateToYawAsync(0, 8).join()
                    time.sleep(2)
            elif search_steps <= 5:
                # 3-5次: 移动到新位置重新搜索
                offsets = [(10, 0), (-5, 8), (5, -8)]
                idx = min(search_steps - 3, len(offsets) - 1)
                dx, dy = offsets[idx]
                print(f"[搜索] 移动到新位置 dx={dx} dy={dy}...")
                p = c.getMultirotorState().kinematics_estimated.position
                c.moveToPositionAsync(p.x_val + dx, p.y_val + dy, target_z, 3, 12).join()
                time.sleep(1)
            else:
                # 超过5次: 升高一次, 之后不再重复升高
                if total_search_steps <= 6:
                    print(f"[搜索] 升高到 {search_altitude + 10}m 扩大视野...")
                    new_z = (ground or 0) - (search_altitude + 10)
                    c.moveToZAsync(new_z, 2, 12).join()
                    time.sleep(1)
                else:
                    # 已经升过, 继续不同角度搜索
                    p = c.getMultirotorState().kinematics_estimated.position
                    c.moveToPositionAsync(p.x_val + 8, p.y_val + 5, target_z, 3, 10).join()
                    time.sleep(1)
            continue

        if status == "moving":
            search_steps = 0  # 重置连续未发现计数
            print(f"[移动] {result['detail']}")

    # ── 超时 ──
    print(f"\n[超时] {max_iterations}次迭代未能到达{target_name}")
    return {
        "success": False,
        "message": f"未能在{max_iterations}次迭代内到达{target_name}",
        "iterations": max_iterations,
    }


# ═══════════════════════════════════════════════
# 全景扫描: 8方向 DINO-X 全覆盖扫描
# ═══════════════════════════════════════════════

# 方向名称映射
_DIRECTIONS = {
    0: "北", 45: "东北", 90: "东", 135: "东南",
    180: "南", 225: "西南", 270: "西", 315: "西北",
}
_YAW_TO_DIR = {yaw: name for yaw, name in _DIRECTIONS.items()}


def panoramic_scan(yaw_steps: int = 4, altitude: float = None) -> dict:
    """
    360°全景扫描: 默认4方向(每90°), 用DINO-X+GDINO检测。
    4方向 = 东/南/西/北, 8方向 = 每45°全覆盖。

    Returns:
        {
          "scan_altitude": float,
          "directions": {
            "北": {"yaw": 0, "objects": [{"name": "tree", "bbox": [...], "score": 0.5}, ...]},
            "东北": {...}, ...
          },
          "summary": [{"direction": "北", "name": "道路", "count": 1}, ...]
        }
    """
    import os as _os
    from uav_bridge.camera_capture import get_latest_frame

    c = get_client()
    ground = get_ground_z(c)
    raw = c.client.call('getMultirotorState', 'Drone1')
    state = bytes_to_str(raw)
    pos = state.get('kinematics_estimated', {}).get('position', {})
    current_z = pos.get('z_val', 0)

    # 调整高度
    if altitude is not None and ground is not None:
        print(f"[全景] 调整高度到 {altitude}m...")
        c.moveToZAsync(ground - altitude, 2, 10).join()
        time.sleep(1)

    # 从当前偏航开始, 前方半圆优先 → 再扫后方半圆
    current_yaw = get_drone_yaw(c)
    if yaw_steps <= 4:
        offsets = [0, 90, 180, 270]  # 4 方向: 前/右/后/左 (相对当前朝向)
    else:
        offsets = [0, 45, -45, 90, -90, 135, -135, 180]  # 8 方向全覆盖
    angles = [(current_yaw + off) % 360 for off in offsets[:yaw_steps]]
    results = {}

    print(f"[全景] 从当前朝向{current_yaw:.0f}°开始, 前方→后方扫描...")
    for idx, raw_yaw in enumerate(angles):
        yaw = round(raw_yaw / 45) * 45 % 360  # 取整到最近45°
        dir_name = _YAW_TO_DIR.get(yaw, f"{yaw}°")
        print(f"[全景] → {dir_name} ({yaw}°)")
        c.rotateToYawAsync(yaw, 8).join()
        time.sleep(2)

        frame = get_latest_frame()
        if frame is None:
            results[dir_name] = {"yaw": yaw, "objects": []}
            continue

        objects = []
        scene_desc = f"{dir_name}方向"

        # 本地 Grounding DINO (免费GPU)
        try:
            from uav_perception.local_detector import detect_objects as gdino_detect
            gdino_objs = gdino_detect(frame, "tree . road . building . car . water . statue . fountain . bench . rock . person . vehicle", 0.15)
            for o in gdino_objs[:6]:
                objects.append({"name": o["category"], "score": o["score"], "color": "", "bbox": o["bbox"]})
            if objects:
                print(f"  GDINO: {len(objects)}个 - {', '.join(o['name'] for o in objects[:5])}")
            else:
                print(f"  GDINO: 0个物体")
        except Exception as e:
            print(f"  GDINO失败: {e}")

        results[dir_name] = {"yaw": yaw, "objects": objects, "scene": scene_desc}

    # 转回0°
    c.rotateToYawAsync(0, 8).join()
    time.sleep(1)

    # 构建汇总
    summary = []
    for dir_name, data in results.items():
        from collections import Counter
        name_counts = Counter(o["name"] for o in data["objects"])
        for name, cnt in name_counts.items():
            summary.append({
                "direction": dir_name,
                "name": name,
                "count": cnt,
                "yaw": data["yaw"],
            })

    total = sum(len(d["objects"]) for d in results.values())
    print(f"[全景] 完成: {len(angles)}方向, {total}个检测")

    result = {
        "scan_altitude": altitude or (ground - current_z if ground else 20),
        "directions": results,
        "summary": summary,
    }
    _update_scan_cache(result)

    # 更新环境记忆 (持久化语义地图)
    try:
        from .environment_memory import update_from_scan
        p = c.getMultirotorState().kinematics_estimated.position
        update_from_scan(result,
                         drone_x=p.x_val, drone_y=p.y_val,
                         drone_alt=(ground - p.z_val) if ground else 20,
                         drone_yaw=current_yaw)
    except Exception:
        pass

    return result


# ═══════════════════════════════════════════════
# 简化版 API (兼容 code_agent exec 环境)
# ═══════════════════════════════════════════════

def search_and_fly(target_name: str, altitude: float = 20.0) -> dict:
    """
    fly_to_object 的简化别名, 更适合 LLM 调用。

    Usage: search_and_fly("喷泉")
    """
    return fly_to_object(target_name, search_altitude=altitude)


def visual_scan() -> dict:
    """
    扫描当前画面, 列出所有可见物体 (VL模型开放词汇识别)。
    不限于 YOLO 的 COCO 80类, 可识别任意物体。

    Returns:
        {"objects": [{"name": str, "color": str, "grid": str, "size": str}, ...]}
    """
    from uav_bridge.camera_capture import get_latest_frame, get_frame_age_s

    age = get_frame_age_s()
    if age > 10:
        return {"scene": "画面不可用", "objects": [], "error": f"帧过旧({age:.0f}s)"}

    # 本地 Grounding DINO (免费GPU, 开放词汇)
    try:
        frame = get_latest_frame()
        if frame is None:
            return {"scene": "无画面", "objects": [], "error": "无摄像头帧"}
        from uav_perception.local_detector import detect_objects
        objs = detect_objects(frame, "tree . road . building . car . water . statue . fountain . bench . rock . person . vehicle", 0.15)
        result = {"scene": "地面扫描", "objects": []}
        grid_labels = ["top-left", "top-center", "top-right", "mid-left", "center", "mid-right", "bottom-left", "bottom-center", "bottom-right"]
        for o in objs:
            b = o["bbox"]
            cx = (b[0] + b[2]) / 2 / frame.shape[1]
            cy = (b[1] + b[3]) / 2 / frame.shape[0]
            gx = min(2, max(0, int(cx * 3)))
            gy = min(2, max(0, int(cy * 3)))
            grid = grid_labels[gy * 3 + gx]
            w = b[2] - b[0]
            size = "large" if w > frame.shape[1]*0.4 else ("medium" if w > frame.shape[1]*0.15 else "small")
            result["objects"].append({"name": o["category"], "color": "", "grid": grid, "size": size})
        print(f"[视觉扫描] {result['scene']} | {len(result['objects'])}个物体")
        for obj in result["objects"]:
            print(f"  - {obj['name']} @{obj['grid']} {obj['size']}")
        return result
    except Exception as e:
        print(f"[视觉扫描] GDINO失败: {e}")
        return {"scene": "扫描失败", "objects": [], "error": str(e)}


# ═══════════════════════════════════════════════
# ═══════════════════════════════════════════════
# 扫描结果缓存 — 避免重复扫描
# ═══════════════════════════════════════════════
_LAST_SCAN = None
_SCAN_LOCK = threading.Lock()


def get_last_scan():
    return _LAST_SCAN


def _update_scan_cache(scan_result: dict):
    """从全景扫描结果更新缓存: {物体名 → 最佳方向} (线程安全)"""
    global _LAST_SCAN, _SCAN_LOCK
    cache = {}
    for s in scan_result.get("summary", []):
        name = s["name"]
        direction = s["direction"]
        yaw = s["yaw"]
        count = s.get("count", 1)
        if name not in cache or count > cache[name].get("count", 0):
            cache[name] = {"direction": direction, "yaw": yaw, "count": count}
    with _SCAN_LOCK:
        _LAST_SCAN = cache
    print(f"[缓存] 已更新: {len(cache)} 种物体")


def _lookup_scan(target: str) -> Optional[dict]:
    """从缓存中查找目标的方向 (线程安全)"""
    global _LAST_SCAN, _SCAN_LOCK
    with _SCAN_LOCK:
        cache = _LAST_SCAN
    if cache is None:
        return None
    target_lower = target.lower().replace("方向", "").replace("的", "")
    for name, info in cache.items():
        if name in target_lower or target_lower in name:
            return info
    for name, info in cache.items():
        for part in target_lower.split():
            if part in name:
                return info
    return None


# ═══════════════════════════════════════════════
# DINO-X 精确导航 — bbox + 深度 → GPS → 飞过去
# ═══════════════════════════════════════════════

def _pixel_to_ned_delta(cx: float, cy: float, depth_m: float,
                         drone_yaw_deg: float,
                         img_w: int = 256, img_h: int = 144,
                         fov_h_deg: float = 90.0) -> tuple:
    """
    将画面像素坐标 + 深度 → 机体坐标系 ENU 偏移 → NED 偏移。

    Returns: (ned_dx, ned_dy)  NED: x=北, y=东
    """
    # FOV 垂直 (根据宽高比估算)
    fov_v_deg = fov_h_deg * img_h / img_w

    # 焦距 (像素单位)
    f_h = (img_w / 2) / math.tan(math.radians(fov_h_deg) / 2)
    f_v = (img_h / 2) / math.tan(math.radians(fov_v_deg) / 2)

    # 像素 → 相机归一化平面
    xn = (cx - img_w / 2) / f_h
    yn = (cy - img_h / 2) / f_v

    # 相机坐标系 (前=Z, 右=X, 下=Y)
    cam_x = xn * depth_m
    cam_y = yn * depth_m
    cam_z = depth_m

    # 相机 → 机体 (相机朝前下方 15°)
    pitch_cam = math.radians(-15)
    cos_p, sin_p = math.cos(pitch_cam), math.sin(pitch_cam)
    body_x = cam_x
    body_y = cam_z * sin_p + cam_y * cos_p
    body_z = cam_z * cos_p - cam_y * sin_p

    # 机体 → NED (旋转偏航角)
    yaw = math.radians(drone_yaw_deg)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    ned_dx = body_x * cos_y - body_y * sin_y  # 北
    ned_dy = body_x * sin_y + body_y * cos_y  # 东

    return round(ned_dx, 2), round(ned_dy, 2)


def _get_bbox_depth(client, bbox: list) -> Optional[float]:
    """获取 bbox 中心位置的深度值"""
    try:
        from uav_perception.vision_pipeline_node import _sample_depth
        from uav_bridge.ros2_subscriber import get_latest_depth_map
        depth_map = get_latest_depth_map()
        if depth_map is not None:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            d = _sample_depth(depth_map, (x1, y1, x2, y2))
            if d is not None and d > 0:
                return round(d, 2)
    except Exception:
        pass
    return None


def _parse_direction_and_target(text: str) -> tuple:
    """
    从文本中解析方向+目标名。
    "东北方向的树" → (target="tree", direction="东北", yaw=45)
    "西南的路"     → (target="road", direction="西南", yaw=225)
    "树"           → (target="tree", direction=None, yaw=None)
    """
    import re
    dir_map = {
        "北": "北", "东北": "东北", "东": "东", "东南": "东南",
        "南": "南", "西南": "西南", "西": "西", "西北": "西北",
        "north": "北", "northeast": "东北", "east": "东", "southeast": "东南",
        "south": "南", "southwest": "西南", "west": "西", "northwest": "西北",
    }
    yaw_map = {
        "北": 0, "东北": 45, "东": 90, "东南": 135,
        "南": 180, "西南": 225, "西": 270, "西北": 315,
    }

    text_lower = text.lower().strip()

    for dir_word, dir_name in sorted(dir_map.items(), key=lambda x: -len(x[0])):
        if text_lower.startswith(dir_word) or f"{dir_word}方向" in text_lower or f"{dir_word}的" in text_lower:
            # 提取方向后的目标名: 去掉 "方向" / "的" 等助词
            target = re.sub(rf'{dir_word}(方向|的)?的?\s*', '', text, count=1).strip()
            if not target:
                target = text  # 无法分离, 保留原始
            return target, dir_name, yaw_map[dir_name]

    return text, None, None


def fly_to_object(target_name: str, search_altitude: float = 20.0,
                  max_iterations: int = 4) -> dict:
    """
    DINO-X 精确视觉导航: 支持方向定位。

    支持格式:
      - "道路" → 自动搜索
      - "东北方向的树" → 先面向东北再搜索树
      - "tree" → 英文直接使用

    流程: 扫描→定位→bbox→NED偏移→飞行→验证
    """
    import os as _os
    from uav_bridge.camera_capture import get_latest_frame, get_frame_age_s

    c = get_client()
    ground = get_ground_z(c)
    if ground is None:
        return {"success": False, "message": "无法获取地面高度, 请先落地校准", "iterations": 0}

    # 解析方向
    target_clean, direction, target_yaw = _parse_direction_and_target(target_name)
    if direction:
        print(f"[解析] 目标='{target_clean}' 方向={direction}({target_yaw}°)")
    else:
        print(f"[解析] 目标='{target_clean}' 无方向限定")

    # 检测器: 本地 Grounding DINO 优先 (免费), DINO-X 兜底
    try:
        from uav_perception.local_detector import detect_single
        print("[检测] 使用本地 Grounding DINO (免费)")
    except Exception:
        token = _os.environ.get("DINO_X_API_TOKEN")
        if not token:
            raise RuntimeError("DINO_X_API_TOKEN 未设置且本地GDINO不可用")
        from uav_perception.grounding_detector import init_detector, detect_single
        init_detector(token)
        print("[检测] 使用 DINO-X API")

    print(f"\n{'='*60}")
    print(f"[DINO-X导航] '{target_clean}'  搜索高度: {search_altitude}m")
    if direction:
        print(f"[DINO-X导航] 限定方向: {direction}({target_yaw}°)")
    print(f"{'='*60}")

    # ── 起飞 ──
    c.enableApiControl(True)
    c.armDisarm(True)
    raw = c.client.call('getMultirotorState', 'Drone1')
    state = bytes_to_str(raw)
    kin = state.get('kinematics_estimated', {}) if isinstance(state, dict) else {}
    p0 = kin.get('position', {}) if isinstance(kin, dict) else {}
    z_before = p0.get('z_val', -search_altitude)
    ground = ground or z_before
    alt_before = ground - z_before

    # 记录 home 点 (安全距离限制需要)
    from .airsim_shared import set_home_position
    set_home_position(p0.get('x_val', 0), p0.get('y_val', 0), z_before)

    print(f"[起飞] 当前: {alt_before:.1f}m → 目标: {search_altitude}m  (GroundZ={ground:.1f})")

    if abs(alt_before - search_altitude) > 2:
        if alt_before < 0.5:
            c.takeoffAsync(10).join()
            time.sleep(1)
        c.moveToZAsync(ground - search_altitude, 3, 15).join()
        time.sleep(1)
        z_now = c.getMultirotorState().kinematics_estimated.position.z_val
        print(f"[起飞] 到达 {(ground - z_now):.1f}m")
    else:
        print(f"[起飞] 已在目标高度, 跳过")

    # ── 查缓存: 之前扫描过这个物体? ──
    if target_yaw is None:
        cached = _lookup_scan(target_clean)
        if cached:
            target_yaw = cached["yaw"]
            direction = cached["direction"]
            print(f"[缓存] {target_clean} 曾在{direction}方向({target_yaw}°)发现")

    # ── 面向目标方向 ──
    if target_yaw is not None:
        print(f"[方向] 转向 {direction or target_yaw}°({target_yaw}°)...")
        c.rotateToYawAsync(target_yaw, 8).join()
        time.sleep(2)

    # ── 迭代检测+导航 (最多8次旋转 = 一圈) ──
    search_step = 0
    for i in range(max_iterations):
        print(f"\n[迭代 {i+1}/{max_iterations}] DINO-X 检测 '{target_clean}'...")

        frame = get_latest_frame()
        if frame is None or get_frame_age_s() > 15:
            print(f"[警告] 无帧或帧过旧({get_frame_age_s():.0f}s)")
            time.sleep(1)
            continue

        # DINO-X 检测
        result = detect_single(frame, target_clean)

        if result is None:
            search_step += 1
            if search_step > 4:
                print(f"[失败] {search_step}次未找到 '{target_clean}', 终止")
                return {"success": False,
                        "message": f"未发现{target_clean}", "iterations": i + 1}

            if target_yaw is not None:
                offsets = [0, 45, -45, 90]
                yaw = (target_yaw + offsets[min(search_step - 1, 3)]) % 360
                print(f"[搜索] {direction}方向微调至{yaw}°...")
            else:
                yaws = [0, 90, 180, 270]
                yaw = yaws[min(search_step - 1, 3)]
                print(f"[搜索] 转向{yaw}°...")

            c.rotateToYawAsync(yaw, 8).join()
            time.sleep(2)
            continue

        # ── 找到了! ──
        bbox = result["bbox"]
        score = result["score"]
        category = result.get("category", target_clean)
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bbox_w, bbox_h = x2 - x1, y2 - y1
        print(f"[发现] {category}  bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})  "
              f"中心=({cx:.0f},{cy:.0f})  score={score:.2f}")

        # 深度
        depth_m = _get_bbox_depth(c, bbox)
        if depth_m is None or depth_m <= 0.5:
            current_z = c.getMultirotorState().kinematics_estimated.position.z_val
            current_alt = (ground - current_z) if ground else search_altitude
            depth_m = current_alt * 1.2
            print(f"[深度] 估算: {depth_m:.1f}m")

        # bbox → NED
        img_h, img_w = frame.shape[:2]
        yaw = get_drone_yaw(c)
        ned_dx, ned_dy = _pixel_to_ned_delta(cx, cy, depth_m, yaw, img_w, img_h)

        p0 = c.getMultirotorState().kinematics_estimated.position
        target_x = p0.x_val + ned_dx
        target_y = p0.y_val + ned_dy
        target_z = ground - search_altitude
        dist = (ned_dx**2 + ned_dy**2)**0.5
        print(f"[导航] Δ=({ned_dx:.1f}N,{ned_dy:.1f}E) dist={dist:.1f}m yaw={yaw:.0f}°")

        from .airsim_shared import check_safety
        violation = check_safety(target_x, target_y, target_z, c)
        if violation:
            print(f"!!! {violation} !!!")
            return {"success": False, "message": violation, "iterations": i + 1}

        # ── 飞行 ──
        if dist < 2.0:
            descend_alt = max(alt_before * 0.3, 5.0)
            print(f"[到达] 距{dist:.1f}m, 下降到{descend_alt:.0f}m")
            c.moveToZAsync(ground - descend_alt, 2, 15).join()
            time.sleep(2)
            z_final = c.getMultirotorState().kinematics_estimated.position.z_val
            print(f"[成功] 已在{target_clean}上方 {(ground - z_final):.1f}m")
            return {"success": True, "message": f"已到达{target_clean}上方", "iterations": i + 1}
        else:
            timeout = max(int(dist / 4) + 8, 12)
            print(f"[飞行] → ({target_x:.1f},{target_y:.1f}) timeout={timeout}s")
            c.moveToPositionAsync(target_x, target_y, target_z, 5, timeout).join()
            time.sleep(1)
            # 飞完即判定到达, 不重复DINO-X验证(省token)

    return {"success": False,
            "message": f"未能在{max_iterations}次迭代内到达{target_clean}",
            "iterations": max_iterations}
