"""
人工势场法 (APF) 避障引擎

原理:
  总势场 U(q) = U_att(q) + U_rep(q)
  吸引力: U_att(q)  = 0.5 × K_att × d(q, goal)^2
  排斥力: U_rep(q)  = 0.5 × K_rep × (1/d(q,obs) - 1/d0)^2
  合力:   F(q) = -∇U(q) → 避障方向 + 速度指令

改进 (参考 arXiv:2506.06811):
  - 旋转力场破除局部极小值
  - 方向加权排斥力 (逼近障碍物→加倍)
  - 速度自适应 (障碍物速度越快→排斥力越大)
"""
import numpy as np
from typing import List, Tuple, Optional


class PotentialFieldPlanner:
    """
    人工势场法避障规划器。

    用法:
        planner = PotentialFieldPlanner(k_att=1.0, k_rep=100.0, d0=5.0)
        vel_cmd = planner.compute_velocity(current_pos, goal_pos, obstacles, max_speed=15.0)
    """

    def __init__(self, k_att: float = 1.0, k_rep: float = 100.0,
                 d0_m: float = 5.0, rotation_gain: float = 0.5):
        self.k_att = k_att
        self.k_rep = k_rep
        self.d0 = d0_m
        self.k_rot = rotation_gain

        # 局部极小值检测
        self.stuck_threshold = 0.1  # 连续多少秒速度接近0算stuck
        self.stuck_timer = 0.0
        self.prev_force = np.zeros(3)

    def compute_velocity(self,
                         current_pos: np.ndarray,
                         goal_pos: np.ndarray,
                         obstacles: List[List[float]],
                         max_speed: float = 15.0,
                         dt: float = 0.02) -> Tuple[np.ndarray, dict]:
        """
        计算避障速度指令。

        Args:
            current_pos: [x, y, z] 当前位置 (NED 或 ENU)
            goal_pos: [x, y, z] 目标位置
            obstacles: [[x, y, z, radius, vx, vy, vz], ...]
            max_speed: 最大速度限制 m/s
            dt: 时间步长

        Returns:
            velocity_cmd: [vx, vy, vz] (已裁剪)
            info: {"F_att": ..., "F_rep": ..., "stuck": bool}
        """
        current_pos = np.asarray(current_pos, dtype=np.float64)
        goal_pos = np.asarray(goal_pos, dtype=np.float64)

        # ─── 吸引力 ───
        diff = goal_pos - current_pos
        dist_to_goal = np.linalg.norm(diff)
        if dist_to_goal < 0.1:
            # 已到达目标
            return np.zeros(3), {"F_att": np.zeros(3), "F_rep": np.zeros(3), "stuck": False, "arrived": True}

        F_att = self.k_att * diff / dist_to_goal

        # ─── 排斥力 ───
        F_rep = np.zeros(3)
        for obs in obstacles:
            obs_pos = np.array(obs[:3], dtype=np.float64)
            obs_radius = obs[3] if len(obs) > 3 else 1.0
            obs_vel = np.array(obs[4:7], dtype=np.float64) if len(obs) > 6 else np.zeros(3)

            # 距离 (考虑障碍物半径)
            to_obs = current_pos - obs_pos
            dist = np.linalg.norm(to_obs) - obs_radius

            if dist > self.d0 or dist <= 0.001:
                continue

            # 排斥力大小
            rep_magnitude = self.k_rep * (1.0 / dist - 1.0 / self.d0) / (dist ** 2)

            # 方向向量 (从障碍物指向无人机)
            rep_direction = to_obs / (np.linalg.norm(to_obs) + 1e-6)

            # ─── 改进 1: 方向加权 ───
            # 障碍物向无人机逼近 → 排斥力 ×1.5
            relative_vel = np.dot(obs_vel, rep_direction)
            if relative_vel < 0:  # 障碍物逼近
                rep_magnitude *= 1.5

            # ─── 改进 2: 速度自适应 ───
            # 相对速度越大, 排斥力越强
            speed_factor = 1.0 + 0.5 * abs(relative_vel) / max_speed
            rep_magnitude *= min(speed_factor, 2.0)

            F_rep += rep_magnitude * rep_direction

        # ─── 合力 ───
        F_total = F_att + F_rep

        # ─── 改进 3: 旋转力场 (破除局部极小值) ───
        if np.linalg.norm(F_total) < self.stuck_threshold * self.k_att:
            self.stuck_timer += dt
            if self.stuck_timer > 0.5:  # 卡住超过 0.5s
                # 施加旋转力 (绕z轴)
                rot_force = self.k_rot * np.array([
                    -diff[1], diff[0], 0  # 垂直 ×90 度旋转
                ])
                rot_force = rot_force / (np.linalg.norm(rot_force) + 1e-6) * self.k_att
                F_total += rot_force
        else:
            self.stuck_timer = 0.0

        # ─── 速度裁剪 ───
        vel_cmd = np.clip(F_total, -max_speed, max_speed)

        # 垂直速度限制
        vel_cmd[2] = np.clip(vel_cmd[2], -5.0, 5.0)

        self.prev_force = F_total

        return vel_cmd, {
            "F_att": F_att.tolist(),
            "F_rep": F_rep.tolist(),
            "F_total": F_total.tolist(),
            "stuck": self.stuck_timer > 0.5,
            "dist_to_goal": float(dist_to_goal),
        }


# ═══════════════════════════════════════════════
# 便利函数 (从 depth map 提取障碍物列表)
# ═══════════════════════════════════════════════
def depth_to_obstacles(depth_map: np.ndarray,
                       fx: float, fy: float,
                       cx: float, cy: float,
                       threshold_m: float = 10.0,
                       min_cluster_size: int = 50) -> List[List[float]]:
    """
    从深度图提取障碍物列表 (用于 APF)。

    简单的深度阈值 + 连通域聚类。

    Args:
        depth_map: (H, W) 深度图 (相对值 0~1)
        fx, fy, cx, cy: 相机内参
        threshold_m: 低于此距离的像素视为障碍物
        min_cluster_size: 最小聚类像素数

    Returns:
        obstacles: [[x, y, z, radius, vx, vy, vz], ...]
    """
    h, w = depth_map.shape

    # 深度归一化为米 (简化: 假定深度图 0-1 映射到 0-50m)
    depth_meters = depth_map * 50.0 / (depth_map.max() + 1e-6)

    # 障碍物掩码
    obstacle_mask = (depth_meters > 0.1) & (depth_meters < threshold_m)

    if not obstacle_mask.any():
        return []

    # 连通域分析
    from scipy import ndimage
    labeled, num_features = ndimage.label(obstacle_mask)

    obstacles = []
    for label_id in range(1, num_features + 1):
        region = labeled == label_id
        if region.sum() < min_cluster_size:
            continue

        # 计算区域中心 (在相机坐标系中的3D位置)
        ys, xs = np.where(region)
        z_mean = depth_meters[region].mean()
        x_mean = (xs.mean() - cx) * z_mean / fx
        y_mean = (ys.mean() - cy) * z_mean / fy

        # 估算半径 (投影)
        radius = np.sqrt(region.sum() / np.pi) * z_mean / fx

        obstacles.append([
            float(x_mean), float(y_mean), float(z_mean),
            float(radius),
            0.0, 0.0, 0.0  # 速度未知
        ])

    return obstacles
