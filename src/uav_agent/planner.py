"""
Quadcopter Trajectory Planner — Minimum Snap + Time-Optimal Hybrid

References:
  - Mellinger & Kumar, "Minimum snap trajectory generation and control for quadrotors", ICRA 2011
  - Richter et al., "Polynomial Trajectory Planning for Aggressive Quadrotor Flight", IJRR 2016

For 1D altitude control, minimize the integral of squared snap (4th derivative of position).
Boundary: pos_start, pos_end, vel=0, accel=0, jerk=0 at both endpoints.
"""
import numpy as np


def minimum_snap_position(t: float, p0: float, p1: float, T: float) -> float:
    """
    计算 t 时刻的期望位置 (最小 snap 轨迹)。

    7th-order polynomial: p(t) = c0 + c1*t + ... + c7*t^7
    Boundary conditions (1D altitude):
      p(0)=p0, p'(0)=0, p''(0)=0, p'''(0)=0
      p(T)=p1, p'(T)=0, p''(T)=0, p'''(T)=0

    Returns position at time t ∈ [0, T].
    """
    if t <= 0:
        return p0
    if t >= T:
        return p1
    tau = t / T
    # Closed-form solution for 7th-order min-snap rest-to-rest trajectory:
    # p(tau) = p0 + (p1-p0) * (35*tau^4 - 84*tau^5 + 70*tau^6 - 20*tau^7)
    dp = p1 - p0
    poly = 35 * tau**4 - 84 * tau**5 + 70 * tau**6 - 20 * tau**7
    return p0 + dp * poly


def minimum_snap_velocity(t: float, p0: float, p1: float, T: float) -> float:
    """t 时刻的期望速度 (导数)"""
    if t <= 0 or t >= T:
        return 0.0
    tau = t / T
    dp = p1 - p0
    # d/dt[poly] * dt/dtau * dtau/dt
    dpoly = 140 * tau**3 - 420 * tau**4 + 420 * tau**5 - 140 * tau**6
    return dp * dpoly / T


def minimum_snap_trajectory(z0: float, z_target: float, T: float, dt: float = 0.1):
    """
    生成最小 snap 高度轨迹。

    Args:
        z0: 起始高度 (m, NED z, 正值向下)
        z_target: 目标高度 (m, NED z)
        T: 总时间 (s)
        dt: 采样间隔 (s)

    Returns:
        [(t, pos, vel), ...] NED坐标系的轨迹点
    """
    n = int(T / dt) + 1
    traj = []
    for i in range(n):
        t = i * dt
        pos = minimum_snap_position(t, z0, z_target, T)
        vel = minimum_snap_velocity(t, z0, z_target, T)
        traj.append((t, pos, vel))
    return traj


def compute_flight_time(distance_m: float, v_max: float = 8.0, a_max: float = 4.0) -> float:
    """
    计算时间最优飞行时间 (梯形速度剖面)。

    加速时间 ta = v_max / a_max
    如果距离足够长达到最大速度: T = 2*ta + (dist - dist_accel) / v_max
    否则三角形剖面: T = 2 * sqrt(dist / a_max)

    Returns:
        Total flight time in seconds, minimum 1.5s.
    """
    dist = abs(distance_m)
    accel_dist = v_max**2 / a_max  # 加速到最大速度所需的距离
    if dist >= 2 * accel_dist:
        # 梯形: 加速 + 巡航 + 减速
        cruise_time = (dist - 2 * accel_dist) / v_max
        T = 2 * v_max / a_max + cruise_time
    else:
        # 三角形: 加速到中途 → 立即减速
        T = 2 * np.sqrt(dist / a_max)
    return max(T, 1.5)
