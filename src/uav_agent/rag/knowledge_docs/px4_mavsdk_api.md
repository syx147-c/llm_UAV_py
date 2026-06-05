# PX4 MAVSDK Action API Reference

## mavsdk.action.arm()
- 功能: 解锁无人机
- 参数: 无
- 返回: 成功/失败 + 错误码
- 前置: 飞控上电, 传感器校准完成

## mavsdk.action.takeoff()
- 功能: 无人机起飞到指定高度
- 参数: altitude_m (float, 2.0-120.0)
- 返回: 成功/失败 + 错误码
- 前置: 已解锁 (armed), 模式为 Offboard 或 Takeoff
- 飞控实际指令: MAV_CMD_NAV_TAKEOFF

## mavsdk.action.land()
- 功能: 降落到当前位置正下方
- 参数: 无
- 飞控实际指令: MAV_CMD_NAV_LAND
- ⚠ 降落后无人机自动 disarm，不可直接再次起飞，需重新 arm

## mavsdk.action.goto_location()
- 功能: 飞往指定 GPS 航点
- 参数: latitude_deg (float), longitude_deg (float), altitude_m (float), groundspeed_m_s (float)
- 飞控实际指令: MAV_CMD_NAV_WAYPOINT

## mavsdk.action.return_to_launch()
- 功能: 返航到起飞点并降落
- 参数: 无
- 飞控实际指令: MAV_CMD_NAV_RETURN_TO_LAUNCH

## mavsdk.offboard.set_position_ned()
- 功能: 设置 NED 坐标系的期望位置
- 参数: PositionNedYaw(north_m, east_m, down_m, yaw_deg)
- 注意: down 为正值 (NED 坐标系中 z 轴向下)

## mavsdk.offboard.set_velocity_ned()
- 功能: 设置 NED 坐标系的速度指令
- 参数: VelocityNedYaw(north_m_s, east_m_s, down_m_s, yaw_deg)

## mavsdk.offboard.start()
- 功能: 启动 offboard 模式
- 前置: 必须先调用 set_position_ned 或 set_velocity_ned

## mavsdk.action.kill()
- 功能: 紧急停桨 (⚠ 极其危险, 无人机会坠落)
- 参数: 无

## mavsdk.telemetry.position()
- 返回: Position(latitude_deg, longitude_deg, absolute_altitude_m, relative_altitude_m)

## mavsdk.telemetry.battery()
- 返回: Battery(remaining_percent, voltage_v)

## mavsdk.telemetry.flight_mode()
- 返回: FlightMode 枚举 (HOLD, OFFBOARD, TAKEOFF, LAND, RTL, MISSION 等)
