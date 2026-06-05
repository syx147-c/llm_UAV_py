"""
势场法避障 ROS2 节点

订阅深度图 → 提取障碍物 → APF 计算 → 发布速度修正确指令
"""
import numpy as np

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from geometry_msgs.msg import Twist, PoseStamped
    from cv_bridge import CvBridge
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False


if ROS2_AVAILABLE:
    class APFPlannerNode(Node):
        """势场法避障 ROS2 节点"""

        def __init__(self):
            super().__init__('apf_planner')

            # 参数
            self.declare_parameter('k_att', 1.0)
            self.declare_parameter('k_rep', 100.0)
            self.declare_parameter('d0_m', 5.0)
            self.declare_parameter('max_speed', 15.0)
            self.declare_parameter('update_hz', 50.0)

            from .potential_field import PotentialFieldPlanner
            self.planner = PotentialFieldPlanner(
                k_att=self.get_parameter('k_att').value,
                k_rep=self.get_parameter('k_rep').value,
                d0_m=self.get_parameter('d0_m').value,
            )
            self.max_speed = self.get_parameter('max_speed').value

            # 内参 (默认, 可从 camera_info 更新)
            self.fx = self.fy = 554.25  # 80deg HFOV @ 640px
            self.cx = 320.0
            self.cy = 240.0

            self.bridge = CvBridge()

            # 订阅深度图 + 目标航点
            self.depth_sub = self.create_subscription(
                Image, '/perception/depth_map', self.depth_callback, 10)
            self.goal_sub = self.create_subscription(
                PoseStamped, '/planner/goal', self.goal_callback, 10)

            # 发布避障速度修正
            self.vel_pub = self.create_publisher(
                Twist, '/planner/avoidance_velocity', 10)

            self.current_goal = np.array([0.0, 0.0, -10.0])  # 默认目标
            self.current_pos = np.zeros(3)

            timer_period = 1.0 / self.get_parameter('update_hz').value
            self.timer = self.create_timer(timer_period, self.planning_loop)

            self.latest_depth = None
            self.get_logger().info('APF Planner ready')

        def depth_callback(self, msg):
            try:
                self.latest_depth = self.bridge.imgmsg_to_cv2(msg, '32FC1')
            except Exception:
                pass

        def goal_callback(self, msg):
            self.current_goal = np.array([
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ])

        def planning_loop(self):
            if self.latest_depth is None:
                return

            # 从深度图提取障碍物
            from .potential_field import depth_to_obstacles
            obstacles = depth_to_obstacles(
                self.latest_depth, self.fx, self.fy, self.cx, self.cy
            )

            # APF 计算
            vel_cmd, info = self.planner.compute_velocity(
                self.current_pos, self.current_goal, obstacles, self.max_speed
            )

            # 发布速度修正
            twist = Twist()
            twist.linear.x = vel_cmd[0]
            twist.linear.y = vel_cmd[1]
            twist.linear.z = vel_cmd[2]
            self.vel_pub.publish(twist)


def main(args=None):
    if not ROS2_AVAILABLE:
        print("ROS2 not available")
        return
    rclpy.init(args=args)
    node = APFPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
