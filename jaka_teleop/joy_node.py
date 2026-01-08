#!/usr/bin/env python3
# gamepad_control_node.py
# 作用：通过手柄控制 JAKA 机械臂移动 (伺服模式)

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from jaka_msgs.srv import ServoMove, ServoMoveEnable
import time

class GamepadControlNode(Node):
    def __init__(self):
        super().__init__("gamepad_control_node")

        # --- 参数配置 ---
        # 线性速度缩放 (mm): 摇杆推到底时，每次发送的移动增量
        self.declare_parameter("linear_scale", 5.0) 
        # 旋转速度缩放 (rad): 
        self.declare_parameter("angular_scale", 0.05) 
        
        self.linear_scale = self.get_parameter("linear_scale").value
        self.angular_scale = self.get_parameter("angular_scale").value

        # --- 服务客户端 ---
        self.servo_enable_client = self.create_client(ServoMoveEnable, '/jaka_driver/servo_move_enable')
        self.servo_move_client = self.create_client(ServoMove, '/jaka_driver/servo_p')

        # 等待服务上线
        while not self.servo_enable_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('等待 /jaka_driver 服务上线...')

        # 激活伺服模式
        self.enable_servo_mode()

        # --- 订阅手柄 ---
        # 注意：你需要先运行 ros2 run joy joy_node 来发布 /joy
        self.joy_sub = self.create_subscription(Joy, '/joy', self.joy_callback, 10)
        
        # 预分配请求对象
        self.move_req = ServoMove.Request()
        
        self.get_logger().info("🎮 手柄控制节点已启动！请按住 '使能键' 并推摇杆。")

    def enable_servo_mode(self):
        """发送激活伺服模式的指令"""
        req = ServoMoveEnable.Request()
        req.enable = True
        future = self.servo_enable_client.call_async(req)
        # 简单的非阻塞等待，实际项目中可以更严谨处理
        self.get_logger().info("正在激活 JAKA 伺服模式...")

    def joy_callback(self, msg: Joy):
        """
        处理手柄输入
        映射逻辑 (基于常见 Xbox/罗技手柄):
        - 左摇杆 (axes 0, 1): X / Y 平移
        - 右摇杆 (axes 3, 4): Yaw / Z 平移 (视习惯而定)
        - 按钮 (buttons 5): "死人开关" (Deadman switch)，按住才允许移动，防止误触
        """
        
        # --- 安全检查 ---
        # 假设 buttons[5] 是 RB 或 R1 键，必须按住才能动。
        # 如果你的手柄映射不同，请修改这个索引，或者去掉这个 if 判断。
        deadman_pressed = msg.buttons[5] if len(msg.buttons) > 5 else True
        if not deadman_pressed:
            return

        # --- 摇杆映射 ---
        # 注意：msg.axes 索引取决于具体手柄驱动 (ros2 run joy joy_node)
        # 通常: 0=左X, 1=左Y, 3=右X, 4=右Y
        
        # 计算位置增量 (mm)
        # 负号可能需要根据实际方向调整
        delta_x = msg.axes[1] * self.linear_scale  # 左摇杆前后 -> X
        delta_y = msg.axes[0] * self.linear_scale  # 左摇杆左右 -> Y
        delta_z = msg.axes[4] * self.linear_scale  # 右摇杆上下 -> Z (或者用扳机键控制Z)

        # 计算姿态增量 (rad)
        delta_roll = 0.0
        delta_pitch = 0.0
        delta_yaw = msg.axes[3] * self.angular_scale # 右摇杆左右 -> Yaw

        # 设置死区，防止漂移
        if abs(delta_x) < 0.1 and abs(delta_y) < 0.1 and abs(delta_z) < 0.1 and abs(delta_yaw) < 0.01:
            return

        # --- 发送指令 ---
        # JAKA 协议: pose = [x, y, z, roll, pitch, yaw] (增量模式下单位通常是 mm 和 rad)
        self.move_req.pose = [
            float(delta_x), 
            float(delta_y), 
            float(delta_z), 
            float(delta_roll), 
            float(delta_pitch), 
            float(delta_yaw)
        ]
        
        # 异步调用服务，让机器人动起来
        self.servo_move_client.call_async(self.move_req)

def main(args=None):
    rclpy.init(args=args)
    node = GamepadControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()