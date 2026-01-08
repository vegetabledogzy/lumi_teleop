#!/usr/bin/env python3
# servo_control_node.py
# 作用：订阅 Oculus transform 并控制机器人末端增量运动，支持比例缩放与 Reset 模式

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool
from rcl_interfaces.msg import ParameterEvent
from jaka_msgs.srv import ServoMove, ServoMoveEnable
import json
import numpy as np
import math
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import Joy
class JakaServoClientAsync(Node):

    def __init__(self):
        super().__init__('jaka_servo_p_clientpy')
        ## 创建客户端：用于使能伺服模式
        self.servo_move_enable_client  = self.create_client(ServoMoveEnable, '/jaka_driver/servo_move_enable')
        # 创建客户端：用于发送伺服运动指令（增量移动）
        self.servo_p_client = self.create_client(ServoMove, '/jaka_driver/servo_p')
        # 等待服务上线，防止启动时服务未准备好导致报错
        # while not self.servo_move_enable_client.wait_for_service(timeout_sec=5.0):
        #     self.get_logger().info('service not available, waiting again...')
        # 预先创建一个请求对象，避免每次循环都重复创建
        self.req = ServoMove.Request()

    def enable_servo_mode(self):
        """发送请求以开启机械臂的伺服控制模式"""
        enable_request = ServoMoveEnable.Request()
        enable_request.enable = True
        return self.servo_move_enable_client.call_async(enable_request)

    def send_request(self,pose_delta):# pose_delta[]
        """
        发送运动指令
        pose_delta: [x, y, z, roll, pitch, yaw] 的增量列表
        """
        self.req.pose = pose_delta
        return self.servo_p_client.call_async(self.req)

class ServoControlNode(Node):
    def __init__(self):
        super().__init__("servo_control_node")

        # 参数设置
        # self.declare_parameter("control_scale", 1.0)
        self.scale = 0.01
        # self.subscription = self.create_subscription(
        #     String, "/oculus/transforms", self.transform_callback, 10
        # )
        # self.subscription = self.create_subscription(
        #     String, "/oculus/transforms", self.transform_callback, 10
        # )
        self.joy_sub = self.create_subscription(Joy, '/joy', self.joy_callback, 10)
        
        # Reset 模式控制
        self.reset_mode = False
        self.prev_matrix = None
        self.prev_robot_matrix = None
        self.init_robot_matrix = None  # 初始为单位矩阵
        

        # 创建伺服控制客户端
        self.servo_client = JakaServoClientAsync()
        # future = self.servo_client.enable_servo_mode()
        # rclpy.spin_until_future_complete(self.servo_client, future)
        # response = future.result()
        # self.servo_client.get_logger().info(f'Full Response Object: {response}')
        # self.servo_client.get_logger().info('fdsdfdfsfsdfsdfsdfsdfsrfe')
        # self.servo_client.get_logger().info('servo mode enable %s' % (response.message))



    def get_robot_matrix(self, msg: TwistStamped):
        """
        获取当前机器人末端的 4x4 齐次变换矩阵（由 tool_position_callback 更新）
        返回: np.ndarray (4x4)
        """
        if self.init_robot_matrix is not None:
            return self.init_robot_matrix

        self.current_tool_pose = msg
        if self.current_tool_pose is None:
            self.get_logger().warn("尚未接收到机器人末端位姿数据")
            return None

        # # 提取位置 (单位: m)
        # px = self.current_toolreset_callback_pose.twist.linear.x
        # py = self.current_tool_pose.twist.linear.y
        # pz = self.current_tool_pose.twist.linear.z

        # 提取姿态角度 (单位: 度 → 弧度)
        rx = math.radians(self.current_tool_pose.twist.angular.x)
        ry = math.radians(self.current_tool_pose.twist.angular.y)
        rz = math.radians(self.current_tool_pose.twist.angular.z)

        # 构建旋转矩阵（按 xyz 顺序）
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)

        Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])

        R = Rz @ Ry @ Rx  # Rxyz

        # 构建齐次变换矩阵 T
        # T = np.eye(4)
        # T[:3, :3] = R
        # T[:3, 3] = [px, py, pz]
        self.init_robot_matrix = R
        return R


    def reset_callback(self, msg):
        # self.get_logger().info("reset_callback called")
        if self.reset_mode == msg.data:
            return
        # self.get_logger().info(f"reset_callback: reset_mode = {self.reset_mode} -> {msg.data}")
        self.reset_mode = msg.data
        # self.get_logger().info(f"reset_mode: {self.reset_mode}")
        if self.reset_mode:
            self.prev_matrix = None
            self.init_robot_matrix = None
            self.prev_robot_matrix = None
            self.get_logger().info("🛑 进入 Reset 模式，暂停运动控制")
        else:
            self.get_logger().info("✅ 退出 Reset 模式")
            # 重新使能伺服模式
            future = self.servo_client.enable_servo_mode()
            rclpy.spin_until_future_complete(self.servo_client, future)
            response = future.result()

            self.servo_client.get_logger().info('servo mode enable %s' % (response.message))

    def transform_callback(self, msg):
        # self.get_logger().info(f"reset_mode: {self.reset_mode} in transform_callback")
        if self.reset_mode:
            return
        
        try:
            transforms = json.loads(msg.data)
            # print(transforms)
            matrix = np.array(transforms["r"]).reshape(4, 4)
        except Exception as e:
            self.get_logger().warn(f"Transform 解析错误: {e}")
            return
        # print(self.prev_matrix, self.prev_robot_matrix)
        if self.prev_matrix is None or self.prev_robot_matrix is None:
            self.prev_matrix = matrix
            self.prev_robot_matrix = self.init_robot_matrix
            return

        # 计算位置增量（VR -> JAKA 坐标变换）
        delta = self.compute_pose_delta(self.prev_matrix, matrix)
        
        scaled_delta = [x * self.scale for x in delta]

        future = self.servo_client.send_request(scaled_delta)
        rclpy.spin_until_future_complete(self.servo_client, future)

        # 更新历史
        self.prev_matrix = matrix
    def joy_callback(self, msg: Joy):
        
        # 读取原始值
        raw_x = msg.axes[1]  # 左摇杆前后 -> 机器人 X
        raw_y = msg.axes[0]  # 左摇杆左右 -> 机器人 Y
        raw_z = msg.axes[4]  # 右摇杆上下 -> 机器人 Z
        raw_yaw = msg.axes[3] # 右摇杆左右 -> 机器人 Yaw (旋转)

        # 设置死区 (防止手柄漂移导致机器人轻微抖动)
        if abs(raw_x) < 0.1: raw_x = 0.0
        if abs(raw_y) < 0.1: raw_y = 0.0
        if abs(raw_z) < 0.1: raw_z = 0.0
        if abs(raw_yaw) < 0.1: raw_yaw = 0.0

        # 如果所有输入都是0，直接返回，不发送指令（避免占用带宽）
        if raw_x == 0 and raw_y == 0 and raw_z == 0 and raw_yaw == 0:
            return

        # --- 3. 生成 scaled_delta ---
        # 这里的 scaled_delta 结构必须和你 VR 代码里的一致
        # 通常结构是: [x, y, z, roll, pitch, yaw]
        
        dx = raw_x * self.scale
        dy = raw_y * self.scale
        dz = raw_z * self.scale
        d_roll = 0.0
        d_pitch = 0.0
        d_yaw = raw_yaw * self.scale

        scaled_delta = [dx, dy, dz, d_roll, d_pitch, d_yaw]

        # --- 4. 发送请求 ---
        # 复用你原有的发送逻辑
        # 注意：这里最好用 call_async，不要在回调里用 spin_until_future_complete，
        # 否则容易造成死锁（除非你使用了 MultiThreadedExecutor）
        
        self.get_logger().info(f"Joy Command: {scaled_delta}")
        # 假设你的 servo_client.send_request 是非阻塞的，或者你确定这样写没问题
        # 如果你的 send_request 里有 spin，建议改成下面这种异步调用：
        # self.servo_client_handle.call_async(req) 
        
        # 这里暂时沿用你的风格：
        # (但在回调函数里慎用 spin，可能会报错 "Node is already spinning")
        future=self.servo_client.send_request(scaled_delta)
        rclpy.spin_until_future_complete(self.servo_client, future)
    

def main(args=None):
    rclpy.init(args=args)
    node = ServoControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()