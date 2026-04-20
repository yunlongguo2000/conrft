import rospy
from gripper_modbus.srv import Gripper, GripperRequest, GripperResponse
from robot_servers.gripper_server import GripperServer

def RGIC_handle(client, req):
    try:
        resp = client(req)
        # print(resp.gri_position)
        if resp.flag:
            # rospy.loginfo("夹爪控制成功！")
            return resp.gri_position
        else:
            rospy.logerr("夹爪控制失败！")
            return False
    except rospy.ServiceException as e:
        # rospy.logerr(f"服务调用失败: {e}")
        return False

    

class LeftRobotiqGripperServer(GripperServer):
    def __init__(self):
        super().__init__()
        # rospy.init_node("ur_control_api")

        rospy.wait_for_service("/LPGI_Gripper_ModbusControl")
        self.left_pgi_client = rospy.ServiceProxy("/LPGI_Gripper_ModbusControl", Gripper)

        self.req = GripperRequest()
        self.req.parallel_force = 100
        self.req.parallel_velocity = 50
        self.req.rotate_force = 20
        self.req.rotate_velocity = 50
        self.req.abs_angle = 99999999
        self.req.rel_angle = 0
        self.req.position = 500
        self.req.stop_flag = 0
        self.req.get_gripose = 1

        # while not rospy.is_shutdown():
        #     try:
        #         # 左夹爪控制
        #         self.req.position = int(input("left pgi position: "))
        #         RGIC_handle(self.left_pgi_client, self.req)
        #     except ValueError:
        #         rospy.logwarn("请输入有效整数!")
        #     except KeyboardInterrupt:
        #         rospy.loginfo("程序终止")
        #     break


    def move(self):
        RGIC_handle(self.left_pgi_client, self.req)

    def open(self):
        self.req.position = 1000
        RGIC_handle(self.left_pgi_client, self.req)

    def close(self):
        self.req.position = 0 
        RGIC_handle(self.left_pgi_client, self.req)

    def close_slow(self):
        self.req.parallel_velocity = 20
        self.req.position = 0
        RGIC_handle(self.left_pgi_client, self.req)
        self.req.parallel_velocity = 50

    def _update_gripper(self, msg):
        """internal callback to get the latest gripper position."""
        self.open()
        self.close()
        self.position = RGIC_handle(self.left_pgi_client, self.req)

    def get_gripose(self):
        self.position = RGIC_handle(self.left_pgi_client, self.req)
        

    def reset_gripper(self):
        self.open()
        self.close()
        self.open()

class RightRobotiqGripperServer(GripperServer):
    def __init__(self):
        super().__init__()
        # rospy.init_node("PGI_modbus_right")

        rospy.wait_for_service("/RPGI_Gripper_ModbusControl")
        self.right_pgi_client = rospy.ServiceProxy("/RPGI_Gripper_ModbusControl", Gripper)

        self.req = GripperRequest()
        self.req.parallel_force = 100
        self.req.parallel_velocity = 50
        self.req.rotate_force = 20
        self.req.rotate_velocity = 50
        self.req.abs_angle = 99999999
        self.req.rel_angle = 0
        self.req.position = 500
        self.req.stop_flag = 0
        self.req.get_gripose = 1

        # while not rospy.is_shutdown():
        #     try:
        #         # 左夹爪控制
        #         self.req.position = int(input("left pgi position: "))
        #         RGIC_handle(self.left_pgi_client, self.req)
        #     except ValueError:
        #         rospy.logwarn("请输入有效整数!")
        #     except KeyboardInterrupt:
        #         rospy.loginfo("程序终止")
        #     break


    def move(self):
        # self.req.position = position
        RGIC_handle(self.right_pgi_client, self.req)

    def open(self):
        self.req.position = 1000 
        RGIC_handle(self.right_pgi_client, self.req)

    def close(self):
        self.req.position = 0 
        RGIC_handle(self.right_pgi_client, self.req)

    def close_slow(self):
        self.req.parallel_velocity = 20
        self.req.position = 0
        RGIC_handle(self.right_pgi_client, self.req)
        self.req.parallel_velocity = 50

    def _update_gripper(self, msg):
        """internal callback to get the latest gripper position."""
        self.open()
        self.close()
        self.position = RGIC_handle(self.right_pgi_client, self.req)

    def get_gripose(self):
        self.position = RGIC_handle(self.right_pgi_client, self.req)
        

    def reset_gripper(self):
        self.open()
        self.close()
        self.open()



        

        
