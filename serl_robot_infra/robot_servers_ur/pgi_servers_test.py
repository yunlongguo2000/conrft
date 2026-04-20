# import rospy
# from gripper_modbus.srv import Gripper, GripperRequest, GripperResponse
from robot_servers.gripper_server import GripperServer
from pyDHgripper import PGE
import time
import types

def in_range(val, 
             val_min, 
             val_max):
    '''Check if the value is in the range.
    
    Args:
        val: The value to be checked.
        val_min: The minimum value.
        val_max: The maximum value.
        
    Raises:
        RuntimeError: If the value is out of range.
    '''

    if not val_min <= val <= val_max:
        raise RuntimeError('!!! VALUE IS OUT OF RANGE !!!')
    
def set_pos(self, 
            val, 
            blocking=True):
    '''Set the position of the gripper.
    
    Args:
        val: The value to be set.
        blocking: Blocking mode.
        
    Returns:
        None
    '''
    in_range(val, 
                val_min=0, 
                val_max=1000)
    self.write_uart(modbus_high_addr=0x01, 
                    modbus_low_addr=0x03, 
                    val=val)

    if blocking:
        while True:
            if self.read_state() == 1 or self.read_state() == 2:
                break
            time.sleep(0.01)

class LeftRobotiqGripperServer(GripperServer):
    def __init__(self):
        super().__init__()
        # rospy.init_node("ur_control_api")

        # rospy.wait_for_service("/LPGI_Gripper_ModbusControl")
        # self.left_pgi_client = rospy.ServiceProxy("/LPGI_Gripper_ModbusControl", Gripper)

        # self = GripperRequest()
        self.gripper = PGE(port='/dev/ur5e_left_gripper')

        self.parallel_force = 70
        self.parallel_velocity = 60
        self.rotate_force = 20
        self.rotate_velocity = 70
        self.abs_angle = 99999999
        self.rel_angle = 0
        self.position = 500
        self.stop_flag = 0
        self.get_gripose = 1
        self.gripper.set_pos = types.MethodType(set_pos, self.gripper)
        # self.gripper.init_feedback()
        self.gripper.set_force(self.parallel_force)
        self.gripper.set_vel(self.parallel_velocity)

        # while not rospy.is_shutdown():
        #     try:
        #         # 左夹爪控制
        #         self.position = int(input("left pgi position: "))
        #         RGIC_handle(self.left_pgi_client, self)
        #     except ValueError:
        #         rospy.logwarn("请输入有效整数!")
        #     except KeyboardInterrupt:
        #         rospy.loginfo("程序终止")
        #     break


    def move(self):
        # RGIC_handle(self.left_pgi_client, self)
        pass

    def open(self):
        self.position = 1000
        self.gripper.set_pos(val=self.position, blocking=True)

    def open_forced(self):
        self.position = 1000
        self.gripper.set_pos(val=self.position, blocking=False)

    def close(self):
        self.position = 0 
        self.gripper.set_pos(val=self.position, blocking=True)

    def close_slow(self):
        self.parallel_velocity = 20
        self.position = 0
        self.gripper.set_vel(self.parallel_velocity)
        self.gripper.set_pos(val=self.position, blocking=False)
        self.parallel_velocity = 50

    def _update_gripper(self, msg):
        """internal callback to get the latest gripper position."""
        self.open()
        self.close()
        self.position = self.gripper.read_pos()

    def get_gripose(self):
        self.position = self.gripper.read_pos()
        

    def reset_gripper(self):
        self.open()
        # self.close()
        # self.open()

class RightRobotiqGripperServer(GripperServer):
    def __init__(self):
        super().__init__()
        # rospy.init_node("ur_control_api")

        # rospy.wait_for_service("/LPGI_Gripper_ModbusControl")
        # self.left_pgi_client = rospy.ServiceProxy("/LPGI_Gripper_ModbusControl", Gripper)

        # self = GripperRequest()
        self.gripper = PGE(port='/dev/ttyUSB0')

        self.parallel_force = 20
        self.parallel_velocity = 50
        self.rotate_force = 20
        self.rotate_velocity = 50
        self.abs_angle = 99999999
        self.rel_angle = 0
        self.position = 500
        self.stop_flag = 0
        self.get_gripose = 1

        self.gripper.init_feedback()
        self.gripper.set_force(self.parallel_force)
        self.gripper.set_vel(self.parallel_velocity)

        # while not rospy.is_shutdown():
        #     try:
        #         # 左夹爪控制
        #         self.position = int(input("left pgi position: "))
        #         RGIC_handle(self.left_pgi_client, self)
        #     except ValueError:
        #         rospy.logwarn("请输入有效整数!")
        #     except KeyboardInterrupt:
        #         rospy.loginfo("程序终止")
        #     break


    def move(self):
        # RGIC_handle(self.left_pgi_client, self)
        pass

    def open(self):
        self.position = 1000
        self.gripper.set_pos(val=self.position, blocking=False)

    def close(self):
        self.position = 0 
        self.gripper.set_pos(val=self.position, blocking=False)

    def close_slow(self):
        self.parallel_velocity = 20
        self.position = 0
        self.gripper.set_vel(self.parallel_velocity)
        self.gripper.set_pos(val=self.position, blocking=False)
        self.parallel_velocity = 50

    def _update_gripper(self, msg):
        """internal callback to get the latest gripper position."""
        self.open()
        self.close()
        self.position = self.gripper.read_pos()

    def get_gripose(self):
        self.position = self.gripper.read_pos()
        

    def reset_gripper(self):
        self.open()
        self.close()
        self.open()



        

        
