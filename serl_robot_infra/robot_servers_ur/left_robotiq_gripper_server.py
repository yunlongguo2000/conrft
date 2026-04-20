import subprocess
import rospy
from std_msgs.msg import String, Int32
# from robotiq_2f_gripper_control.msg import _Robotiq2FGripper_robot_output as outputMsg
# from robotiq_2f_gripper_control.msg import _Robotiq2FGripper_robot_input as inputMsg

from robot_servers.gripper_server import GripperServer
from absl import app

# import debugpy
# print("localhost start --------------------------------")
# debugpy.listen(("localhost",6016))
# debugpy.wait_for_client()

class LeftRobotiqGripperServer(GripperServer):
    def __init__(self):
        super().__init__()
        # rospy.init_node("ur_control_api", anonymous=True)
        rospy.Subscriber("/left_robot/gripper_state", Int32, self.left_gripper_callback)


        self.left_gripper_pos = 0.0
        self.left_is_ready = False
        self.default_speed = 0.8
        self.default_force = 0.8
        self.timeout = rospy.Duration(5.0)

        rospy.sleep(2)

    def left_gripper_callback(self, msg):
        self.left_gripper_pos = msg.data
        rospy.loginfo(f"夹爪位置：{self.left_gripper_pos}")
    

    def activate_gripper(self): 
        self.pub_leftpgigripper = rospy.Publisher('leftpgigripper', String, queue_size=1)
        left_gripper_msg = String( data="start")
        self.pub_leftpgigripper.publish(left_gripper_msg)

    def reset_gripper(self):
        self._move(
            position = 0.0,
            speed = 50,
            force = 100
        )
        rospy.loginfo("夹爪复位指令已发送")


    def open(self):
        self._move(
            position = 0.0,
            speed = 50,
            force = 100
        )
        

    def close(self):
        self._move(
            position = 1.0,
            speed = 50,
            force = 100
        )
        
    def close_slow(self):
        self._move(
            position = 1.0,
            speed = 20,
            force = 100
        )

    def _move(self, position, speed=50, force=100):
        cmd = { }
        cmd["position"] = max(0.0, min(1.0, position))
        cmd["speed"] = speed or self.default_speed
        cmd["force"] = force or self.default_force
        self.controlleftgripper( cmd )



    def controlleftgripper(self, cmd): 
        self.pub = rospy.Publisher('controlleftgri', String, queue_size=1)
        impedance_model = String(cmd)
        self.pub.publish(impedance_model)


class RightRobotiqGripperServer(GripperServer):
    def __init__(self):
        super().__init__()
        # rospy.init_node("ur_control_api", anonymous=True)
        rospy.Subscriber("/right_robot/gripper_state", Int32, self.right_gripper_callback)


        self.right_gripper_pos = 0.0
        self.right_is_ready = False
        self.default_speed = 0.8
        self.default_force = 0.8
        self.timeout = rospy.Duration(5.0)

        rospy.sleep(2)

    def right_gripper_callback(self, msg):
        self.right_gripper_pos = msg.data
        rospy.loginfo(f"夹爪位置：{self.right_gripper_pos}")

    def activate_gripper(self): 
        self.pub_rightpgigripper = rospy.Publisher('rightpgigripper', String, queue_size=1)
        right_gripper_msg = String( data="start")
        self.pub_rightpgigripper.publish(right_gripper_msg)

    def reset_gripper(self):
        self.move(
            position = 0.0,
            speed = 50,
            force = 100
        )
        rospy.loginfo("夹爪复位指令已发送")


    def open(self):
        self.move(
            position = 0.0,
            speed = 50,
            force = 100
        )
        

    def close(self):
        self.move(
            position = 1.0,
            speed = 50,
            force = 100
        )
        
    def close_slow(self):
        self.move(
            position = 1.0,
            speed = 20,
            force = 80
        )

    def move(self, position, speed=50, force=100):
        cmd = { }
        cmd["position"] = max(0.0, min(1.0, position))
        cmd["speed"] = speed or self.default_speed
        cmd["force"] = force or self.default_force
        self.controlrightgripper( cmd )


    def controlrightgripper(self, cmd): 
        self.pub = rospy.Publisher('controlrightgri', String, queue_size=1)
        impedance_model = String(cmd)
        self.pub.publish(impedance_model)

def main(_):
    gripper = LeftRobotiqGripperServer()
    gripper.activate_gripper
    gripper.move(position= 1000)


if __name__ == "__main__":
    app.run(main)