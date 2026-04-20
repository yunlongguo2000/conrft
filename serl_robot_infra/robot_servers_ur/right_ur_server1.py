from rtde_control import RTDEControlInterface as RTDEControl
from rtde_receive import RTDEReceiveInterface as RTDEReceive
import numpy as np
from scipy.spatial.transform import Rotation as R
from ur_env.utils.rotations import rotvec_2_quat, quat_2_rotvec, pose2rotvec, pose2quat
from flask import Flask, request, jsonify
from absl import app, flags
from threading import Thread, Lock, Event
import time
import logging
from roboticstoolbox import DHRobot, RevoluteDH
from robot_servers.pgi_servers import RightRobotiqGripperServer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FLAGS = flags.FLAGS

class URRightConfig:
    TASK_FRAME = [0, 0, 0, 0, 0, 0]
    SELECTION_VECTOR = [1, 1, 1, 1, 1, 1]
    FORCE_TYPE = 2
    LIMITS = [2, 2, 2, 2, 2, 2]
    KD = 800
    KP = 6000
    ERROR_DELTA: float = 0.3

class URRightController():
    def __init__(
            self,
            robot_ip,
            config,
            rtde_frequency = 100.0 ,
            rt_receive_priority = 90 , 
            rt_control_priority = 85 , 
            flags = RTDEControl.FLAG_VERBOSE | RTDEControl.FLAG_UPLOAD_SCRIPT , 
            ur_cap_port = 50006 ,
    ):
        self.robot_ip = robot_ip
        self.rtde_frequency = rtde_frequency
        self._stop_event = Event()

        self.rt_receive_priority = rt_receive_priority
        self.rt_control_priority = rt_control_priority
        self.flags = flags
        self.ur_cap_port = ur_cap_port
        self.task_frame = config.TASK_FRAME
        self.selection_vector = config.SELECTION_VECTOR
        self.force_type = config.FORCE_TYPE
        self.limits = config.LIMITS
        self.kd = config.KD
        self.kp = config.KP
        self.delta = config.ERROR_DELTA
        self.curr_force_lowpass = np.zeros((6,), dtype=np.float32)

        self.curr_pose = np.zeros(7)
        self.curr_basedpose = np.zeros(7)
        self.curr_vel = np.zeros(6)
        self.curr_q = np.zeros(6)
        self.curr_qd = np.zeros(6)
        self.curr_force = np.zeros(6)

        self.rtde_lock = Lock()
        self._state_lock = Lock()

        

        with self.rtde_lock:
            self.rtde_r = RTDEReceive(robot_ip, rtde_frequency, [], True, False, rt_receive_priority)
            self.rtde_c = RTDEControl(robot_ip, rtde_frequency, flags, ur_cap_port, rt_control_priority)

        # self.rtde_r = RTDEReceive(robot_ip, rtde_frequency, [], True, False, rt_receive_priority)
        # self.rtde_c = RTDEControl(robot_ip, rtde_frequency, flags, ur_cap_port, rt_control_priority)

        self.right_basepose = np.array([0.168603, -0.00669232, 0.64358, -0.650061, 0.662726, -0.250456, 0.274747])

        # self.left_rest_joint = [0.50893375873565674, -2.321287771264547, -1.0973150730133057, -3.0196005306639613, -0.5215800444232386, 0.5526276230812073]
        # self.right_rest_joint = [0.024808049201965332, -1.2480499309352417, 1.6131370703326624, -1.8983527622618617, -1.6673854033099573, 2.393519639968872]
        # self.target_pos = [0.62271371, -0.23217831,  0.38252941, -0.64567845,  0.67909116, -0.23945295, 0.25415904]
        # 水平安装
        # self.right_target_pos = [-0.33003774,  0.33195763,  0.41001629, -0.90760363, -0.41948008,  0.00756071, 0.01532811]
        # 倾斜安装
        self.right_target_pos = [ 0.1530396,  0.6082291,   0.37297644, -0.71335049, -0.69807536, -0.05510543,  0.0280225 ]

        update_right_thread = Thread(target=self._update_state_loop, daemon=True)
        update_right_thread.start()

        # 启动 RTDE 控制线程
        right_rtde_thread = Thread(target=self.run_right_rtde_control, daemon=True)
        # right_rtde_thread = Thread(target=run_right_rtde_control, args=(right_controller,), daemon=True)
        right_rtde_thread.start()
        # right_rtde_thread.start()
    

    
    def reset_joint(self):
        with self.rtde_lock:
            self.rtde_c.moveJ(self.rest_joint)

    def get_pos(self):
        with self.rtde_lock:
            self.curr_pose = pose2quat(self.rtde_r.getActualTCPPose())
            self.curr_basedpose = self.compose_poses(self.right_basepose, self.curr_pose)
        return(self.curr_basedpose)
    
    def get_vel(self):
        with self.rtde_lock:
            self.curr_vel = self.rtde_r.getActualTCPSpeed()
        return(self.curr_vel)
    
    def get_q(self):
        with self.rtde_lock:
            self.curr_q = self.rtde_r.getActualQ()
        return(self.curr_q)
    
    def get_qd(self):
        with self.rtde_lock:
            self.curr_qd = self.rtde_r.getActualQd()
        return(self.curr_qd)
    
    def get_force(self):
        with self.rtde_lock:
            self.curr_force = self.rtde_r.getActualTCPForce()
        return(self.curr_force)
    
    def compose_poses(self, Q1, Q2):
        # 提取位置和四元数
        pos1, quat1 = Q1[:3], Q1[3:]
        pos2, quat2 = Q2[:3], Q2[3:]
        
        # 计算旋转：Q_AC = Q2 * Q1（注意顺序！）
        rot1 = R.from_quat(quat1)
        rot2 = R.from_quat(quat2)
        rot_AC = rot1 * rot2  # 顺序：先 Q1，后 Q2
        quat_AC = rot_AC.as_quat()
        
        # 计算位置：pos_AC = pos1 + rot1.apply(pos2)
        pos_AC = pos1 + rot1.apply(pos2)
        
        return np.concatenate([pos_AC, quat_AC])
    
    
    def decompose_poses(self, Q_AC, Q1):
        # 提取 A→C 和 Q1 的位置和四元数
        pos_AC, quat_AC = Q_AC[:3], Q_AC[3:]
        pos1, quat1 = Q1[:3], Q1[3:]
        
        # 计算 Q2 的旋转：Q2 = Q_AC * Q1⁻¹
        rot_AC = R.from_quat(quat_AC)
        rot1 = R.from_quat(quat1)
        rot2 = rot1.inv() * rot_AC  
        quat2 = rot2.as_quat()
        
        # 计算 Q2 的位置：pos2 = rot1⁻¹.apply(pos_AC - pos1)
        pos2 = rot1.inv().apply(pos_AC - pos1)
        
        return np.concatenate([pos2, quat2])
    
    
    def _calculate_force(self, target_pos):
        # curr_pos = self.get_pos()
        # curr_vel = self.get_vel()

        # calc position for
        kp, kd = self.kp, self.kd
        diff_p = np.clip(np.array(target_pos[:3]) - np.array(self.curr_pose[:3]), a_min=-self.delta, a_max=self.delta)
        vel_delta = 2 * self.delta * self.rtde_frequency
        diff_d = np.clip(- np.array(self.curr_vel[:3]), a_min=-vel_delta, a_max=vel_delta)
        force_pos = kp * diff_p + kd * diff_d

        # calc torque
        rot_diff = R.from_quat(target_pos[3:]) * R.from_quat(self.curr_pose[3:]).inv()
        vel_rot_diff = R.from_rotvec(self.curr_vel[3:]).inv()
        torque = (rot_diff.as_rotvec() * 4000 + vel_rot_diff.as_rotvec() * 800)/self.rtde_frequency  # TODO make customizable

        # check for big downward tcp force and adapt accordingly
        # if self.curr_force[2] > 3.5 and force_pos[2] < 0.:
        #     self.curr_force_lowpass[:] = 0.1 * np.array(self.curr_force) + 0.9 * self.curr_force_lowpass[:]
        #     force_pos[2] = max((1.5 - self.curr_force_lowpass[2]), 0.) * force_pos[2] + min(self.curr_force_lowpass[2] - 0.5, 1.) * 20.

        return np.concatenate((force_pos, torque)) 

    def move(self, pose):
        pos = self.decompose_poses(pose, self.right_basepose)
        force = self._calculate_force(pos)
        with self.rtde_lock:
            # print(self.jacobian1())
            self.rtde_c.forceMode(self.task_frame,self.selection_vector,force,self.force_type,self.limits)
            time.sleep(0.2)
            # self.rtde_c.forceModeStop()
            # self.rtde_c.stopScript()
        # with self.rtde_lock:
        #         self.rtde_c.moveL(pos)
    
    def moveJ(self, joints):
        with self.rtde_lock:
            self.rtde_c.forceModeStop()
            self.rtde_c.moveJ(joints)

    def get_state(self):
        with self._state_lock:
            return{
                "pose": self.curr_basedpose.tolist().copy(),
                "vel": self.curr_vel.tolist().copy(),
                "q": self.curr_q.tolist().copy(),
                "dq": self.curr_qd.tolist().copy(),
                "force": self.curr_force[:3].tolist().copy(),
                "torque": self.curr_force[3:].tolist().copy()
            }
        
    def _update_state_loop(self):
        while not self._stop_event.is_set():
            try:
                with self.rtde_lock:
                    curr_pose_new = pose2quat(self.rtde_r.getActualTCPPose())
                    curr_basedpose_new = self.compose_poses(self.right_basepose, curr_pose_new)
                    curr_vel_new = self.rtde_r.getActualTCPSpeed()
                    curr_q_new = self.rtde_r.getActualQ()
                    curr_qd_new = self.rtde_r.getActualQd()
                    curr_force_new = self.rtde_r.getActualTCPForce()
                with self._state_lock:
                    self.curr_pose = curr_pose_new
                    self.curr_basedpose = curr_basedpose_new
                    self.curr_vel = curr_vel_new
                    self.curr_q = curr_q_new
                    self.curr_qd = curr_qd_new
                    self.curr_force = curr_force_new
                time.sleep(1.0 / self.rtde_frequency)

            except Exception as e:
                logger.error(f"状态更新失败:{e}")
                time.sleep(0.1)
    
    def jacobian1(self):
        # 从RTDE获取关节角度
        q_actual = self.curr_q  # 单位：弧度

        # 定义UR5的DH参数
        ur5 = DHRobot([
                        RevoluteDH(d=0.1625, a=0, alpha=np.pi/2),
                        RevoluteDH(d=0, a=-0.425, alpha=0),
                        RevoluteDH(d=0, a=-0.3922, alpha=0),
                        RevoluteDH(d=0.1333, a=0, alpha=np.pi/2),
                        RevoluteDH(d=0.0997, a=0, alpha=-np.pi/2),
                        RevoluteDH(d=0.0996, a=0, alpha=0),
                    ])

        # 计算机器人前向运动学和雅可比矩阵
        T = ur5.fkine(q_actual)
        J = ur5.jacob0(q_actual)  # 基坐标系下的雅可比矩阵

        return J


    def run_right_rtde_control(self):
        """RTDE 控制线程"""
        while not self._stop_event.is_set():
            try:
                self.move(self.right_target_pos)
                # with controller.rtde_lock:
                #     controller.rtde_c.moveJ(controller.left_rest_joint)
                time.sleep(1.0 / self.rtde_frequency)
            except Exception as e:
                print(f"LRTDE Control Error: {e}")
                break


def run_rightgrip_control(right_gripper):
    while True:
        try:
            right_gripper.move()
            right_gripper.get_gripose()
        except Exception as e:
                print(f"LGRIP Control Error: {e}")
                break



def main(_):
    webapp = Flask(__name__)

    
    # right_controller = URRightController(robot_ip = "192.168.131.12" ,config = URRightConfig,ur_cap_port = 50006)
    
    # right_controller = URRightController(robot_ip = "192.168.131.12" ,config = URRightConfig,ur_cap_port = 50006)
    # target_pos = [0.62270131, -0.15496909,  0.45975324, -0.64566077,  0.67912643, -0.23943978, 0.25412214]
    # target_pos = [0.62271371, -0.23217831,  0.38252941, -0.64567845,  0.67909116, -0.23945295, 0.25415904]  
    # target_pos = [ 0.52029659, -0.14398548,  0.3003433,   0.75973183, -0.01469496,  0.36446936, 0.53828774]     
    # left_controller.move(target_pos)
    # left_controller.rtde_c.forceModeStop()
    # left_controller.rtde_c.stopScript()

    # # 启动状态读取线程
    # update_left_thread = Thread(target=_update_left_state_loop, args=(left_controller,), daemon=True)
    # update_left_thread.start()
    right_gripper = RightRobotiqGripperServer()

    rtde_thread = Thread(target=run_rightgrip_control, args=(right_gripper,), daemon=True)
    rtde_thread.start()

    # @webapp.route("/getpos_euler", methods=["POST"])
    # def get_pose_euler():
    #     xyz = right_controller.curr_basedpose[:3]
    #     r = R.from_quat(right_controller.curr_basedpose[3:]).as_euler("xyz")
    #     return jsonify({"pose": np.concatenate([xyz, r]).tolist()})
    
    # @webapp.route("/getpos", methods=["POST"])
    # def get_pos():
    #     return jsonify({"pose": np.array(right_controller.curr_basedpose).tolist()})
    
    # @webapp.route("/getvel", methods=["POST"])
    # def get_vel():
    #     return jsonify({"vel": np.array(right_controller.curr_vel).tolist()})

    # @webapp.route("/getforce", methods=["POST"])
    # def get_force():
    #     return jsonify({"force": np.array(right_controller.curr_force[:3]).tolist()})

    # @webapp.route("/gettorque", methods=["POST"])
    # def get_torque():
    #     return jsonify({"torque": np.array(right_controller.curr_force[3:]).tolist()})

    # @webapp.route("/getq", methods=["POST"])
    # def get_q():
    #     return jsonify({"q": np.array(right_controller.curr_q).tolist()})

    # @webapp.route("/getdq", methods=["POST"])
    # def get_dq():
    #     return jsonify({"dq": np.array(right_controller.curr_qd).tolist()})
    
    # @webapp.route("/getjacobian", methods=["POST"])
    # def get_jacobian():
    #     return jsonify({"jacobian": np.array(right_controller.jacobian1()).tolist()})

    # @webapp.route("/get_gripper", methods=["POST"])
    # def get_gripper():
    #     return jsonify({"gripper": right_gripper.position})
    
    # Route for Opening the Gripper
    @webapp.route("/open_gripper", methods=["POST"])
    def open():
        print("open")
        right_gripper.open()
        return "Opened"

    # Route for Closing the Gripper
    @webapp.route("/close_gripper", methods=["POST"])
    def close():
        print("close")
        right_gripper.close()
        return "Closed"

    # Route for Closing the Gripper
    # @webapp.route("/close_gripper_slow", methods=["POST"])
    # def close_slow():
    #     print("close")
    #     right_gripper.close_slow()
    #     return "Closed"

    # # Route for moving the gripper
    # @webapp.route("/move_gripper", methods=["POST"])
    # def move_gripper():
    #     gripper_pos = request.json
    #     pos = np.clip(int(gripper_pos["gripper_pos"]), 0, 1000) 
    #     print(f"move gripper to {pos}")
    #     right_gripper.req.position = pos
    #     return "Moved Gripper"
    
    # @webapp.route("/reset_gripper", methods=["POST"])
    # def reset_gripper():
    #     print("reset gripper")
    #     right_gripper.reset_gripper()
    #     return "Reset"

    # @webapp.route("/jointreset", methods=["POST"])
    # def joint_reset():
    #     # left_robot_server.clear()
    #     right_controller.moveJ()
    #     return "Reset Joint"
    
    # @webapp.route("/getstate", methods=["POST"])
    # def get_state():
    #     return jsonify(
    #         {
    #             "pose": np.array(right_controller.curr_basedpose).tolist(),
    #             "vel": np.array(right_controller.curr_vel).tolist(),
    #             "force": np.array(right_controller.curr_force[:3]).tolist(),
    #             "torque": np.array(right_controller.curr_force[3:]).tolist(),
    #             "q": np.array(right_controller.curr_q).tolist(),
    #             "dq": np.array(right_controller.curr_qd).tolist(),
    #             "jacobian": np.array(right_controller.jacobian1()).tolist(),
    #             "gripper_pos": right_gripper.position
    #         }
    #     )
    
    # @webapp.route("/pose", methods=["POST"])
    # def pose():
    #     pos = np.array(request.json["arr"])
    #     # print("Moving to", pos)
    #     right_controller.left_target_pos = pos
    #     return "Moved"
    

    
    webapp.run(host="127.0.0.2", port=5001, debug=False, threaded=True)

if __name__ == "__main__":
    app.run(main)