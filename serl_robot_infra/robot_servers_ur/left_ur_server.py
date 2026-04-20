from rtde_control import RTDEControlInterface as RTDEControl
from rtde_receive import RTDEReceiveInterface as RTDEReceive
import numpy as np
from scipy.spatial.transform import Rotation as R
from ur_env.utils.rotations import rotvec_2_quat, quat_2_rotvec, pose2rotvec, pose2quat
from flask import Flask, request, jsonify
from absl import app, flags
from threading import Thread, RLock, Event, Lock
import time
import logging
import requests
from roboticstoolbox import DHRobot, RevoluteDH
from robot_servers_ur.pgi_servers_test import LeftRobotiqGripperServer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

left_rtde_global_lock = RLock()
FLAGS = flags.FLAGS

import socket

def set_program_mode(mode, robot_ip):
    # UR 控制器的 IP 和端口
    UR_PORT = 29999          

    # 要发送的命令
    command = f"{mode}\n"       # URScript 接口接受字符串命令，记得加换行符

    # 建立 TCP 连接
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.connect((robot_ip, UR_PORT))

    # 发送命令
    sock.send(command.encode("utf-8"))

    # 关闭连接
    sock.close()

class URLeftConfig:
    TASK_FRAME = [0, 0, 0, 0, 0, 0]
    # SELECTION_VECTOR = [1, 1, 1, 1, 1, 1]
    SELECTION_VECTOR = [1, 1, 1, 0, 0, 1]
    FORCE_TYPE = 2
    LIMITS = [2, 2, 2, 2, 2, 2]
    KD = 600 #300
    KP = 1200 #700
    Kp_rot = 2000  # 4000
    Kd_rot = 400  # 800
    pos_delta = 0.02 # 0.05
    rot_delta = 3 # 3
    reset_pos_delta = 0.06
    reset_rot_delta = 10
    gain_scale = 1.5
    mass = 1.601
    cx = 0.011
    cy = -0.002
    cz = 0.052
    ERROR_DELTA: float = 0.3

class URLeftController():
    def __init__(
            self,
            robot_ip,
            config,
            rtde_frequency = 100.0 ,
            rt_receive_priority = 90 , 
            rt_control_priority = 85 , 
            flags = RTDEControl.FLAG_VERBOSE | RTDEControl.FLAG_UPLOAD_SCRIPT , 
            ur_cap_port = 50002 ,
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
        self.gain_scale = config.gain_scale
        self.pos_delta = config.pos_delta
        self.rot_delta = config.rot_delta
        self.reset_pos_delta = config.reset_pos_delta
        self.reset_rot_delta = config.reset_rot_delta
        self.Kp_rot = config.Kp_rot
        self.Kd_rot = config.Kd_rot
        self.delta = config.ERROR_DELTA
        self.curr_force_lowpass = np.zeros((6,), dtype=np.float32)
        self.curr_pose = np.zeros(7)
        self.curr_basedpose = np.zeros(7)
        self.curr_vel = np.zeros(6)
        self.curr_q = np.zeros(6)
        self.curr_qd = np.zeros(6)
        self.curr_force = np.zeros(6)
        self.last_time = time.time()
        self.rtde_lock = left_rtde_global_lock
        self._state_lock = Lock()
        self.reset = False
        self.running = False
        self.mass = config.mass
        self.cx = config.cx
        self.cy = config.cy
        self.cz = config.cz
        set_program_mode('stop', self.robot_ip)
        time.sleep(1)
        # set_program_mode('play', self.robot_ip)
        with self.rtde_lock:
            self.rtde_r = RTDEReceive(robot_ip, rtde_frequency, [], True, False, rt_receive_priority)
            self.rtde_c = RTDEControl(robot_ip, rtde_frequency, flags, ur_cap_port, rt_control_priority)

        if self.gain_scale is not None:
            self.rtde_c.forceModeSetGainScaling(self.gain_scale)
        self.rtde_c.setPayload(self.mass, [self.cx, self.cy, self.cz])
        
        # self.rtde_r = RTDEReceive(robot_ip, rtde_frequency, [], True, False, rt_receive_priority)
        # self.rtde_c = RTDEControl(robot_ip, rtde_frequency, flags, ur_cap_port, rt_control_priority)

        # self.left_basepose = np.array([-0.17069, -0.0022382, 0.6478, -0.65964, -0.63737, 0.2838, 0.27946])
        self.left_basepose = np.array([0, 0, 0, 0, 0, 0, 1])

        # insert_test_tube_random
        # self.left_target_pos = [0.6315559859598657,-0.14444043840784257,0.21661189271176184,-0.7063389386285339,0.7078736902223,-6.0805369104560174e-05,0.0003725196462432077]
        
        # pick_insert_test_tube
        # self.left_target_pos = [0.6290928116278434,0.005842788262430489,0.21295446609651522,0.70676714106801,-0.707443993342128,-0.0006061326176451195,0.0016843972051364573]
        
        # pick_reagent_bottle
        self.left_target_pos = [0.5573843797961162,-0.03812102941331926,0.08747218901719189,0.7071101573464345,-0.7071034049980405,4.180498436680694e-06,4.488926080349782e-07]

        self.regrasp_step_1 = [0.6545946366939289,-0.09952362486050768,0.0888940871625176,0.7063640075268797,-0.7078079138129109,-0.004889261770010218,0.005825901966711658]
        self.regrasp_step_2 = [0.5602882658751606,-0.03448516378777497,0.09334294308082103,0.7063806651516786,-0.7077912493460338,-0.004884968329914425,0.005834409436147058]
        
        update_left_thread = Thread(target=self._update_state_loop, daemon=True)
        update_left_thread.start()

        # 启动 RTDE 控制线程
        left_rtde_thread = Thread(target=self.run_left_rtde_control, daemon=True)
        # right_rtde_thread = Thread(target=run_right_rtde_control, args=(right_controller,), daemon=True)
        left_rtde_thread.start()
        # right_rtde_thread.start()
    

    def reset_joint(self):
        with self.rtde_lock:
            self.rtde_c.moveJ(self.rest_joint)

    def get_pos(self):
        with self.rtde_lock:
            self.curr_pose = pose2quat(self.rtde_r.getActualTCPPose())
            self.curr_basedpose = self.compose_poses(self.left_basepose, self.curr_pose)
        return(self.curr_pose)
    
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
    
    def request(self, name, param: bool):
        requests.post(self.url + name, json={name: param})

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
    

    def _calculate_force_running(self, target_pos):
        kp, kd = self.kp, self.kd
        target, curr = np.array(target_pos), np.array(self.curr_pose)

        # ---- position error (clip) ----
        pos_err = target[:3] - curr[:3]
        pos_clip = np.array(self.pos_delta)
        diff_p = np.clip(pos_err, -pos_clip, pos_clip)

        vel_clip = 2 * pos_clip * self.rtde_frequency
        diff_d = np.clip(-np.array(self.curr_vel[:3]), -vel_clip, vel_clip)

        force = kp * diff_p + kd * diff_d

        # ---- rotation error (angle clip) ----
        rotvec = (R.from_quat(target[3:]) * R.from_quat(curr[3:]).inv()).as_rotvec()

        angle = np.linalg.norm(rotvec)
        max_angle = np.deg2rad(self.rot_delta)  # ° → rad
        if angle > max_angle and angle > 1e-8:
            rotvec = rotvec / angle * max_angle

        rot_vel = R.from_rotvec(self.curr_vel[3:]).inv().as_rotvec()

        torque = (self.Kp_rot * rotvec + self.Kd_rot * rot_vel) / self.rtde_frequency

        return np.concatenate((force, torque))

    def _calculate_force_reset(self, target_pos):
        kp, kd = self.kp, self.kd
        target, curr = np.array(target_pos), np.array(self.curr_pose)

        # ---- position error (clip) ----
        pos_err = target[:3] - curr[:3]
        pos_clip = np.array(self.reset_pos_delta)
        diff_p = np.clip(pos_err, -pos_clip, pos_clip)

        vel_clip = 2 * pos_clip * self.rtde_frequency
        diff_d = np.clip(-np.array(self.curr_vel[:3]), -vel_clip, vel_clip)

        force = kp * diff_p + kd * diff_d

        # ---- rotation error (angle clip) ----
        rotvec = (R.from_quat(target[3:]) * R.from_quat(curr[3:]).inv()).as_rotvec()

        angle = np.linalg.norm(rotvec)
        max_angle = np.deg2rad(self.reset_rot_delta)  # ° → rad
        if angle > max_angle and angle > 1e-8:
            rotvec = rotvec / angle * max_angle

        rot_vel = R.from_rotvec(self.curr_vel[3:]).inv().as_rotvec()

        torque = (self.Kp_rot * rotvec + self.Kd_rot * rot_vel) / self.rtde_frequency

        return np.concatenate((force, torque))

    def move(self, pose):
        pos = self.decompose_poses(pose, self.left_basepose)
        if self.running:
            force = self._calculate_force_running(pos)
        else:
            # force = self._calculate_force_reset(pos)
            force = self._calculate_force_running(pos)
        with self.rtde_lock:
            print(f"reset: {self.reset}, running: {self.running}")
            if self.reset:
                self.rtde_c.forceMode(self.task_frame,[0, 0, 0, 0, 0, 0],np.array([0,0,0,0,0,0]),self.force_type,self.limits)
            else:
                self.rtde_c.forceMode(self.task_frame,self.selection_vector,force,self.force_type,self.limits)
            time.sleep(0.01)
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
                    curr_basedpose_new = self.compose_poses(self.left_basepose, curr_pose_new)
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


    def run_left_rtde_control(self):
        """RTDE 控制线程"""
        # self.last_time = time.time()
        print("Starting RTDE control thread...")
        while not self._stop_event.is_set():
            try:
                self.move(self.left_target_pos)
                # curr_time = time.time()
                # print(f"fps {1.0/(curr_time-self.last_time)}")
                # self.last_time = curr_time
                # with controller.rtde_lock:
                #     controller.rtde_c.moveJ(controller.left_rest_joint)
                time.sleep(1.0 / self.rtde_frequency)
            except Exception as e:
                # print(f"LRTDE Control Error: {e}")
                break


def run_leftgrip_control(left_gripper):
    while True:
        try:
            # left_gripper.move()
            left_gripper.get_gripose()
            time.sleep(0.02)
        except Exception as e:
                # print(f"LGRIP Control Error: {e}")
                break
        
def wait_until_reached(controller, target, threshold=0.005):
    target = np.array(target[:3])  # 只看xyz

    while True:
        with controller._state_lock:
            curr = np.array(controller.curr_basedpose[:3])

        error = np.linalg.norm(curr - target)
        print(f"Current: {curr}, Target: {target}, Error: {error}")
        if error < threshold:
            break
        time.sleep(0.02)

def main(_):
    webapp = Flask(__name__)

    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)

    left_controller = URLeftController(robot_ip = "192.168.131.11" ,config = URLeftConfig,ur_cap_port = 50002)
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


    # testtest
    left_gripper = LeftRobotiqGripperServer()

    rtde_thread = Thread(target=run_leftgrip_control, args=(left_gripper,), daemon=True)
    rtde_thread.start()

    @webapp.route("/getpos_euler", methods=["POST"])
    def get_pose_euler():
        xyz = left_controller.curr_basedpose[:3]
        r = R.from_quat(left_controller.curr_basedpose[3:]).as_euler("xyz")
        return jsonify({"pose": np.concatenate([xyz, r]).tolist()})
    
    @webapp.route("/getpos_quat", methods=["POST"])
    def get_pose_quat():
        xyz = left_controller.curr_basedpose[:3]
        quat = left_controller.curr_basedpose[3:]
        return jsonify({"pose": np.concatenate([xyz, quat]).tolist()})

    @webapp.route("/getpos", methods=["POST"])
    def get_pos():
        return jsonify({"pose": np.array(left_controller.curr_basedpose).tolist()})
    
    @webapp.route("/getvel", methods=["POST"])
    def get_vel():
        return jsonify({"vel": np.array(left_controller.curr_vel).tolist()})

    @webapp.route("/getforce", methods=["POST"])
    def get_force():
        return jsonify({"force": np.array(left_controller.curr_force[:3]).tolist()})

    @webapp.route("/gettorque", methods=["POST"])
    def get_torque():
        return jsonify({"torque": np.array(left_controller.curr_force[3:]).tolist()})

    @webapp.route("/getq", methods=["POST"])
    def get_q():
        return jsonify({"q": np.array(left_controller.curr_q).tolist()})

    @webapp.route("/getdq", methods=["POST"])
    def get_dq():
        return jsonify({"dq": np.array(left_controller.curr_qd).tolist()})
    
    @webapp.route("/getjacobian", methods=["POST"])
    def get_jacobian():
        return jsonify({"jacobian": np.array(left_controller.jacobian1()).tolist()})

    @webapp.route("/get_gripper", methods=["POST"])
    def get_gripper():
        return jsonify({"gripper": left_gripper.position})
    
    # Route for Opening the Gripper
    @webapp.route("/open_gripper", methods=["POST"])
    def open():
        print("open")
        left_controller.reset = True
        left_gripper.open()
        left_controller.reset = False
        return "Opened"

    # Route for Closing the Gripper
    @webapp.route("/close_gripper", methods=["POST"])
    def close():
        print("close")
        left_controller.reset = True
        left_gripper.close()
        left_controller.reset = False
        return "Closed"

    @webapp.route("/open_forced", methods=["POST"])
    def open_forced():
        print("open_forced")
        left_gripper.open_forced()
        return "Opened Forced"

    # Route for Closing the Gripper
    @webapp.route("/close_gripper_slow", methods=["POST"])
    def close_slow():
        print("close")
        left_gripper.close_slow()
        return "Closed"

    # Route for moving the gripper
    @webapp.route("/move_gripper", methods=["POST"])
    def move_gripper():
        gripper_pos = request.json
        pos = np.clip(int(gripper_pos["gripper_pos"]), 0, 1000) 
        print(f"move gripper to {pos}")
        left_gripper.req.position = pos
        return "Moved Gripper"
    
    @webapp.route("/reset_gripper", methods=["POST"])
    def reset_gripper():
        print("reset gripper")
        left_gripper.reset_gripper()
        return "Reset"

    @webapp.route("/regrasp", methods=["POST"])
    def regrasp():
        print("regrasp")
        left_controller.left_target_pos = left_controller.regrasp_step_1
        wait_until_reached(left_controller, left_controller.regrasp_step_1, threshold=0.02)

        left_controller.left_target_pos = left_controller.regrasp_step_2
        wait_until_reached(left_controller, left_controller.regrasp_step_2, threshold=0.02)

        return "regrasp"
    
    @webapp.route("/reset", methods=["POST"])
    def reset():
        left_controller.reset = request.json["reset"]
        return jsonify({"success": left_controller.reset})

    @webapp.route("/running", methods=["POST"])
    def running():
        left_controller.running = request.json["running"]
        return jsonify({"success": left_controller.running})

    @webapp.route("/jointreset", methods=["POST"])
    def joint_reset():
        # left_robot_server.clear()
        left_controller.moveJ()
        return "Reset Joint"
    
    @webapp.route("/getstate", methods=["POST"])
    def get_state():
        return jsonify(
            {   
                "pose": np.array(left_controller.curr_basedpose).tolist(),
                "vel": np.array(left_controller.curr_vel).tolist(),
                "force": np.array(left_controller.curr_force[:3]).tolist(),
                "torque": np.array(left_controller.curr_force[3:]).tolist(),
                "q": np.array(left_controller.curr_q).tolist(),
                "dq": np.array(left_controller.curr_qd).tolist(),
                "jacobian": np.array(left_controller.jacobian1()).tolist(),
                "gripper_pos": left_gripper.position
            }
        )
    
    @webapp.route("/pose", methods=["POST"])
    def pose():
        pos = np.array(request.json["arr"])
        # curr_time = time.time()
        # print("fps: ", 1.0/(curr_time-left_controller.last_time))
        # left_controller.last_time = curr_time
        # print("Moving to", pos)
        left_controller.left_target_pos = pos
        return "Moved"
    

    
    webapp.run(host="127.0.0.1", port=5001, debug=False, threaded=True)

if __name__ == "__main__":
    app.run(main)