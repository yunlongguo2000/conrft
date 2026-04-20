"""Gym Interface for Franka"""
import os
import numpy as np
from collections import deque
import gymnasium as gym
import cv2
import copy
from scipy.spatial.transform import Rotation
import time
import requests
import queue
import threading
from datetime import datetime
from collections import OrderedDict
from typing import Dict
import multiprocessing as mp
from ur_env.camera.video_capture import VideoCapture
from ur_env.camera.rs_capture import RSCapture
from ur_env.utils.rotations import euler_2_quat, quat_2_euler
# from lerobot.cameras import make_cameras_from_configs

class ImageDisplayer(threading.Thread):
    def __init__(self, queue, name):
        threading.Thread.__init__(self)
        self.queue = queue
        self.daemon = True  # make this a daemon thread
        self.name = name

    def run(self):
        while True:
            img_array = self.queue.get()  # retrieve an image from the queue
            if img_array is None:  # None is our signal to exit
                print("the img is none!")
                break

            frame = np.concatenate(
                [cv2.resize(v, (128, 128)) for k, v in img_array.items() if "full" not in k], axis=1
            )
            
            cv2.imshow(self.name, frame)
            cv2.waitKey(1)


##############################################################################


class URDefaultEnvConfig:
    """Default configuration for UREnv. Fill in the values below."""

    SERVER_URL: str = "http://127.0.0.1:5001/"       
    REALSENSE_CAMERAS: Dict = {
        "side": "427622270691",
        "lwrist": "218622276405",                      
        "rwrist": "218622276044",
        
    }
    IMAGE_CROP: dict[str, callable] = {}

    TARGET_POSE: np.ndarray = np.zeros((6,))          
    GRASP_POSE: np.ndarray = np.zeros((6,))
    REWARD_THRESHOLD: np.ndarray = np.zeros((6,))
    ACTION_SCALE = (2, 2, 2)                           
    RESET_POSE = np.zeros((6,))

    RANDOM_RESET = False
    RANDOM_XY_RANGE = (0.0,)                                
    RANDOM_RZ_RANGE = (0.0,)           

    ABS_POSE_LIMIT_HIGH = np.zeros((6,))                        
    ABS_POSE_LIMIT_LOW = np.zeros((6,))

    COMPLIANCE_PARAM: Dict[str, float] = {}
    RESET_PARAM: Dict[str, float] = {}
    PRECISION_PARAM: Dict[str, float] = {}
    LOAD_PARAM: Dict[str, float] = {
        "mass": 0.0,                                         
        "F_x_center_load": [0.0, 0.0, 0.0],
        "load_inertia": [0, 0, 0, 0, 0, 0, 0, 0, 0]
    }
    DISPLAY_IMAGE: bool = True
    GRIPPER_SLEEP: float = 0.6
    POSE_SLEEP: float = 0.3
    MAX_EPISODE_LENGTH: int = 100
    JOINT_RESET_PERIOD: int = 0


##############################################################################


class UREnv(gym.Env):
    def __init__(
        self,
        hz=10,
        fake_env=False,
        save_video=False,
        config: URDefaultEnvConfig = None,
        set_load=False,
    ):
        self.reward_flag = False
        self.history = deque(maxlen=5)

        self.action_scale = config.ACTION_SCALE
        self._TARGET_POSE = config.TARGET_POSE
        self._RESET_POSE = config.RESET_POSE
        self._REWARD_THRESHOLD = config.REWARD_THRESHOLD
        self.url = config.SERVER_URL
        self.config = config
        self.max_episode_length = config.MAX_EPISODE_LENGTH
        self.display_image = config.DISPLAY_IMAGE
        self.gripper_sleep = config.GRIPPER_SLEEP
        self.pose_sleep = config.POSE_SLEEP
        # convert last 3 elements from euler to quat, from size (6,) to (7,)
        self.resetpos = np.concatenate(
            [config.RESET_POSE[:3], euler_2_quat(config.RESET_POSE[3:])]
        )
        self._update_currpos()
        self.first = True
        self.last_gripper_act = time.time()
        self.last_pos_act = time.time()
        self.lastsent = time.time()
        self.randomreset = config.RANDOM_RESET
        self.random_xy_range = config.RANDOM_XY_RANGE
        self.random_rz_range = config.RANDOM_RZ_RANGE
        self.hz = hz
        self.last_time = time.time()
        self.joint_reset_cycle = config.JOINT_RESET_PERIOD  # reset the robot joint every 200 cycles
        self.save_video = save_video
        if self.save_video:
            print("Saving videos!")
            self.recording_frames = []

        # boundary box
        self.xyz_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[:3],
            config.ABS_POSE_LIMIT_HIGH[:3],
            dtype=np.float64,
        )
        self.rpy_bounding_box = gym.spaces.Box(
            config.ABS_POSE_LIMIT_LOW[3:],
            config.ABS_POSE_LIMIT_HIGH[3:],
            dtype=np.float64,
        )
        # Action/Observation Space
        self.action_space = gym.spaces.Box(
            np.ones((7,), dtype=np.float32) * -3,
            np.ones((7,), dtype=np.float32) * 3,
        )

        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(
                            -np.inf, np.inf, shape=(7,)
                        ),  # xyz + quat
                        "tcp_vel": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                        "gripper_pose": gym.spaces.Box(-1, 1, shape=(1,)),
                        "tcp_force": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                        "tcp_torque": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                    }
                ),
                # "images": gym.spaces.Dict(
                #     {key: gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8) 
                #                 for key in config.REALSENSE_CAMERAS}
                # ),
                "images": gym.spaces.Dict(
                    {key: gym.spaces.Box(0, 255, shape=(256, 256, 3), dtype=np.uint8) if '256' in key
                        else gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8)
                        for key in config.REALSENSE_CAMERAS}
                ),
            }
        )
        self.cycle_count = 0

        if fake_env:
            return

        self.cap = None
        self.init_cameras(config.REALSENSE_CAMERAS)
        self.last_images = {key: np.zeros((1280, 720, 3), dtype=np.uint8) for key in self.cap.keys()}
        self.cam_high_frames = None
        self.cam_left_frames = None
        self.cam_right_frames = None
        if self.display_image:
            self.img_queue = queue.Queue()
            self.displayer = ImageDisplayer(self.img_queue, self.url)
            self.displayer.start()

        """在调试前设置好负载"""
        # if set_load:
        #     input("Put arm into programing mode and press enter.")
        #     requests.post(self.url + "set_load", json=self.config.LOAD_PARAM)
        #     input("Put arm into execution mode and press enter.")
        #     for _ in range(2):
        #         self._recover()
        #         time.sleep(1)
        """紧急停止"""
        if not fake_env:
            from pynput import keyboard
            self.terminate = False
            def on_press(key):
                if key == keyboard.Key.esc:
                    self.terminate = True
            self.listener = keyboard.Listener(on_press=on_press)
            self.listener.start()

        print("Initialized UR")

        self.last_curr = None
        self.start = False

    def init_frame(self):
        img = self.get_im()
        self.cam_high_frames = [img["side_policy_256"][..., ::-1], img["side_policy_256"][..., ::-1]]
        self.cam_left_frames = [img["wrist_1"][..., ::-1], img["wrist_1"][..., ::-1]]
        self.cam_right_frames = [img["wrist_1"][..., ::-1], img["wrist_1"][..., ::-1]]

    def clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        """Clip the pose to be within the safety box."""
        pose = pose.copy()
        # print("pose1:",pose)
        # print("xyz_bounding_box_low:",self.xyz_bounding_box.low)
        # print("xyz_bounding_box_high:",self.xyz_bounding_box.high)
        pose[:3] = np.clip(
            pose[:3], self.xyz_bounding_box.low, self.xyz_bounding_box.high
        )
        # print("pose2:",pose)

        try:
            euler = Rotation.from_quat(pose[3:]).as_euler("xyz")
        except ValueError  as e :
            print(f"Error occurred: {e}")
            return pose
        # Clip first euler angle separately due to discontinuity from pi to -pi
        # print("rpy.bounding_box_low:",self.rpy_bounding_box.low)
        # print("rpy.bounding_box_high:",self.rpy_bounding_box.high)
        # print("euler1:",euler)
        sign = np.sign(euler[0])
        euler[0] = sign * (
            np.clip(
                np.abs(euler[0]),
                self.rpy_bounding_box.low[0],
                self.rpy_bounding_box.high[0],
            )
        )
        
        euler[1:] = np.clip(
            euler[1:], self.rpy_bounding_box.low[1:], self.rpy_bounding_box.high[1:]
        )
        # print("euler2:",euler)
        pose[3:] = Rotation.from_euler("xyz", euler).as_quat()
        # print("pose3:",pose)
        pose[3:] /= np.linalg.norm(pose[3:])  # 显式归一化
        # print("pose4:",pose)
        return pose
    
    def _update_currpos(self):
        """
        Internal function to get the latest state of the robot and its gripper.
        """
        ps = requests.post(self.url + "getstate").json()
        self.currpos = np.array(ps["pose"])
        self.currvel = np.array(ps["vel"])

        self.currforce = np.array(ps["force"])
        self.currtorque = np.array(ps["torque"])
        self.currjacobian = np.reshape(np.array(ps["jacobian"]), (6, 6))

        self.q = np.array(ps["q"])
        self.dq = np.array(ps["dq"])

        self.curr_gripper_pos = np.array(ps["gripper_pos"])

    def filter(self, action, relative_threshold):
        """
        根据历史均值进行相对强度筛选。

        Args:
            action (np.ndarray): 当前帧的 6 维动作向量

        Returns:
            np.ndarray: 筛选后的动作向量
        """
        self.history.append(action)
        avg_action = np.mean(self.history, axis=0)

        abs_avg_action = np.abs(avg_action)
        max_val = np.max(abs_avg_action)

        if max_val < 1e-6:
            return np.zeros_like(action)

        retain_mask = abs_avg_action >= (relative_threshold * max_val)
        return action * retain_mask

    def step(self, action: np.ndarray) -> tuple:
        """standard gym step function."""
        start_time = time.time()
        # print("ur_env_action1:",action)
        # action1 = self.filter(action, 0.5) # note
        action1 = action.copy()
        # print("ur_env_action2:",action1)
        action1 = np.clip(action1, self.action_space.low, self.action_space.high)
        # print("ur_env_action3:",action1)
        xyz_delta = action1[:3]
        # if action1[0:6].sum() != 0 or self.start == False:
        #     self.start = True
        #     self.last_curr = self.currpos.copy()

        # self.nextpos = self.last_curr.copy()
        # print("currpos before step:",self.currpos)
        self.nextpos = self.currpos.copy()
        # print(f"self.currpos before step: {self.currpos}")
        # print(f"xyz_delta: {xyz_delta}")
        # print("ur_env_nextpos2:",self.nextpos)
        self.nextpos[:3] = self.nextpos[:3] + xyz_delta * self.action_scale[0]

        # GET ORIENTATION FROM ACTION
        self.nextpos[3:] = (
            Rotation.from_euler("xyz", action1[3:6] * self.action_scale[1])
            * Rotation.from_quat(self.nextpos[3:])
        ).as_quat()
        # print("curr",self.currpos)
        # print("action",self.nextpos[3:])
        # print("ur_env_nextpos3:",self.nextpos)
      
        gripper_action = action[6] 
        pose11 = self.nextpos.copy()

        self._send_gripper_command(gripper_action)
        self._send_pos_command(pose11)     
        print(f"curr_episode: {self.curr_path_length}")
        self.curr_path_length += 1
        dt = time.time() - start_time
        time.sleep(max(0, (1.0 / self.hz) - dt))
        
        self._update_currpos()
        # print("ur_env_currpos2:",self.currpos)
        ob = self._get_obs()
        # reward = self.compute_reward(ob)
        reward = 0
        done = self.curr_path_length >= self.max_episode_length or reward or self.terminate
        return ob, int(reward), done, False, {"succeed": reward}

    def compute_reward(self, obs) -> bool:
        current_pose = obs["state"]["tcp_pose"]
        # convert from quat to euler first
        current_rot = Rotation.from_quat(current_pose[3:]).as_matrix()
        target_rot = Rotation.from_euler("xyz", self._TARGET_POSE[3:]).as_matrix()
        diff_rot = current_rot.T  @ target_rot
        diff_euler = Rotation.from_matrix(diff_rot).as_euler("xyz")
        delta = np.abs(np.hstack([current_pose[:3] - self._TARGET_POSE[:3], diff_euler]))
        # delta_pose = current_pose[:3] - self._TARGET_POSE[:3]
        # delta = np.linalg.norm(delta_pose)
        # threshold_z = 0.125
        # print(f"Delta: {delta}, Reward Threshold: {self._REWARD_THRESHOLD}, Current Z: {current_pose[2]}, threshold Z: {threshold_z}")
        if np.all(delta[:3] < self._REWARD_THRESHOLD[:3]):
            print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            return True
        else:
            # print(f'Goal not reached, the difference is {delta}, the desired threshold is {self._REWARD_THRESHOLD}')
            return False

    def get_im(self) -> Dict[str, np.ndarray]:
        """Get images from the realsense cameras."""
        images = {}
        display_images = {}
        full_res_images = {}  # New dictionary to store full resolution cropped images
        for key, cap in self.cap.items():
            try:
                rgb = cap.read()
                cropped_rgb = self.config.IMAGE_CROP[key](rgb) if key in self.config.IMAGE_CROP else rgb
                resized = cv2.resize(
                    cropped_rgb, self.observation_space["images"][key].shape[:2][::-1]
                )
                images[key] = resized[..., ::-1]
                display_images[key] = resized
                display_images[key + "_full"] = cropped_rgb
                full_res_images[key] = copy.deepcopy(cropped_rgb)  # Store the full resolution cropped image
            except queue.Empty:
                # input(
                #     f"{key} camera frozen. Check connect, then press enter to relaunch..."
                # )
                cap.close()
                time.sleep(2)
                self.init_cameras(self.config.REALSENSE_CAMERAS)
                return self.get_im()

        # Store full resolution cropped images separately
        if self.save_video:
            self.recording_frames.append(full_res_images)

        if self.display_image:
            self.img_queue.put(display_images)
        return images

    def interpolate_move(self, goal: np.ndarray, timeout: float):
        """Move the robot to the goal position with linear interpolation."""
        if goal.shape == (6,):
            goal = np.concatenate([goal[:3], euler_2_quat(goal[3:])])
        steps = int(timeout * self.hz)
        self._update_currpos()
        path = np.linspace(self.currpos, goal, steps)
        for p in path:
            self._send_pos_command(p)
            time.sleep(1 / self.hz)
        time.sleep(2) # note
        self.nextpos = p
        self._update_currpos()

    def go_to_reset(self, joint_reset=False):
        """
        The concrete steps to perform reset should be
        implemented each subclass for the specific task.
        Should override this method if custom reset procedure is needed.
        """
        
        # Change to precision mode for reset        # Use compliance mode for coupled reset
        self._update_currpos()
        self._send_pos_command(self.currpos)
        # time.sleep(0.3)
        requests.post(self.url + "update_param", json=self.config.PRECISION_PARAM)
        # time.sleep(0.5)

        # Perform joint reset if needed
        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)
        # print("self.resetpos:", self.resetpos, self.randomreset)
        # Perform Carteasian reset
        if self.randomreset:  # randomize reset position in xy plane
            reset_pose = self.resetpos.copy()
            reset_pose[:2] += np.random.uniform(
                -self.random_xy_range, self.random_xy_range, (2,)
            )
            euler_random = self._RESET_POSE[3:].copy()
            euler_random[-1] += np.random.uniform(
                -self.random_rz_range, self.random_rz_range
            )
            reset_pose[3:] = euler_2_quat(euler_random)
            self.interpolate_move(reset_pose, timeout=1)
        else:
            reset_pose = self.resetpos.copy()
            self.interpolate_move(reset_pose, timeout=1)

        # Change to compliance mode
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)
        input("Press Enter to start the New episode...")
        self.init_frame()
                    
    def reset(self, joint_reset=False, **kwargs):
        self.last_gripper_act = time.time()
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)
        if self.save_video:
            self.save_video_recording()

        self.cycle_count += 1
        if self.joint_reset_cycle!=0 and self.cycle_count % self.joint_reset_cycle == 0:
            self.cycle_count = 0
            joint_reset = True

        self._recover()

        self.go_to_reset(joint_reset=joint_reset)
        self._recover()
        self.curr_path_length = 0

        self._update_currpos()

        obs = self._get_obs()
        self.terminate = False
        return obs, {"succeed": False}

    def restart(self, joint_reset=False, **kwargs):
        self.last_gripper_act = time.time()
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)

        self.cycle_count += 1
        if self.joint_reset_cycle!=0 and self.cycle_count % self.joint_reset_cycle == 0:
            self.cycle_count = 0
            joint_reset = True

        self._recover()

        self.go_to_reset(joint_reset=joint_reset)
        self._recover()
        self.curr_path_length = 0

        self._update_currpos()
        obs = self._get_obs()
        self.terminate = False

        return obs, {"succeed": False}
    
    def save_video_recording(self):
        try:
            if len(self.recording_frames):
                if not os.path.exists('./videos'):
                    os.makedirs('./videos')
                
                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                
                for camera_key in self.recording_frames[0].keys():
                    if self.url == "http://127.0.0.1:5001":
                        video_path = f'./videos/left_{camera_key}_{timestamp}.mp4'
                    else:
                        video_path = f'./videos/right_{camera_key}_{timestamp}.mp4'
                    
                    # Get the shape of the first frame for this camera
                    first_frame = self.recording_frames[0][camera_key]
                    height, width = first_frame.shape[:2]
                    
                    video_writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        10,
                        (width, height),
                    )
                    
                    for frame_dict in self.recording_frames:
                        video_writer.write(frame_dict[camera_key])
                    
                    video_writer.release()
                    print(f"Saved video for camera {camera_key} at {video_path}")
                
            self.recording_frames.clear()
        except Exception as e:
            print(f"Failed to save video: {e}")

    # def init_cameras(self, name_serial_dict=None):
    #     """Init both wrist cameras."""
    #     if self.cap is not None:  # close cameras if they are already open
    #         self.close_cameras()

    #     self.cap = OrderedDict()
    #     cameras = make_cameras_from_configs(name_serial_dict)
    #     for cam_name, cam in cameras.items():
    #         cap = VideoCapture(
    #             RSCapture(name=cam_name, cam=cam)
    #         )
    #         self.cap[cam_name] = cap

    def init_cameras(self, name_serial_dict=None):
        """Init both wrist cameras."""
        if self.cap is not None:  # close cameras if they are already open
            self.close_cameras()

        self.cap = OrderedDict()
        for cam_name, kwargs in name_serial_dict.items():
            cap = VideoCapture(
                RSCapture(name=cam_name, **kwargs)
            )
            self.cap[cam_name] = cap

    def close_cameras(self):
        """Close both wrist cameras."""
        try:
            for cap in self.cap.values():
                cap.close()
        except Exception as e:
            print(f"Failed to close cameras: {e}")

    def _recover(self):
        """Internal function to recover the robot from error state."""
        # requests.post(self.url + "clearerr")

    # def _send_pos_command(self, pos: np.ndarray):
    #     """Internal function to send position command to the robot."""
    #     self._recover()
    #     arr = np.array(pos).astype(np.float32)
    #     # print("send pos command:", arr)
    #     if time.time() - self.last_pos_act > self.pose_sleep:
    #         self.last_pos_act = time.time()
    #         data = {"arr": arr.tolist()}
    #         # print("_send_pos_command_pose:", data)
    #         requests.post(self.url + "pose", json=data)

    def _send_pos_command(self, pos: np.ndarray):
        """Internal function to send position command to the robot."""
        self._recover()
        arr = np.array(pos).astype(np.float32)
        data = {"arr": arr.tolist()}
        requests.post(self.url + "pose", json=data)

    def _send_gripper_command(self, pos: float, mode="binary"):
        """Internal function to send gripper command to the robot."""
        if mode == "binary":
            if (pos <= -0.5) and (self.curr_gripper_pos > 800) and (time.time() - self.last_gripper_act > self.gripper_sleep):  # close gripper
                requests.post(self.url + "close_gripper")
                self.last_gripper_act = time.time()
                time.sleep(self.gripper_sleep)
            elif (pos >= 0.5) and (self.curr_gripper_pos < 500) and (time.time() - self.last_gripper_act > self.gripper_sleep):  # open gripper
                requests.post(self.url + "open_gripper")
                self.last_gripper_act = time.time()
                time.sleep(self.gripper_sleep)
            else: 
                return
        elif mode == "continuous":
            raise NotImplementedError("Continuous gripper control is optional")

    def _get_obs(self) -> dict:
        captured_images = self.get_im()

        state_observation = {
            "tcp_pose": self.currpos,
            "tcp_vel": self.currvel,
            "gripper_pose": self.curr_gripper_pos,
            "tcp_force": self.currforce,
            "tcp_torque": self.currtorque,
        }

        return copy.deepcopy(dict(images=captured_images, state=state_observation))

    def get_target_pose(self):
        return self._TARGET_POSE
    
    def close(self):
        if hasattr(self, 'listener'):
            self.listener.stop()
        self.close_cameras()
        if self.display_image:
            self.img_queue.put(None)
            cv2.destroyAllWindows()
            self.displayer.join()