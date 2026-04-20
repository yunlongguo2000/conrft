import Pyro5.api
import gymnasium as gym
import copy
import time
from ur_env.utils.rotations import euler_2_quat
from scipy.spatial.transform import Rotation as R
import numpy as np
import requests
from pynput import keyboard

from ur_env.envs.ur_env import UREnv

class InsertEnv(UREnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.should_regrasp = False
        self.flag = False
        # def on_press(key):
        #     if key == keyboard.KeyCode.from_char('m'):
        #         self.should_regrasp = not self.should_regrasp

        # listener = keyboard.Listener(
        #     on_press=on_press)
        # listener.start()
        self.curr_path_length = 0

        # def on_press(key):
        #     if str(key) == "Key.f1":
        #         self.should_regrasp = True

        # listener = keyboard.Listener(
        #     on_press=on_press)
        # listener.start()

    def go_to_reset(self, joint_reset=False):
        """
        Move to the rest position defined in base class.
        Add a small z offset before going to rest to avoid collision with object.
        """        
        # use compliance mode for coupled reset
        self._update_currpos()
        self._send_pos_command(self.currpos)
        time.sleep(0.3)
        requests.post(self.url + "update_param", json=self.config.PRECISION_PARAM)

        # pull up
        self._update_currpos()
        reset_pose = copy.deepcopy(self.resetpos)
        # reset_pose[2] = self.resetpos[2] + 0.04
        self.interpolate_move(reset_pose, timeout=1)

        # perform joint reset if needed
        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)

        # perform Cartesian reset
        if self.randomreset:  # randomize reset position in xy plane
            reset_pose = self.resetpos.copy()
            reset_pose[:3] += np.random.uniform(
                -self.random_xy_range, self.random_xy_range, (3,)
            )
            euler_random = self._RESET_POSE[3:].copy()
            euler_random[-1] += np.random.uniform(
                -self.random_rz_range, self.random_rz_range
            )
            reset_pose[3:] = euler_2_quat(euler_random)
            self._send_pos_command(reset_pose)
        else:
            reset_pose = self.resetpos.copy()
            self._send_pos_command(reset_pose)
        time.sleep(0.5)

        # Change to compliance mode
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)

    def request(self, name, param: bool):
        requests.post(self.url + name, json={name: param})

    def reset(self, joint_reset=False, **kwargs):
        
        self.last_gripper_act = time.time()
        if self.save_video:
            self.save_video_recording()

        self._recover()
        requests.post(self.url + "open_gripper")
        time.sleep(0.5)
        self.request(name="reset", param=False)
        self.request(name="running", param=False)
        super().go_to_reset()
        self.request(name="running", param=True)
        self._recover()
        self.curr_path_length = 0

        self._update_currpos()
        obs = self._get_obs()
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)
        self.terminate = False
        print("Environment reset Done.")
        return obs, {}
    
@Pyro5.api.expose
class ReGraspWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.should_regrasp = False
        self.flag = False
        def on_press(key):
            if key == keyboard.KeyCode.from_char('m'):
                self.should_regrasp = False

        listener = keyboard.Listener(
            on_press=on_press)
        listener.start()

    def go_to_reset(self, joint_reset=False):
        """
        Move to the rest position defined in base class.
        Add a small z offset before going to rest to avoid collision with object.
        """        
        # use compliance mode for coupled reset
        self._update_currpos()
        self._send_pos_command(self.currpos)
        time.sleep(0.3)
        requests.post(self.url + "update_param", json=self.config.PRECISION_PARAM)

        # pull up
        self._update_currpos()
        reset_pose = copy.deepcopy(self.resetpos)
        # reset_pose[2] = self.resetpos[2] + 0.04
        self.interpolate_move(reset_pose, timeout=1)

        # perform joint reset if needed
        if joint_reset:
            print("JOINT RESET")
            requests.post(self.url + "jointreset")
            time.sleep(0.5)

        # perform Cartesian reset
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
            self._send_pos_command(reset_pose)
        else:
            reset_pose = self.resetpos.copy()
            self._send_pos_command(reset_pose)
        time.sleep(0.5)

        # Change to compliance mode
        requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)

    def request(self, name, param: bool):
        requests.post(self.url + name, json={name: param})

    def wait_for_adjust_pose(self):
        while True:
            if not self.should_regrasp:
                break
            self.step(np.zeros(7))
        
    def regrasp(self):
        print("adjust pose for regrasping")

        self.wait_for_adjust_pose()
        print("adjust pose finished")
        self.should_regrasp = True

        requests.post(self.url + "close_gripper")
        time.sleep(1.5)
        requests.post(self.url + "regrasp")
        print("adjust pose for reset")
        self.wait_for_adjust_pose()
        print("adjust pose for reset finished")
        
    def reset(self, joint_reset=False, **kwargs):
        self.env.unwrapped.reward_flag = False
        options = kwargs.get("options")
        if options is None:
            options = {}

        regrasp = options.get("regrasp", True)

        if self.should_regrasp:
            self.request(name="reset", param=False)
            self.request(name="running", param=False)
            self.regrasp()

        obs, dict = self.env.reset(**kwargs)
        if regrasp:
            self.should_regrasp = True

        self.env.unwrapped.reward_flag = True
        return obs, dict
    
class GripperPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=-0.05):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = self.unwrapped.curr_gripper_pos
        # self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        action = copy.deepcopy(action)
        grasp_action = action[..., -1]
        grasp_action = np.where(grasp_action > 0.5, 1, np.where(grasp_action < -0.5, -1, 0))
        action[..., -1] = grasp_action
        
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]

        if (action[-1] < -0.5 and self.last_gripper_pos > 500) or (
            action[-1] > 0.5 and self.last_gripper_pos < 500
        ):
            info["grasp_penalty"] = self.penalty
        else:
            info["grasp_penalty"] = 0.0
        self.last_gripper_pos = observation["state"][0, 0]
        # reward += info["grasp_penalty"]
        # if info["grasp_penalty"] != 0.0:
            # print(f"reward: {reward}, grasp_penalty: {info['grasp_penalty']}")
        return observation, reward, terminated, truncated, info
    
    