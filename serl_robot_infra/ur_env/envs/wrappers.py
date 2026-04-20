from datetime import datetime
import time
from gymnasium import Env, spaces
import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
import os
import cv2
import json
from robo_dopamine.examples.inference import GRMInference, plot_video_reward, build_samples_json
from tqdm import tqdm
from pathlib import Path
import time
import ipdb
from typing import List
from tqdm import tqdm
from ur_env.spacemouse.spacemouse_expert import SpaceMouseExpert
from ur_env.keyboard.keyboard_expert import KeyboardExpert, DualKeyboardExpert
import requests
from scipy.spatial.transform import Rotation as R
from ur_env.envs.ur_env import UREnv
from typing import List
from pynput import keyboard
from shutil import copy
import threading
import queue

sigmoid = lambda x: 1 / (1 + np.exp(-x))

class HumanClassifierWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
    
    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        if done:
            while True:
                try:
                    rew = int(input("Success? (1/0)"))
                    assert rew == 0 or rew == 1
                    break
                except:
                    continue
        info['succeed'] = rew
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, info
    
class MultiCameraBinaryRewardClassifierWrapper(gym.Wrapper):
    """
    This wrapper uses the camera images to compute the reward,
    which is not part of the observation space
    """

    def __init__(self, env: Env, reward_classifier_func, target_hz = None):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.target_hz = target_hz
        # self.reward_add = False
        # def on_press(key):
        #     if key == keyboard.KeyCode.from_char('.'):
        #         self.reward_add = True
        #         print("===================== reward add ==========================")

        # listener = keyboard.Listener(
        #     on_press=on_press)
        # listener.start()

    def compute_reward(self, obs):
        if self.reward_classifier_func is not None:
            return self.reward_classifier_func(obs)
        return 0

    # def step(self, action):
    #     start_time = time.time()
    #     obs, rew, done, truncated, info = self.env.step(action)
    #     rew = self.compute_reward(obs)
    #     done = done or rew
    #     info['succeed'] = bool(rew)
    #     if self.target_hz is not None:
    #         time.sleep(max(0, 1/self.target_hz - (time.time() - start_time)))
            
    #     return obs, rew, done, truncated, info
    
    def step(self, action):
        start_time = time.time()
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        # if self.reward_add:
        #     rew += 1
        #     print(f"reward: {rew}")
        #     self.reward_add = False
        done = bool(rew > 2) or done
        info['succeed'] = bool(rew > 2)
        if self.target_hz is not None:
            time.sleep(max(0, 1/self.target_hz - (time.time() - start_time)))
            
        return obs, rew, done, truncated, info
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info['succeed'] = False
        return obs, info
    
"""多阶段二进制奖励包装器"""    
class MultiStageBinaryRewardClassifierWrapper(gym.Wrapper):
    def __init__(self, env: Env, reward_classifier_func: List[callable]):
        super().__init__(env)
        self.reward_classifier_func = reward_classifier_func
        self.received = [False] * len(reward_classifier_func)
    
    def compute_reward(self, obs):
        rewards = [0] * len(self.reward_classifier_func)
        for i, classifier_func in enumerate(self.reward_classifier_func):
            if self.received[i]:
                continue

            logit = classifier_func(obs).item()
            if sigmoid(logit) >= 0.75:
                self.received[i] = True
                rewards[i] = 1

        reward = sum(rewards)
        return reward

    def step(self, action):
        obs, rew, done, truncated, info = self.env.step(action)
        rew = self.compute_reward(obs)
        done = (done or all(self.received)) # either environment done or all rewards satisfied
        info['succeed'] = all(self.received)
        return obs, rew, done, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.received = [False] * len(self.reward_classifier_func)
        info['succeed'] = False
        return obs, info


class Quat2EulerWrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to euler angles
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )

    def observation(self, observation):
        # convert tcp pose from quat to euler
        tcp_pose = observation["state"]["tcp_pose"]
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        return observation


class Quat2R2Wrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to rotation matrix
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(9,)
        )

    def observation(self, observation):
        tcp_pose = observation["state"]["tcp_pose"]
        r = R.from_quat(tcp_pose[3:]).as_matrix()
        observation["state"]["tcp_pose"] = np.concatenate(
            (tcp_pose[:3], r[..., :2].flatten())
        )
        return observation


class DualQuat2EulerWrapper(gym.ObservationWrapper):
    """
    Convert the quaternion representation of the tcp pose to euler angles
    """

    def __init__(self, env: Env):
        super().__init__(env)
        assert env.observation_space["state"]["left/tcp_pose"].shape == (7,)
        assert env.observation_space["state"]["right/tcp_pose"].shape == (7,)
        # from xyz + quat to xyz + euler
        self.observation_space["state"]["left/tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )
        self.observation_space["state"]["right/tcp_pose"] = spaces.Box(
            -np.inf, np.inf, shape=(6,)
        )

    def observation(self, observation):
        # convert tcp pose from quat to euler
        tcp_pose = observation["state"]["left/tcp_pose"]
        observation["state"]["left/tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        tcp_pose = observation["state"]["right/tcp_pose"]
        observation["state"]["right/tcp_pose"] = np.concatenate(
            (tcp_pose[:3], R.from_quat(tcp_pose[3:]).as_euler("xyz"))
        )
        return observation
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.observation(obs), info

class GripperCloseEnv(gym.ActionWrapper):
    """
    Use this wrapper to task that requires the gripper to be closed
    """

    def __init__(self, env):
        super().__init__(env)
        ub = self.env.action_space
        assert ub.shape == (7,)
        self.action_space = Box(ub.low[:6], ub.high[:6])

    def action(self, action: np.ndarray) -> np.ndarray:
        new_action = np.zeros((7,), dtype=np.float32)
        new_action[:6] = action.copy()
        return new_action

    def step(self, action):
        new_action = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        if "intervene_action" in info:
            info["intervene_action"] = info["intervene_action"][:6]
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    
class SpacemouseIntervention(gym.ActionWrapper):
    def __init__(self, env, action_indices=None):
        super().__init__(env)

        self.gripper_enabled = True
        if self.action_space.shape == (6,):
            self.gripper_enabled = False

        self.expert = SpaceMouseExpert()
        self.left, self.right = False, False
        self.action_indices = action_indices

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        expert_a, buttons = self.expert.get_action()
        self.left, self.right = tuple(buttons)
        intervened = False
        
        if np.linalg.norm(expert_a) > 0.001:
            intervened = True

        if self.gripper_enabled:
            if self.left:  # close gripper
                gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif self.right:  # open gripper
                gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                gripper_action = np.zeros((1,))
            expert_a = np.concatenate((expert_a, gripper_action), axis=0)
            expert_a[:6] += np.random.uniform(-0.5, 0.5, size=6)

        if self.action_indices is not None:
            filtered_expert_a = np.zeros_like(expert_a)
            filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
            expert_a = filtered_expert_a

        if intervened:
            return expert_a, True

        return action, False

    def step(self, action):

        new_action, replaced = self.action(action)

        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["left"] = self.left
        info["right"] = self.right
        return obs, rew, done, truncated, info
    
class KeyboardIntervention(gym.ActionWrapper):
    def __init__(self, env, action_indices=None):
        super().__init__(env)

        self.gripper_enabled = True
        print("action_space",self.action_space.shape)
        # if self.action_space.shape == (6,):
        #     self.gripper_enabled = False

        self.expert = KeyboardExpert()
        print('start expert')
        self.left, self.right, self.stop = False, False, False
        self.action_indices = action_indices

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        expert_a, buttons = self.expert.get_action()
        # print("expert_a:", expert_a)
        self.left, self.right, self.stop = tuple(buttons)
        intervened = False
        if self.stop:
            intervened = True
            expert_a = np.zeros_like(expert_a)
        
        if np.linalg.norm(expert_a) > 0.001:
            intervened = True

        if self.gripper_enabled:
            if self.left:  # close gripper
                gripper_action = np.random.uniform(-1, -0.6, size=(1,))
                intervened = True
            elif self.right:  # open gripper
                gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                gripper_action = np.zeros((1,))
            expert_a = np.concatenate((expert_a, gripper_action), axis=0)
            # expert_a[:6] += np.random.uniform(-0.5, 0.5, size=6)

        if self.action_indices is not None:
            filtered_expert_a = np.zeros_like(expert_a)
            filtered_expert_a[self.action_indices] = expert_a[self.action_indices] 
            expert_a = filtered_expert_a

        if intervened:
            return expert_a, True

        return action, False

    def step(self, action):
        """
        Override the step method to include intervention logic.

        Args:
            action (np.ndarray): The action to be taken.

        Returns:
            Tuple: (observation, reward, done, truncated, info)
        """
        new_action, replaced = self.action(action)
        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["left"] = self.left
        info["right"] = self.right
        return obs, rew, done, truncated, info


class CombinedIntervention(gym.ActionWrapper):
    def __init__(self, env, action_indices=None):
        super().__init__(env)

        self.spacemouse_intervention = SpacemouseIntervention(env, action_indices)
        self.keyboard_intervention = KeyboardIntervention(env, action_indices)

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: combined intervention action if any; else, policy action
        """
        # Get actions from both interventions
        spacemouse_action, spacemouse_replaced = self.spacemouse_intervention.action(action)
        keyboard_action, keyboard_replaced = self.keyboard_intervention.action(action)

        # Determine which intervention to use
        if spacemouse_replaced and keyboard_replaced:
            # If both interventions are active, you can choose one or combine them
            # Here we choose to prioritize the spacemouse intervention
            return spacemouse_action, True
        elif spacemouse_replaced:
            return spacemouse_action, True
        elif keyboard_replaced:
            return keyboard_action, True
        else:
            return action, False

    def step(self, action):
        new_action, replaced = self.action(action)

        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["left"] = self.spacemouse_intervention.left or self.keyboard_intervention.left
        info["right"] = self.spacemouse_intervention.right or self.keyboard_intervention.right
        return obs, rew, done, truncated, info



class DualSpacemouseIntervention(gym.ActionWrapper):
    def __init__(self, env, action_indices=None, gripper_enabled=True):
        super().__init__(env)

        self.gripper_enabled = gripper_enabled

        self.expert = SpaceMouseExpert()
        self.left1, self.left2, self.right1, self.right2 = False, False, False, False
        self.action_indices = action_indices

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        intervened = False
        expert_a, buttons = self.expert.get_action()
        self.left1, self.left2, self.right1, self.right2 = tuple(buttons)


        if self.gripper_enabled:
            if self.left1:  # close gripper
                left_gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif self.left2:  # open gripper
                left_gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                left_gripper_action = np.zeros((1,))

            if self.right1:  # close gripper
                right_gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif self.right2:  # open gripper
                right_gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                right_gripper_action = np.zeros((1,))
            expert_a = np.concatenate(
                (expert_a[:6], left_gripper_action, expert_a[6:], right_gripper_action),
                axis=0,
            )

        if self.action_indices is not None:
            filtered_expert_a = np.zeros_like(expert_a)
            filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
            expert_a = filtered_expert_a

        if np.linalg.norm(expert_a) > 0.001:
            intervened = True

        if intervened:
            return expert_a, True
        return action, False

    def step(self, action):

        new_action, replaced = self.action(action)

        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["left1"] = self.left1
        info["left2"] = self.left2
        info["right1"] = self.right1
        info["right2"] = self.right2
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

class DualKeyboardIntervention(gym.ActionWrapper):
    def __init__(self, env, action_indices=None, gripper_enabled=True):
        super().__init__(env)

        self.gripper_enabled = gripper_enabled

        self.expert = DualKeyboardExpert()
        self.left1, self.left2, self.right1, self.right2 = False, False, False, False
        self.action_indices = action_indices

    def action(self, action: np.ndarray) -> np.ndarray:
        """
        Input:
        - action: policy action
        Output:
        - action: spacemouse action if nonezero; else, policy action
        """
        intervened = False
        expert_a, buttons = self.expert.get_action()
        print("dual_expert_a:", expert_a, buttons)
        self.left1, self.left2, self.right1, self.right2 = tuple(buttons)


        if self.gripper_enabled:
            if self.left1:  # close gripper
                left_gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif self.left2:  # open gripper
                left_gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                left_gripper_action = np.zeros((1,))

            if self.right1:  # close gripper
                right_gripper_action = np.random.uniform(-1, -0.9, size=(1,))
                intervened = True
            elif self.right2:  # open gripper
                right_gripper_action = np.random.uniform(0.9, 1, size=(1,))
                intervened = True
            else:
                right_gripper_action = np.zeros((1,))
            expert_a = np.concatenate(
                (expert_a[:6], left_gripper_action, expert_a[6:], right_gripper_action),
                axis=0,
            )

        # print("self.action_indices:",self.action_indices)
        if self.action_indices is not None:
            filtered_expert_a = np.zeros_like(expert_a)
            filtered_expert_a[self.action_indices] = expert_a[self.action_indices]
            expert_a = filtered_expert_a

        if np.linalg.norm(expert_a) > 0.001:
            intervened = True

        if intervened:
            return expert_a, True
        return action, False

    def step(self, action):

        new_action, replaced = self.action(action)

        obs, rew, done, truncated, info = self.env.step(new_action)
        if replaced:
            info["intervene_action"] = new_action
        info["left1"] = self.left1
        info["left2"] = self.left2
        info["right1"] = self.right1
        info["right2"] = self.right2
        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

class GripperPenaltyWrapper(gym.RewardWrapper):
    def __init__(self, env, penalty=0.1):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    def reward(self, reward: float, action) -> float:
        if (action[6] < -0.5 and self.last_gripper_pos > 0.95) or (
            action[6] > 0.5 and self.last_gripper_pos < 0.95
        ):
            return reward - self.penalty
        else:
            return reward

    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]
        reward = self.reward(reward, action)
        self.last_gripper_pos = observation["state"][0, 0]
        return observation, reward, terminated, truncated, info

class DualGripperPenaltyWrapper(gym.RewardWrapper):
    def __init__(self, env, penalty=0.1):
        super().__init__(env)
        assert env.action_space.shape == (14,)
        self.penalty = penalty
        self.last_gripper_pos_left = 0 #TODO: this assume gripper starts opened
        self.last_gripper_pos_right = 0 #TODO: this assume gripper starts opened
    
    def reward(self, reward: float, action) -> float:
        if (action[6] < -0.5 and self.last_gripper_pos_left==0):
            reward -= self.penalty
            self.last_gripper_pos_left = 1
        elif (action[6] > 0.5 and self.last_gripper_pos_left==1):
            reward -= self.penalty
            self.last_gripper_pos_left = 0
        if (action[13] < -0.5 and self.last_gripper_pos_right==0):
            reward -= self.penalty
            self.last_gripper_pos_right = 1
        elif (action[13] > 0.5 and self.last_gripper_pos_right==1):
            reward -= self.penalty
            self.last_gripper_pos_right = 0
        return reward
    
    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]
        reward = self.reward(reward, action)
        return observation, reward, terminated, truncated, info
    
class CompletionRewardClassifierWrapper(gym.Wrapper):
    """
    This wrapper uses the camera images to compute the reward,
    which is not part of the observation space
    """

    def __init__(self, env: Env, target_hz = None):
        super().__init__(env)
        self.target_hz = target_hz
        self.completion_reward = 0  # Reward for task completion
        self.done = False  # Track if the task is marked as done
        self.press = None
        def on_press(key):
            if key == keyboard.KeyCode.from_char('.'):
                now = time.time()
                # 如果之前按过，并且在时间窗口内 → 判定为双击
                if self.press is not None and (now - self.press < 0.5):
                    self.done = True
                    self.completion_reward = 1.0
                    print("===================== done ==========================")
                    self.press = None  # 重置，避免连续触发mm
                else:
                    # 记录第一次按下时间
                    self.press = now

        listener = keyboard.Listener(
            on_press=on_press)
        listener.start()

    def step(self, action):
        start_time = time.time()

        obs, rew, done_step, truncated, info = self.env.step(action)

        # 最终 done：step_done 优先，否则用 self.done
        done = done_step or self.done

        rew = self.completion_reward
        info['succeed'] = done

        if done:
            self.completion_reward = 0

        if self.target_hz is not None:
            time.sleep(max(0, 1 / self.target_hz - (time.time() - start_time)))

        return obs, rew, done, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info['succeed'] = False
        self.done = False
        return obs, info
    
# class RewardProcessor(gym.RewardWrapper):
#     def __init__(self, env, env_cfg, target_hz=None):
#         super().__init__(env)
#         self.env_cfg = env_cfg  # Ensure env_cfg is stored as an attribute of RewardProcessor
#         self._initialize(env_cfg)
#         self.target_hz = target_hz
#         self.model = GRMInference(str(env_cfg.weights_path))
#         self.model.online_run_pipeline = lambda *args, **kwargs: self.online_run_pipeline(*args, **kwargs)
#         self.done = False
#         self.result_queue = queue.Queue(maxsize=1)  # Thread-safe queue with max size 1
#         self.queue_lock = threading.Lock()  # Lock for synchronizing access to the queue
#         self.inference_thread = threading.Thread(target=self.run_inference_thread, daemon=True)
#         self.inference_thread.start()
#         self.step_last_time = time.time()  # Initialize step timing
#         self.completion_reward = 0  # Reward for task completion
#         self.previous_reward_flag = True  # Track the previous state of reward_flag

#         def on_press(key):
#             if key == keyboard.KeyCode.from_char('.'):
#                 self.done = True
#                 self.completion_reward = 1.0  # Set completion reward when intervention key is pressed
#                 print("===================== done ==========================")

#         listener = keyboard.Listener(on_press=on_press)
#         listener.start()

#     def _initialize(self, env_cfg):
#         """Initialize or reset variables related to the environment configuration."""
#         ts = datetime.now().strftime("%y-%m-%d-%H-%M-%S")
#         safe_task = env_cfg.TASK_INSTRUCTION.replace(" ", "_").replace("/", "_")
#         run_root = Path(env_cfg.OUTPUT_ROOT) / f"{ts}_{env_cfg.PREDICTION_MODE}_mode_{safe_task}"
#         cache_root = run_root / ".cache"
#         print(cache_root,"!!!!!!!!!!!!!!!!!!!!!!!!!!!")
#         os.makedirs(cache_root, exist_ok=True)
#         ref_end_path = cache_root / "ref_end.png"
#         copy(env_cfg.GOAL_IMAGE_PATH, ref_end_path)

#         CAM_DIRS = {}
#         for key in env_cfg.CAM_KEYS:
#             CAM_DIRS[key] = cache_root / key

#         self.all_results = []
#         self.frame_idx = 0
#         self.env_cfg.run_root = run_root
#         self.env_cfg.ref_end_path = ref_end_path
#         self.env_cfg.CAM_DIRS = CAM_DIRS

#     def run_inference_thread(self):
#         """Thread to run inference asynchronously."""
#         while True:
#             if self.env.unwrapped.cam_high_frames is not None:
#                 current_reward_flag = self.env.unwrapped.reward_flag

#                 # Trigger initialization only when reward_flag transitions from True to False
#                 if self.previous_reward_flag and not current_reward_flag:
#                     self._initialize(self.env_cfg)  # Reset variables

#                 if current_reward_flag:
#                     results = self.online_run_pipeline(
#                         cam_high_frames=self.env.unwrapped.cam_high_frames,
#                         cam_left_frames=self.env.unwrapped.cam_left_frames,
#                         cam_right_frames=self.env.unwrapped.cam_right_frames,
#                         run_root=str(self.env_cfg.run_root),
#                         task=self.env_cfg.TASK_INSTRUCTION,
#                         ref_end_path_str=str(self.env_cfg.ref_end_path),
#                         start_idx=self.frame_idx,
#                         frame_interval=self.env_cfg.FRAME_INTERVAL,
#                         eval_mode=self.env_cfg.PREDICTION_MODE,
#                         cam_dirs=self.env_cfg.CAM_DIRS,
#                     )
#                 else:
#                     results = [{"progress": 0.0, "hop": 0.0, "is_temporary": True}]  # Mark as temporary

#                 with self.queue_lock:  # Ensure thread-safe access
#                     if not self.result_queue.empty():
#                         self.result_queue.get()  # Remove the old result
#                     self.result_queue.put(results)  # Add the latest result

#                 # Update the previous_reward_flag state only after processing
#                 self.previous_reward_flag = current_reward_flag
#             else:
#                 time.sleep(0.1)  # Sleep briefly to avoid busy waiting when frames are not ready

#     def compute_reward(self):
#         """Fetch results from the queue and compute reward."""
#         while True:
#             with self.queue_lock:  # Ensure thread-safe access
#                 if not self.result_queue.empty():
#                     results = self.result_queue.get()  # Blocking fetch
#                     break
#             time.sleep(0.01)  # Avoid busy waiting

#         if "is_temporary" in results[0]:
#             return 0.0, 0.0, 0.0  # Return temporary result without saving

#         prev_prog = self.all_results[-1].get("progress", 0.0) if self.all_results else 0.0
#         results, curr_progress, hop = self.process_results(results, prev_prog, self.env_cfg.PREDICTION_MODE)
#         self.all_results.extend(results)
#         self.frame_idx += self.env_cfg.FRAME_INTERVAL
#         reward = self.completion_reward + hop
#         print(f"progress: {curr_progress:.4f}, hop: {hop:.4f}, reward: {reward:.4f}")
#         return curr_progress, hop, reward

#     def step(self, action):
#         start_time = time.time()
#         obs, rew, done, truncated, info = self.env.step(action)
#         progress, hop, reward = self.compute_reward()
#         rew = reward
#         done = self.done
#         if self.done:
#             self.completion_reward = 0.0
#         info['succeed'] = done

#         current_time = time.time()
#         elapsed_time = current_time - self.step_last_time
#         self.step_last_time = current_time
#         print(f"Step frequency: {1/elapsed_time:.2f} Hz")

#         if self.target_hz is not None:
#             time.sleep(max(0, 1/self.target_hz - (time.time() - start_time)))

#         return obs, rew, done, truncated, info

#     def reset(self, **kwargs):
#         self.done = False
#         obs, info = self.env.reset(**kwargs)
#         info['succeed'] = False
#         return obs, info

#     def save_results(self, start_idx=None, end_idx=None):
#         try:
#             clipped_results = self.all_results[start_idx:end_idx] if start_idx is not None and end_idx is not None else self.all_results
#         except IndexError:
#             print("Index out of range. Saving all results instead.")
#             clipped_results = self.all_results

#         result_path = os.path.join(self.env_cfg.run_root, "pred_vllm.json")
#         print(f"Saving results to {self.env_cfg.run_root}...")
#         with open(result_path, "w", encoding="utf-8") as f:
#             json.dump(clipped_results, f, indent=2, ensure_ascii=False)
#         if self.env_cfg.VISUALIZE:
#             plot_video_reward(Path(self.env_cfg.run_root))

#     def online_run_pipeline(self, cam_high_frames, cam_left_frames, cam_right_frames, run_root, task, ref_end_path_str, start_idx, frame_interval, eval_mode, cam_dirs):
#         """
#         Run inference on given frames.

#         Args:
#             cam_high_frames, cam_left_frames, cam_right_frames: Frame pairs (before, after).
#             run_root: Output directory.
#             task: Task description.
#             ref_end_path_str: Path to goal image.
#             start_idx: Starting frame index.
#             frame_interval: Frame interval.
#             eval_mode: Mode of evaluation ('incremental', 'forward', 'backward').
#             cam_dirs: Directories for saving frames.

#         Returns:
#             List of inference results.
#         """
#         valid_modes = ["incremental", "forward", "backward"]
#         if eval_mode not in valid_modes:
#             raise ValueError(f"Invalid eval_mode '{eval_mode}'. Must be one of {valid_modes}")

#         for d in cam_dirs.values():
#             os.makedirs(d, exist_ok=True)

#         for frames, key in zip([cam_high_frames, cam_left_frames, cam_right_frames], cam_dirs.keys()):
#             for idx, frame in enumerate(frames):
#                 frame_number = start_idx + idx * frame_interval
#                 frame_path = cam_dirs[key] / f"frame_{frame_number:06d}.png"

#                 if frame_path.exists():
#                     continue

#                 cv2.imwrite(str(frame_path), frame)

#         indices = {
#             "incremental": [start_idx, start_idx + frame_interval],
#             "forward": [0, start_idx + frame_interval],
#             "backward": [start_idx, start_idx + frame_interval],
#         }[eval_mode]

#         run_root = Path(run_root)  # Ensure run_root is a Path object
#         samples = build_samples_json(run_root, task, indices, ref_end_path_str, mode=eval_mode)
#         results = []
#         for i in range(0, len(samples), 1):
#             batch = samples[i : i + 1]
#             results.extend(self.model.inference_batch(batch))

#         return results

#     def process_results(self, results, prev_prog, prediction_mode):
#         """
#         Update progress based on results.

#         Args:
#             results (list): Inference results.
#             prev_prog (float): Previous progress.
#             prediction_mode (str): Mode of prediction.

#         Returns:
#             Updated results, progress, and hop.
#         """
#         raw = results[0].get("pred", "")
#         try:
#             val_str = raw.split("<score>")[-1].split("</score>")[0].replace("%", "").strip()
#             raw_score = max(-100.0, min(100.0, float(val_str))) / 100.0
#         except Exception:
#             print(f"[ERR] Failed to parse score: {raw}")
#             raw_score = 0.0

#         if prediction_mode == "incremental":
#             curr_progress = prev_prog + (1 - prev_prog) * raw_score if raw_score >= 0 else prev_prog + prev_prog * raw_score
#             hop = raw_score
#         elif prediction_mode == "forward":
#             curr_progress = raw_score
#             hop = curr_progress - prev_prog
#         elif prediction_mode == "backward":
#             curr_progress = 1.0 + raw_score
#             hop = curr_progress - prev_prog

#         results[0]["hop"] = hop
#         results[0]["progress"] = curr_progress

#         return results, curr_progress, hop
