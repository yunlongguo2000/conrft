"""Gym Interface for UR"""
import queue
import threading
import time
import numpy as np
import gymnasium as gym
import cv2
from multiprocessing import Process, Manager

class ImageDisplayer(threading.Thread):
    def __init__(self, queue):
        threading.Thread.__init__(self)
        self.queue = queue
        self.daemon = True  # make this a daemon thread

    def run(self):
        while True:
            img_array = self.queue.get()  # retrieve an image from the queue
            if img_array is None:  # None is our signal to exit
                break

            left_frame = np.concatenate(
                [cv2.resize(v, (256, 256)) for k, v in img_array.items() if "left" in k], axis=1
            )
            right_frame = np.concatenate(
                [cv2.resize(v, (256, 256)) for k, v in img_array.items() if "right" in k], axis=1
            )
            frame = np.concatenate([left_frame, right_frame], axis=1)

            cv2.imshow('Image', frame[..., ::-1])
            cv2.waitKey(1)


class DualUREnv(gym.Env):
    def __init__(
        self,
        env_left,
        env_right,
        display_images=True,
    ):

        self.env_left = env_left
        self.env_right = env_right

        # Action/Observation Space     6+6
        action_dim = len(self.env_left.action_space.low) + len(self.env_right.action_space.low)
        self.action_space = gym.spaces.Box(
            np.ones((action_dim,), dtype=np.float32) * -1,
            np.ones((action_dim,), dtype=np.float32),
        )
        image_dict = ({f"left/{key}": self.env_left.observation_space["images"][key] for key in self.env_left.observation_space["images"].keys()} | 
                        {f"right/{key}": self.env_right.observation_space["images"][key] for key in self.env_right.observation_space["images"].keys()})

        state_dict = ({f"left/{key}": self.env_left.observation_space["state"][key] for key in self.env_left.observation_space["state"].keys()} |
                        {f"right/{key}": self.env_right.observation_space["state"][key] for key in self.env_right.observation_space["state"].keys()})
        
        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(state_dict),
                "images": gym.spaces.Dict(image_dict)
            }
        )
        self.display_images = display_images
        if self.display_images:
            self.img_queue = queue.Queue()
            self.displayer = ImageDisplayer(self.img_queue)
            self.displayer.start()

    def step(self, action: np.ndarray) -> tuple:
        action_left = action[:len(action)//2]
        action_right = action[len(action)//2:]

        results1 = {}
        results2 = {}
        def step_env_left():
            # global ob_left, reward_left, done_left
            ob_l, reward_l, done_l, _, _ = self.env_left.step(action_left)
            results1["ob_left"] = ob_l
            results1["reward_left"] = reward_l
            results1["done_left"] = done_l

        def step_env_right():
            # global ob_right, reward_right, done_right
            ob_r, reward_r, done_r, _, _ = self.env_right.step(action_right)
            results2["ob_right"] = ob_r
            results2["reward_right"] = reward_r
            results2["done_right"] = done_r

        # Create threads for each function
        thread_left = threading.Thread(target=step_env_left)
        thread_right = threading.Thread(target=step_env_right)

        # Start the threads
        thread_left.start()
        thread_right.start()

        # Wait for both threads to complete
        thread_left.join()
        thread_right.join()
        ob = self.combine_obs(results1["ob_left"], results2["ob_right"])
        if self.display_images:
            self.img_queue.put(ob['images'])
        
        reward = int(results1["reward_left"] and results2["reward_right"])
        done = results1["done_left"] or results2["done_right"]
        return ob, reward, done, False, {}
        

    def reset(self, **kwargs):
        results1 = {}
        results2 = {}
        def reset_env_left():
            # global ob_left
            ob_l, _ = self.env_left.reset(**kwargs)
            results1["ob_left"] = ob_l

        def reset_env_right():
            # global ob_right
            ob_r, _ = self.env_right.reset(**kwargs)
            results2["ob_right"] = ob_r

        thread_left = threading.Thread(target=reset_env_left)
        thread_right = threading.Thread(target=reset_env_right)
        thread_left.start()
        thread_right.start()
        thread_left.join()
        thread_right.join()

        ob = self.combine_obs(results1["ob_left"], results2["ob_right"])
        return ob, {}
    
    def combine_obs(self, ob_left, ob_right):
        left_images = {f"left/{key}": ob_left["images"][key] for key in ob_left["images"].keys()}
        right_images = {f"right/{key}": ob_right["images"][key] for key in ob_right["images"].keys()}
        left_state = {f"left/{key}": ob_left["state"][key] for key in ob_left["state"].keys()}
        right_state = {f"right/{key}": ob_right["state"][key] for key in ob_right["state"].keys()}
        ob = {
                "state": left_state | right_state,
                "images": left_images | right_images
            }
        return ob
