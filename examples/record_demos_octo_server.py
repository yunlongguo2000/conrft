import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
from tqdm import tqdm
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict
import copy
import pickle as pkl
import cv2
import json
import base64
import json
from pathlib import Path
from tqdm import tqdm
from datetime import datetime
from shutil import copy
import numpy as np
from copy import deepcopy
from io import BytesIO
from dataclasses import dataclass
from absl import app, flags
import time
import Pyro5.api
from experiments.mappings import CONFIG_MAPPING
from data_util import add_mc_returns_to_trajectory, add_embeddings_to_trajectory, add_next_embeddings_to_trajectory
import ipdb
from octo.model.octo_model import OctoModel

FLAGS = flags.FLAGS
flags.DEFINE_string("exp_name", "insert_test_tube", "Name of experiment corresponding to folder.")
flags.DEFINE_string("server_ip", "100.116.167.17", "server_ip.")
flags.DEFINE_string("server_port", "50003", "server_port.")
flags.DEFINE_integer("successes_needed", 30, "Number of successful demos to collect.")
flags.DEFINE_float("reward_scale", 1.0, "reward_scale ")
flags.DEFINE_float("reward_bias", 0.0, "reward_bias")

def main(_):
    uri = f"PYRO:server@{FLAGS.server_ip}:{FLAGS.server_port}"
    client_local = wait_for_local_server(uri)
    assert FLAGS.exp_name in CONFIG_MAPPING, 'Experiment folder not found.'

    # init server env
    Pyro5.api.Proxy(client_local.get_environment(FLAGS.exp_name, {"proprio_keys": ["tcp_pose", "tcp_vel", "tcp_force", "tcp_torque", "gripper_pose"]}, fake_env=False, save_video=False, classifier=True, stack_obs_num=2))

    output_root = Path(__file__).resolve().parent / "experiments" / FLAGS.exp_name / "results"
    os.makedirs(output_root, exist_ok=True)
    goal_image_path = Path(__file__).resolve().parent / "experiments" / FLAGS.exp_name / "goal_image.png"

    obs, _ = client_local.env_reset(options={"regrasp": False})
    warm_up(client_local)
    obs, _ = client_local.env_reset()
    print(obs.keys())
    print("Reset done")

    transitions = []
    success_count = 0
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)
    trajectory = []
    completion_rewards = []
    returns = 0

    while success_count < success_needed:
        start = time.time()
        actions = np.zeros(b64_to_numpy(client_local.env_action_space_sample()).shape)
        next_obs, rew, done, truncated, info = client_local.env_step(b64_to_numpy(actions).tolist())
        print(f"Env step time: {time.time() - start:.2f} seconds")
        returns += rew
        completion_rewards.append(rew)
        if "intervene_action" in info:
            actions = info["intervene_action"]
        transition = deepcopy(
            dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
                infos=info,
            )
        )
        obs = next_obs

        trajectory.append(transition)
        pbar.set_description(f"Return: {returns:.2f}")
        print(f"FPS: {1/(time.time()-start):.2f}, Reward: {rew:.4f}")
        if done:
            client_local.env_request(name="reset", param=True)
            trajectory, high_frame_list, left_frame_list, right_frame_list = process_trajectory(trajectory)
            if info["succeed"]:
                for transition in trajectory:
                    transitions.append(deepcopy(transition))
                success_count += 1
                pbar.update(1)
            trajectory = []
            completion_rewards = []
            returns = 0
            obs, _ = client_local.env_reset()

    if not os.path.exists("./demo_data"):
        os.makedirs("./demo_data")
    uuid = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = f"./demo_data/{FLAGS.exp_name}_{success_needed}_demos_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(transitions, f)
        print(f"saved {success_needed} demos to {file_name}")

def process_trajectory(trajectory):
    decoded_trajectory = []

    for t in trajectory:
        obs = b64_to_numpy(t["observations"])
        next_obs = b64_to_numpy(t["next_observations"])
        info = b64_to_numpy(t["infos"])
        actions = b64_to_numpy(t["actions"])

        decoded_transition = dict(
            observations=obs,
            actions=actions,
            next_observations=next_obs,
            rewards=t["rewards"],
            masks=t["masks"],
            dones=t["dones"],
            infos=info,
        )

        decoded_trajectory.append(decoded_transition)

    # 第一个 obs
    first_obs = decoded_trajectory[0]["observations"]

    # 所有 next_obs
    next_obs_list = [t["next_observations"] for t in decoded_trajectory]

    # 拼成完整序列（T+1）
    full_obs = [first_obs] + next_obs_list

    # 提取 frame
    high_frame_list = [obs['side_policy_256'][0] for obs in full_obs]
    left_frame_list = [obs['wrist_1'][0] for obs in full_obs]
    right_frame_list = [obs['wrist_1'][0] for obs in full_obs]

    return decoded_trajectory, high_frame_list, left_frame_list, right_frame_list

def b64_to_numpy(obj):
    if isinstance(obj, str):
        try:
            bytes_data = base64.b64decode(obj)
            return np.load(BytesIO(bytes_data), allow_pickle=False)
        except Exception:
            return obj
    elif isinstance(obj, dict):
        return {k: b64_to_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [b64_to_numpy(v) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(b64_to_numpy(v) for v in obj)
    else:
        return obj

def wait_for_local_server(uri, retry_interval=1):
    while True:
        try:
            client_local = Pyro5.api.Proxy(uri)
            client_local._pyroBind() 
            print("Server is online!")
            return client_local
        except Exception as e:
            print("Wait for local server...", e)
            time.sleep(retry_interval)

def warm_up(client_local):
    print("Starting warm up.")
    next_obs, reward, done, truncated, info = client_local.env_step(np.zeros(b64_to_numpy(client_local.env_action_space_sample()).shape).tolist())
    print("Warm up Finished.")

if __name__ == "__main__":
    import sys
    FLAGS(sys.argv)
    main(None)
    # app.run(main)

