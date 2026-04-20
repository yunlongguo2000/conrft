import os
import jax
import numpy as np
import jax.numpy as jnp
from pathlib import Path
from ur_env.envs.wrappers import (
    Quat2EulerWrapper,
    SpacemouseIntervention,
    KeyboardIntervention,
    MultiCameraBinaryRewardClassifierWrapper,
    # RewardProcessor
)
from shutil import copy
from datetime import datetime
from ur_env.envs.relative_env import RelativeFrame
from ur_env.envs.ur_env import URDefaultEnvConfig
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig
from experiments.pick_reagent_bottle.wrapper import InsertEnv, GripperPenaltyWrapper, ReGraspWrapper
import Pyro5.api

class EnvConfig(URDefaultEnvConfig):
    SERVER_URL: str = "http://127.0.0.1:5001/"
    REALSENSE_CAMERAS = {
            "wrist_1": {
            "serial_number": "944622073455",
            "dim": (1280, 720),
            "exposure": 40000,
        },
        "side_policy_256": {
            "serial_number": "213522072373",
            "dim": (1280, 720),
            "exposure": 40000,
        },
    }
    # IMAGE_CROP = {"wrist_1": lambda img: img[200:],
    #               "side_policy_256": lambda img: img[:,200:1000]}
    IMAGE_CROP = {"wrist_1": lambda img: img[:],
                "side_policy_256": lambda img: img[:, 200:1000]}
    TARGET_POSE = np.array([0.6531700760456013,-0.09959058807509374,0.03091148527145174, -3.14, 0, -1.57])
    RESET_POSE = np.array([0.557382193623261,-0.0381147682090665,0.08746918124935599, -3.14, 0, -1.57])
    ACTION_SCALE = np.array([0.08, 0.2, 1])
    RANDOM_RESET = False
    DISPLAY_IMAGE = True
    REWARD_THRESHOLD = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.01])
    RANDOM_XY_RANGE = 0.01
    RANDOM_RZ_RANGE = 0.01
    ABS_POSE_LIMIT_HIGH = TARGET_POSE + np.array([0.3, 0.03, 0.02, 0.01, 0.01, 0.3])
    ABS_POSE_LIMIT_LOW = TARGET_POSE - np.array([0.03, 0.05, 0.05, 0.01, 0.01, 0.3])
    COMPLIANCE_PARAM = {
        "translational_stiffness": 2000,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0,
        "translational_clip_x": 0.008,
        "translational_clip_y": 0.005, 
        "translational_clip_z": 0.005,
        "translational_clip_neg_x": 0.008,
        "translational_clip_neg_y": 0.005,
        "translational_clip_neg_z": 0.005, 
        "rotational_clip_x": 0.02,
        "rotational_clip_y": 0.02,
        "rotational_clip_z": 0.02,
        "rotational_clip_neg_x": 0.02,
        "rotational_clip_neg_y": 0.02,
        "rotational_clip_neg_z": 0.02, 
        "rotational_Ki": 0,
    }  # for normal operation other than reset procedure
    PRECISION_PARAM = {
        "translational_stiffness": 2000,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0.0,
        "translational_clip_x": 0.01,
        "translational_clip_y": 0.01,
        "translational_clip_z": 0.01,
        "translational_clip_neg_x": 0.01,
        "translational_clip_neg_y": 0.01,
        "translational_clip_neg_z": 0.01,
        "rotational_clip_x": 0.03,
        "rotational_clip_y": 0.03,
        "rotational_clip_z": 0.03,
        "rotational_clip_neg_x": 0.03,
        "rotational_clip_neg_y": 0.03,
        "rotational_clip_neg_z": 0.03,
        "rotational_Ki": 0.0,
    }  # only for reset procedure
    MAX_EPISODE_LENGTH = 50000

    # reward 
    TASK_INSTRUCTION = "Pick up the reagent bottle and insert it into the rack."
    OUTPUT_ROOT = Path(__file__).parent / "results"
    GOAL_IMAGE_PATH = Path(__file__).parent / "image/goal_image.png"
    PREDICTION_MODE = "forward"
    weights_path = Path(__file__).parent / "weights/Robo-Dopamine-GRM-2.0-4B-Preview"
    FRAME_INTERVAL = 1
    VISUALIZE = True
    CAM_KEYS = ['cam_high', 'cam_left_wrist', 'cam_right_wrist']

class TrainConfig(DefaultTrainingConfig):
    image_keys = ["wrist_1", "side_policy_256"]
    classifier_keys = ["wrist_1","side_policy_256"]
    proprio_keys = ["tcp_pose", "tcp_vel", "tcp_force", "tcp_torque", "gripper_pose"]
    checkpoint_period = 2000
    cta_ratio = 2
    random_steps = 0
    discount = 0.98
    buffer_period = 1000
    log_period = 10
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-learned-gripper" # "single-arm-fixed-gripper"
    reward_neg = -0.01
    task_desc = "Pick up the reagent bottle and insert it into the rack."
    octo_path = str(Path("~/conrft/examples/octo-small").expanduser())

    def get_environment(self, fake_env=False, save_video=False, classifier=False, stack_obs_num=1):
        env_cfg = EnvConfig()
        env = InsertEnv(fake_env=fake_env, save_video=save_video, config=env_cfg)
        if not fake_env:
            # env = SpacemouseIntervention(env)
            env = KeyboardIntervention(env)
        env = RelativeFrame(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=stack_obs_num, act_exec_horizon=None)
        # if classifier:
            # env = RewardProcessor(env, env_cfg)
        if not fake_env:
            env = GripperPenaltyWrapper(env, penalty=-0.03)
            env = ReGraspWrapper(env)
        return env
