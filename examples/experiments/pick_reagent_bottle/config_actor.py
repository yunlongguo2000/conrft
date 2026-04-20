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
    CompletionRewardClassifierWrapper
)
from ur_env.envs.relative_env import RelativeFrame
from ur_env.envs.ur_env import URDefaultEnvConfig
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig
from experiments.pick_reagent_bottle.wrapper import InsertEnv, GripperPenaltyWrapper, ReGraspWrapper
import Pyro5.api

# =============================================
#         Local Environment Configurations
# =============================================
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
    IMAGE_CROP = {"wrist_1": lambda img: img[200:],
                  "side_policy_256": lambda img: img[:,200:1000]}
    
    TARGET_POSE = np.array([0.6531700760456013,-0.09959058807509374,0.03091148527145174, -3.14, 0, -1.57])
    RESET_POSE = np.array([0.557382193623261,-0.0381147682090665,0.08746918124935599, -3.14, 0, -1.57])
    ACTION_SCALE = np.array([0.08, 0.2, 1])
    RANDOM_RESET = True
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
    MAX_EPISODE_LENGTH = 180
    
# =============================================
#         Local Environment Configurations
# =============================================
@Pyro5.api.expose
def get_environment(train_cfg, fake_env=False, save_video=False, classifier=False, stack_obs_num=1):
    env = InsertEnv( fake_env=fake_env, save_video=save_video, config=EnvConfig())
    if not fake_env:
        # env = SpacemouseIntervention(env)
        env = KeyboardIntervention(env)
    env = RelativeFrame(env)
    env = Quat2EulerWrapper(env)
    env = SERLObsWrapper(env, proprio_keys=train_cfg["proprio_keys"])
    env = ChunkingWrapper(env, obs_horizon=stack_obs_num, act_exec_horizon=None)
    if classifier:
        env = CompletionRewardClassifierWrapper(env)
    if not fake_env:
        env = GripperPenaltyWrapper(env, penalty=-0.03)
        env = ReGraspWrapper(env)
    return env
