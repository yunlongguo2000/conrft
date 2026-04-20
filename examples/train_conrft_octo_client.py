#!/usr/bin/env python3
import glob
import time
import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm
from typing import Dict
from absl import app, flags
from flax.training import checkpoints
from flax.core import frozen_dict
import os
from datetime import datetime
import copy
import sys
import cv2
import json
import base64
from io import BytesIO
import Pyro5.api
from dataclasses import dataclass
from pathlib import Path
from shutil import copy
from copy import deepcopy
from dataclasses import dataclass, field
import pickle as pkl
from robo_dopamine.examples.inference import GRMInference, plot_video_reward, build_samples_json, make_sample_indices_by_interval
# from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics
from natsort import natsorted

# from serl_launcher.agents.continuous.conrft_single_octo_cp import ConrftCPOctoAgentSingleArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from data_util import add_mc_returns_to_trajectory, add_next_embeddings_to_trajectory

# from serl_launcher.utils.launcher import (
#     make_conrft_octo_cp_pixel_agent_single_arm,
#     make_trainer_config,
#     make_wandb_logger,
# )
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING

from octo.model.octo_model import OctoModel

FLAGS = flags.FLAGS
ACTOR_START = False
GET_NETWORK_NUM = 0
flags.DEFINE_string(
    "exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_string("server_ip", "192.168.203.128", "IP address of the server.")
flags.DEFINE_string("server_port", "5000", "Port of the server.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer("eval_checkpoint_step", 0,
                     "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 20, "Number of trajectories to evaluate.")

# flags.DEFINE_float("gamma", 0.95, "return discount")
flags.DEFINE_float("reward_neg", 0.0, "reward_neg for spase reward envs")
flags.DEFINE_float("reward_scale", 1.0, "reward_scale ")
flags.DEFINE_float("reward_bias", 0.0, "reward_bias")
flags.DEFINE_float("q_weight", 0.1, "q_weight ")
flags.DEFINE_float("bc_weight", 1.0, "bc_weight")

flags.DEFINE_integer("pretrain_steps", 2000, "Number of pretrain steps.")

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging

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

FLAGS(sys.argv)
train_cls = CONFIG_MAPPING[FLAGS.exp_name].TrainConfig
config = train_cls()
if FLAGS.actor:
    print("Start GRMInference model Initialization")
    grm_model = GRMInference(config.weight_path, gpu_memory_utilization=0.5)
    print("=========== GRMInference model Initialization done ===========")
from serl_launcher.agents.continuous.conrft_single_octo_cp import ConrftCPOctoAgentSingleArm
from serl_launcher.utils.launcher import (
    make_conrft_octo_cp_pixel_agent_single_arm,
    make_trainer_config,
    make_wandb_logger,
)
devices = jax.local_devices()
print("Available devices:", devices)
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)

def warm_up(agent, client_local, obs, tasks, sampling_rng):
    print("Starting warm up.")
    sampling_rng, key = jax.random.split(sampling_rng)
    actions, _ = agent.sample_actions(
        observations=jax.device_put(obs),
        tasks=jax.device_put(tasks),
        argmax=False,
        seed=key
    )
    actions = np.asarray(jax.device_get(actions))
    next_obs, reward, done, truncated, info = client_local.env_step(b64_to_numpy(actions).tolist())
    print("Warm up Finished.")

def print_green(x):
    return print("\033[92m {}\033[00m".format(x))

##############################################################################

def actor(tasks, agent, data_store, intvn_data_store, client_local, sampling_rng, discount, grm_model, output_root, goal_image_path):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    """
    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []
        episode_length_list = []

        ckpt = checkpoints.restore_checkpoint(
            FLAGS.checkpoint_path,
            agent.state,
            step=FLAGS.eval_checkpoint_step,
        )
        agent = agent.replace(state=ckpt)

        for episode in range(FLAGS.eval_n_trajs):
            obs, _ = client_local.env.reset()
            obs = b64_to_numpy(obs)
            done = False
            start_time = time.time()
            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions, _ = agent.sample_actions(
                    observations=jax.device_put(obs),
                    tasks=jax.device_put(tasks),
                    argmax=False,
                    seed=key
                )
                actions = np.asarray(jax.device_get(actions))
                start = time.time()
                next_obs, reward, done, truncated, info = client_local.env_step(b64_to_numpy(actions).tolist())
                # print(f"Step time: {time.time() - start:.2f} seconds")
                next_obs = b64_to_numpy(next_obs)
                info = b64_to_numpy(info)
                obs = next_obs

                if done:
                    if reward > 0:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        episode_length_list.append(info["episode"]["l"])
                        print(dt)
                        print(info["episode"]["l"])

                    success_counter += 1 if reward > 0 else 0
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average episode length: {np.mean(episode_length_list)}")
        print(f"average time: {np.mean(time_list)}")
        return  # after done eval, return and exit

    start_step = (
        int(os.path.basename(natsorted(glob.glob(os.path.join(
            FLAGS.checkpoint_path, "buffer/*.pkl")))[-1])[12:-4]) + 1
        if FLAGS.checkpoint_path and os.path.exists(os.path.join(FLAGS.checkpoint_path, "buffer"))
        else 0
    )

    datastore_dict = {
        "actor_env": data_store,
        "actor_env_intvn": intvn_data_store,
    }

    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_stores=datastore_dict,
        wait_for_server=True,
        timeout_ms=3000,
    )

    # Function to update the agent with new params
    def update_params(params):
        nonlocal agent
        global GET_NETWORK_NUM
        GET_NETWORK_NUM += 1
        print(f"Get updated params from learner {GET_NETWORK_NUM} times !!!!!!!!!!!!!!!!!!!!")
        agent = agent.replace(state=agent.state.replace(params=params))
        global ACTOR_START
        ACTOR_START = True

    client.recv_network_callback(update_params)

    transitions = []
    demo_transitions = []
    obs, _ = client_local.env_reset(options={"regrasp": False})
    warm_up(agent, client_local, b64_to_numpy(obs), tasks, sampling_rng)
    obs, _ = client_local.env_reset()
    # obs = b64_to_numpy(obs)
    print("Reset done")
    done = False

    # training loop
    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0
    trajectory = []
    completion_rewards = []
    step_count = 0
    pbar = tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
    for step in pbar:
        start = time.time()
        timer.tick("total")
        with timer.context("sample_actions"):
            if step < config.random_steps:
                actions = client_local.env_action_space_sample()
                actions = b64_to_numpy(actions)
            else:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions, action_embeddings = agent.sample_actions(
                    observations=jax.device_put(b64_to_numpy(obs)),
                    tasks=jax.device_put(tasks),
                    seed=key,
                    argmax=False,
                )
                actions = np.asarray(jax.device_get(actions))

        # Step environment
        with timer.context("step_env"):
            next_obs, reward, done, truncated, info = client_local.env_step(actions.tolist())
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right")

            # override the action with the intervention action
            if "intervene_action" in info:
                actions = info.pop("intervene_action")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                already_intervened = True
            else:
                already_intervened = False

            running_return += reward
            completion_rewards.append(reward)
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done,
                intervened=already_intervened,
                embeddings=action_embeddings,
            )
            if 'grasp_penalty' in info:
                transition['grasp_penalty'] = info['grasp_penalty']
                print(f"grasp_penalty: {info['grasp_penalty']}")
            trajectory.append(transition)
            obs = next_obs
            print(f"FPS: {1/(time.time()-start):.2f}, Reward: {reward:.4f}")
            if done or truncated:
                step_count += 1
                print(f"Episode done count: {step_count}")
                client_local.env_request(name="reset", param=True)
                trajectory, high_frame_list, left_frame_list, right_frame_list = process_trajectory(trajectory)
                rew_cfg = RewardConfig(gamma=config.discount, task_instruction=config.task_desc, output_root=output_root, goal_image_path=goal_image_path, frame_interval=config.frame_interval, batch_size=config.batch_dopamine, visualize=config.visualize, only_vis_avg=config.only_vis_avg)
                avg_reward = inference_reward(
                    model=grm_model,
                    cam_high_frames=high_frame_list,
                    cam_left_frames=left_frame_list,
                    cam_right_frames=right_frame_list,
                    run_roots=rew_cfg.run_roots,
                    cam_dirs_map=rew_cfg.cam_dirs_map,
                    ref_end_map=rew_cfg.ref_end_map,
                    task=rew_cfg.task_instruction,
                    frame_interval=rew_cfg.frame_interval,
                    batch_size=rew_cfg.batch_size,
                    visualize=rew_cfg.visualize,
                    only_vis_avg=rew_cfg.only_vis_avg,
                    gamma=rew_cfg.gamma,
                    completion_reward=completion_rewards
                )
                # Update rewards in trajectory with avg_reward
                if len(avg_reward) != len(trajectory):
                    raise ValueError("Length of avg_reward does not match the length of trajectory.")
                for i, transition in enumerate(trajectory):
                    transition["rewards"] = avg_reward[i]
                trajectory = add_mc_returns_to_trajectory(trajectory, discount,
                                                          FLAGS.reward_scale, FLAGS.reward_bias, FLAGS.reward_neg, is_sparse_reward=False
                                                          )
                trajectory = add_next_embeddings_to_trajectory(trajectory)
                for transition in trajectory:
                    data_store.insert(transition)
                    transitions.append(deepcopy(transition))
                    if transition['intervened']:
                        intvn_data_store.insert(transition)
                        demo_transitions.append(deepcopy(transition))

                info = b64_to_numpy(info)
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                info["episode"]["succeed"] = int(info['succeed'])
                info["episode"]["total_steps"] = step
                # send stats to the learner to log
                stats = {"environment": info}
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                client.update()
                trajectory = []
                completion_rewards = []
                obs, _ = client_local.env_reset()
                # obs = b64_to_numpy(obs)

        if step > 0 and config.buffer_period > 0 and step % config.buffer_period == 0:
            # dump to pickle file
            buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
            demo_buffer_path = os.path.join(
                FLAGS.checkpoint_path, "demo_buffer")
            if not os.path.exists(buffer_path):
                os.makedirs(buffer_path)
            if not os.path.exists(demo_buffer_path):
                os.makedirs(demo_buffer_path)
            with open(os.path.join(buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                pkl.dump(transitions, f)
                transitions = []
            with open(
                os.path.join(demo_buffer_path, f"transitions_{step}.pkl"), "wb"
            ) as f:
                pkl.dump(demo_transitions, f)
                demo_transitions = []

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


##############################################################################


def learner(rng, tasks, agent, replay_buffer, demo_buffer, wandb_logger=None):
    """
    The learner loop, which runs when "--learner" is set to True.
    """
    start_step = (
        int(os.path.basename(checkpoints.latest_checkpoint(
            FLAGS.checkpoint_path))[11:]) + 1
        if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        else 0
    )
    step = start_step
    online_start_step = start_step

    def stats_callback(type: str, payload: dict) -> dict:
        """Callback for when server receives stats request."""
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}  # not expecting a response

    # Create server
    server = TrainerServer(make_trainer_config(),
                           request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", demo_buffer)
    server.start(threaded=True)

    train_critic_networks_to_update = frozenset({"critic"})
    train_actor_networks_to_update = frozenset({"actor"})
    train_networks_to_update = frozenset({"critic", "actor"})

    def create_batch_tasks(data_dict, batch_size):
        batch_dict = {}
        for key, value in data_dict.items():
            if isinstance(value, dict):  # Handling nested dictionary (e.g., language_instruction)
                batch_dict[key] = {k: np.tile(
                    v, (batch_size, *([1] * (v.ndim - 1)))) for k, v in value.items()}
            else:
                # For non-dictionary values, repeat along batch dimension (axis=0)
                batch_dict[key] = np.tile(
                    value, (batch_size, *([1] * (value.ndim - 1))))  # Repeat along axis 0

        return batch_dict

    # Pretrain the model with the demo data
    if step < FLAGS.pretrain_steps:
        print_green("Pretraining the model with demo data")
        for step in tqdm(range(start_step, FLAGS.pretrain_steps + 1), desc="pretraining"):
            for _ in range(config.cta_ratio - 1):
                batch = next(demo_buffer.get_iterator(
                    sample_args={"batch_size": config.batch_size,
                                 "pack_obs": True, },
                    device=sharding.replicate(),
                ))

                batch = {
                    **batch,
                    "tasks": create_batch_tasks(tasks, config.batch_size),
                }
                batch = frozen_dict.freeze(batch)
                agent, critics_info = agent.update_calql(
                    batch, networks_to_update=train_critic_networks_to_update,)

            batch = next(demo_buffer.get_iterator(
                sample_args={"batch_size": config.batch_size,
                             "pack_obs": True, },
                device=sharding.replicate(),
            ))

            batch = {
                **batch,
                "tasks": create_batch_tasks(tasks, config.batch_size),
            }
            batch = frozen_dict.freeze(batch)

            agent, update_info = agent.update_calql(
                batch, networks_to_update=train_networks_to_update,)

            if step % config.log_period == 0 and wandb_logger:
                wandb_logger.log(update_info, step=step)

            if (step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0):
                checkpoints.save_checkpoint(
                    FLAGS.checkpoint_path, agent.state, step=step, keep=100)

        print_green("Pretraining done")
        return  # after pretraining, return and exit
    else:
        print_green(
            "Existing pretrained checkpoint model found. Skipping pretraining")

    agent = jax.block_until_ready(agent)
    server.publish_network(agent.state.params)
    print(f"publish network step: {step}")
    
    # Loop to wait until replay_buffer is filled
    pbar = tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )

    while len(replay_buffer) < config.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
    pbar.close()

    # send the initial network to the actor
    server.publish_network(agent.state.params)
    print(f"publish network step: {step}")
    print_green("sent initial network to actor")

    # 50/50 sampling from RLPD, half from demo and half from online experience
    replay_iterator = replay_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs": True, },
        device=sharding.replicate(),
    )
    demo_iterator = demo_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs": True, },
        device=sharding.replicate(),
    )

    # wait till the replay buffer is filled with enough data
    timer = Timer()

    # Start online training after offline pretraining
    online_start_step = FLAGS.pretrain_steps + \
        1 if online_start_step < FLAGS.pretrain_steps else online_start_step
    for step in tqdm(range(online_start_step, config.max_steps), dynamic_ncols=True, desc="learner"):
        print(len(replay_buffer), len(demo_buffer))
        # run n-1 critic updates and 1 critic + actor update.
        # This makes training on GPU faster by reducing the large batch transfer time from CPU to GPU
        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)
                demo_batch = next(demo_iterator)
                batch = concat_batches(batch, demo_batch, axis=0)

                batch = {
                    **batch,
                    "tasks": create_batch_tasks(tasks, config.batch_size),
                }
            batch = frozen_dict.freeze(batch)

            with timer.context("train_critics"):
                agent, critics_info = agent.update_ql(
                    batch, networks_to_update=train_critic_networks_to_update,)

        with timer.context("train"):
            batch = next(replay_iterator)
            demo_batch = next(demo_iterator)
            batch = concat_batches(batch, demo_batch, axis=0)
            batch = {
                **batch,
                "tasks": create_batch_tasks(tasks, config.batch_size),
            }
            batch = frozen_dict.freeze(batch)
            agent, update_info = agent.update_ql(
                batch, networks_to_update=train_networks_to_update,)
        # publish the updated network
        if step > 0 and step % (config.steps_per_update) == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network(agent.state.params)
            print(f"publish network step: {step}")

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (step > 0 and config.checkpoint_period and step % config.checkpoint_period == 0):
            checkpoints.save_checkpoint(
                FLAGS.checkpoint_path, agent.state, step=step, keep=100)


##############################################################################


def main(_):
    if FLAGS.actor:
        uri = f"PYRO:server@{FLAGS.server_ip}:{FLAGS.server_port}"
        client_local = wait_for_local_server(uri)

    # global config
    # train_cls = CONFIG_MAPPING[FLAGS.exp_name].TrainConfig
    # config = train_cls()

    assert config.batch_size % num_devices == 0
    # seed
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    if FLAGS.actor:
        env = Pyro5.api.Proxy(client_local.get_environment(FLAGS.exp_name, dict(train_cls.__dict__),
            fake_env=FLAGS.learner, save_video=FLAGS.eval_checkpoint_step, classifier=True, stack_obs_num=2))
    elif FLAGS.learner:
        env = CONFIG_MAPPING[FLAGS.exp_name].get_environment(dict(train_cls.__dict__), fake_env=FLAGS.learner, save_video=False, classifier=True, stack_obs_num=2)
    # env = RecordEpisodeStatistics(env)

    FLAGS.reward_neg = config.reward_neg

    rng, sampling_rng = jax.random.split(rng)

    # print("Start GRMInference model Initialization")
    # grm_model = GRMInference(config.weight_path, gpu_memory_utilization=0.5)
    # print("=========== GRMInference model Initialization done ===========")
    output_root = Path(__file__).resolve().parent / "experiments" / FLAGS.exp_name / "results"
    os.makedirs(output_root, exist_ok=True)
    goal_image_path = Path(__file__).resolve().parent / "experiments" / FLAGS.exp_name / "goal_image.png"


    print("Start Octo model Initialization")
    octo_model = OctoModel.load_pretrained(config.octo_path)
    tasks = octo_model.create_tasks(texts=[config.task_desc])
    print("=========== Octo model Initialization done ===========")
    print(f"config.discount: {config.discount}")

    if config.setup_mode == 'single-arm-fixed-gripper':
        agent: ConrftCPOctoAgentSingleArm = make_conrft_octo_cp_pixel_agent_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample() if FLAGS.learner else b64_to_numpy(client_local.env_observation_space_sample()),
            sample_action=env.action_space.sample() if FLAGS.learner else b64_to_numpy(client_local.env_action_space_sample()),
            sample_tasks=tasks,
            octo_model=octo_model,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            fix_gripper=True,
            q_weight=FLAGS.q_weight,
            bc_weight=FLAGS.bc_weight,
        )
        include_grasp_penalty = False
        include_octo_embeddings = True
        include_mc_returns = True
    elif config.setup_mode == 'single-arm-learned-gripper':
        agent: ConrftCPOctoAgentSingleArm = make_conrft_octo_cp_pixel_agent_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample() if FLAGS.learner else b64_to_numpy(client_local.env_observation_space_sample()),
            sample_action=env.action_space.sample() if FLAGS.learner else b64_to_numpy(client_local.env_action_space_sample()),
            sample_tasks=tasks,
            octo_model=octo_model,
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
            q_weight=FLAGS.q_weight,
            bc_weight=FLAGS.bc_weight,
        )
        include_grasp_penalty = True
        include_octo_embeddings = True
        include_mc_returns = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent = jax.device_put(jax.tree_util.tree_map(
        jnp.array, agent), sharding.replicate())
    if FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path):
        if not FLAGS.learner:
            input("Checkpoint path already exists. Press Enter to resume training.")
        ckpt = checkpoints.restore_checkpoint(
            FLAGS.checkpoint_path, agent.state,)
        # agent = agent.replace(state=ckpt)

        # Update params only, ignore the optimizer states
        new_params = ckpt.params
        new_target_params = ckpt.target_params

        agent = agent.replace(state=agent.state.replace(
            params=new_params, target_params=new_target_params))

        ckpt_number = os.path.basename(
            checkpoints.latest_checkpoint(FLAGS.checkpoint_path))[11:]
        print_green(f"Loaded previous checkpoint at step {ckpt_number}.")

    def create_replay_buffer_and_wandb_logger():
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_octo_embeddings=include_octo_embeddings,
            include_mc_returns=include_mc_returns,
        )
        # set up wandb and logging

        wandb_logger = make_wandb_logger(
            project="conrft",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )

        return replay_buffer, wandb_logger

    if FLAGS.learner:
        sampling_rng = jax.device_put(
            sampling_rng, device=sharding.replicate())
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()
        demo_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
            include_octo_embeddings=include_octo_embeddings,
            include_mc_returns=include_mc_returns,
        )
        assert FLAGS.demo_path is not None

        for path in FLAGS.demo_path:
            with open(path, "rb") as f:
                transitions = pkl.load(f)
                for transition in transitions:
                    if 'infos' in transition and 'grasp_penalty' in transition['infos']:
                        transition['grasp_penalty'] = transition['infos']['grasp_penalty']
                    demo_buffer.insert(transition)
        print_green(f"demo buffer size: {len(demo_buffer)}")
        print_green(f"online buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(os.path.join(FLAGS.checkpoint_path, "buffer")):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in    transitions:
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "demo_buffer")
        ):
            for file in glob.glob(
                os.path.join(FLAGS.checkpoint_path, "demo_buffer/*.pkl")
            ):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        demo_buffer.insert(transition)
            print_green(
                f"Loaded previous demo buffer data. Demo buffer size: {len(demo_buffer)}")

        # learner loop
        print_green("starting learner loop")
        learner(sampling_rng,
                tasks,
                agent,
                replay_buffer,
                demo_buffer=demo_buffer,
                wandb_logger=wandb_logger,
                )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        data_store = QueuedDataStore(50000)  # the queue size on the actor
        intvn_data_store = QueuedDataStore(50000)

        # actor loop
        print_green("starting actor loop")
        actor(tasks,
              agent,
              data_store,
              intvn_data_store,
              client_local,
              sampling_rng,
              config.discount,
              grm_model,
              output_root,
              goal_image_path,
              )

    else:
        raise NotImplementedError("Must be either a learner or an actor")

def process_trajectory(trajectory):
    decoded_trajectory = []

    for t in trajectory:
        obs = b64_to_numpy(t["observations"])
        next_obs = b64_to_numpy(t["next_observations"])
        # info = b64_to_numpy(t["infos"])
        actions = b64_to_numpy(t["actions"])
        decoded_transition = dict(
            observations=obs,
            actions=actions,
            next_observations=next_obs,
            rewards=t["rewards"],
            masks=t["masks"],
            dones=t["dones"],
            intervened=t['intervened'],
            embeddings=t['embeddings'],
        )
        if "grasp_penalty" in t:
            decoded_transition["grasp_penalty"] = t["grasp_penalty"]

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

@dataclass
class RewardConfig:
    # --- Basic Configuration ---
    task_instruction: str = "pick up and place the reagent bottle"
    output_root: Path = None
    goal_image_path: Path = None
    frame_interval: int = 4
    visualize: bool = True
    batch_size: int = 10
    only_vis_avg: bool = True
    gamma: float = None

    # --- Derived Paths (will be populated in __post_init__) ---
    ts: str = field(init=False)
    safe_task: str = field(init=False)
    run_roots: Dict[str, Path] = field(init=False, default_factory=dict)
    cam_dirs_map: Dict[str, Dict[str, Path]] = field(init=False, default_factory=dict)
    ref_end_map: Dict[str, Path] = field(init=False, default_factory=dict)

    def __post_init__(self):
        # --- Expand user paths ---
        self.output_root = os.path.expanduser(self.output_root)
        self.goal_image_path = os.path.expanduser(self.goal_image_path)

        # --- Generate dynamic paths ---
        self.ts = datetime.now().strftime("%y-%m-%d-%H-%M-%S")
        self.safe_task = self.task_instruction.replace(" ", "_").replace("/", "_")

        modes = ["incremental", "forward", "backward", "average"]
        for mode in modes:
            run_root = Path(self.output_root) / f"{self.ts}_{mode}_mode_{self.safe_task}"
            cache_root = run_root / ".cache"

            os.makedirs(cache_root, exist_ok=True)
            ref_end_path = cache_root / "ref_end.png"
            
            if not os.path.exists(ref_end_path):
                copy(self.goal_image_path, ref_end_path)

            cam_dirs = {
                "cam_high": cache_root / "cam_high",
                "cam_left_wrist": cache_root / "cam_left_wrist",
                "cam_right_wrist": cache_root / "cam_right_wrist",
            }
            
            self.run_roots[mode] = run_root
            self.cam_dirs_map[mode] = cam_dirs
            self.ref_end_map[mode] = ref_end_path

# Offline inference pipeline
def offline_run_pipeline(
    cam_high_frames, cam_left_frames, cam_right_frames,
    run_root, task, ref_end_path_str, eval_mode, cam_dirs, frame_interval, batch_size=1, model=None, visualize=False, only_vis_avg=False, gamma=1.0
):
    """
    Run inference on all frames from the given videos.

    Args:
        cam_high_frames, cam_left_frames, cam_right_frames: All frames from the three camera views.
        run_root: Output directory.
        task: Task description.
        ref_end_path_str: Path to goal image.
        eval_mode: Mode of evaluation ('incremental', 'forward', 'backward').
        cam_dirs: Directories for saving frames.
        frame_interval: Number of frames to skip for processing.
        batch_size: Number of samples to process in a batch.
        model: Inference model instance.

    Returns:
        List of inference results.
    """
    
    valid_modes = ["incremental", "forward", "backward"]
    if eval_mode not in valid_modes:
        raise ValueError(f"Invalid eval_mode '{eval_mode}'. Must be one of {valid_modes}")

    cam_high_frames = [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in cam_high_frames]
    cam_left_frames = [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in cam_left_frames]
    cam_right_frames = [cv2.cvtColor(img, cv2.COLOR_RGB2BGR) for img in cam_right_frames]

    for d in cam_dirs.values():
        os.makedirs(d, exist_ok=True)

    # Generate indices using make_sample_indices_by_interval
    total_frames = len(cam_high_frames)  # Assuming all cameras have the same frame count
    indices = make_sample_indices_by_interval(total_frames, frame_interval)

    # Save frames based on generated indices
    for frames, key in zip([cam_high_frames, cam_left_frames, cam_right_frames], cam_dirs.keys()):
        for idx in indices:
            frame_path = cam_dirs[key] / f"frame_{idx:06d}.png"

            if frame_path.exists():
                continue
            
            cv2.imwrite(str(frame_path), frames[idx])

    run_root = Path(run_root)  # Ensure run_root is a Path object
    samples = build_samples_json(run_root, task, indices, ref_end_path_str, mode=eval_mode)

    # print(f"Running inference on {len(samples)} samples in {eval_mode} mode...")
    results = []

    prev_prog = 0.0

    for i in tqdm(range(0, len(samples), batch_size)):
        batch = samples[i : i + batch_size]
        batch_results = model.inference_batch(batch)

        for idx, item in enumerate(batch_results):
            raw = item.get("pred", "")
            try:
                val_str = raw.split("<score>")[-1].split("</score>")[0].replace("%", "").strip()
                raw_score = max(-100.0, min(100.0, float(val_str))) / 100.0
            except Exception:
                print(f"[ERR] Failed to parse score for item {i + idx}: {raw}")
                raw_score = 0.0

            curr_progress = 0.0
            hop = 0.0

            if eval_mode == "incremental":
                if i == 0 and idx == 0:
                    curr_progress = raw_score
                else:
                    if raw_score >= 0:
                        curr_progress = prev_prog + (1 - prev_prog) * raw_score
                    else:
                        curr_progress = prev_prog + prev_prog * raw_score
                hop = raw_score

            elif eval_mode == "forward":
                curr_progress = raw_score
                hop = gamma * curr_progress - prev_prog

            elif eval_mode == "backward":
                curr_progress = 1.0 + raw_score
                hop = gamma * curr_progress - prev_prog

            item["hop"] = hop
            item["progress"] = curr_progress

            prev_prog = curr_progress

        results.extend(batch_results)

    if not only_vis_avg:
        result_path = run_root / "pred_vllm.json"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        # print(f"All results saved to {result_path}")

        if visualize:
            print(f"Generating visualization video for {run_root}...")
            plot_video_reward(run_root)
    return results

def inference_reward(
    model, cam_high_frames, cam_left_frames, cam_right_frames,
    run_roots, cam_dirs_map, ref_end_map, task, frame_interval, batch_size=1, visualize=False, only_vis_avg=False, gamma=1.0,
    completion_reward=None
):
    """
    Process all frames using offline_run_pipeline for three modes.

    Args:
        model: Inference model instance.
        cam_high_frames, cam_left_frames, cam_right_frames: Extracted frames from the video files.
        run_roots: Dictionary of output directories for each mode.
        cam_dirs_map: Dictionary of directories for saving frames for each mode.
        task: Task description.
        frame_interval: Number of frames to skip for processing.
        batch_size: Number of samples to process in a batch.
        visualize: Whether to generate visualization videos.

    Returns:
        None
    """
    # Initialize all_results before processing modes
    all_results = {}

    # Process all modes including average
    for mode in ["incremental", "forward", "backward"]:
        run_root = run_roots[mode]
        cam_dirs = cam_dirs_map[mode]
        
        results = offline_run_pipeline(
            cam_high_frames=cam_high_frames,
            cam_left_frames=cam_left_frames,
            cam_right_frames=cam_right_frames,
            run_root=run_root,
            task=task,
            ref_end_path_str=str(ref_end_map[mode]),
            eval_mode=mode,
            cam_dirs=cam_dirs,
            frame_interval=frame_interval,
            batch_size=batch_size,
            model=model,
            visualize=visualize,
            only_vis_avg=only_vis_avg,
            gamma=gamma
        )

        all_results[mode] = results

    # Ensure all results have the same length
    result_lengths = [len(results) for results in all_results.values()]
    if len(set(result_lengths)) > 1:
        raise ValueError("Results for all modes must have the same length.")
    
    # Process average mode at the end
    if "average" in run_roots:
        average_run_root = run_roots["average"]
        avg_progress_list, avg_hop_list, avg_reward = process_average_mode(all_results, average_run_root, visualize, only_vis_avg, frame_interval, completion_reward)
    return avg_reward

def process_average_mode(all_results, run_root, visualize, only_vis_avg, frame_interval, completion_reward):
    """
    Process the 'average' mode by calculating average results, saving them, and optionally visualizing.
    It also calculates a per-transition interpolated reward and saves it to a separate file.

    Args:
        all_results: Dictionary containing results for all modes.
        run_root: Output directory for the 'average' mode.
        visualize: Whether to generate visualization videos.
        frame_interval: The interval at which frames were sampled.
        completion_reward: A sparse reward for the final task completion transition.

    Returns:
        A tuple containing: 
        - avg_progress_list (list): List of progress values, sampled at frame_interval.
        - avg_hop_list (list): List of hop values, sampled at frame_interval.
        - avg_reward (np.ndarray): Per-transition interpolated reward.
    """
    if not all_results or "forward" not in all_results:
        print("Not enough data to process average mode.")
        return [], [], None

    # Deep copy the forward results to use as a template for the JSON output
    average_results = deepcopy(all_results["forward"])
    
    avg_progress_list = []
    avg_hop_list = []
    
    # This will be the final per-transition reward, calculated and saved to its own file.
    avg_reward = None

    # Ensure we have results for all three modes for accurate averaging
    if len(all_results) == 3:
        num_results = len(average_results)
        # The number of transitions is total_frames - 1
        total_transitions = len(completion_reward)

        # 1. Calculate and save the interval-based average results (same as other modes)
        for i in range(num_results):
            avg_progress = sum(all_results[mode][i].get("progress", 0.0) for mode in all_results) / 3
            avg_hop = sum(all_results[mode][i].get("hop", 0.0) for mode in all_results) / 3
            
            # Update only the progress and hop values for the JSON file
            average_results[i]["progress"] = avg_progress
            average_results[i]["hop"] = avg_hop
            average_results[i]["pred"] = None
            
            avg_progress_list.append(avg_progress)
            avg_hop_list.append(avg_hop)

        # Save the averaged results (interval-based) to pred_vllm.json
        average_result_path = run_root / "pred_vllm.json"
        with open(average_result_path, "w", encoding="utf-8") as f:
            json.dump(average_results, f, indent=2, ensure_ascii=False)
        print(f"Average results saved to {average_result_path}")

        # 2. Calculate the independent, per-transition avg_reward
        interpolated_avg_hop = np.zeros(total_transitions)
        for i in range(num_results):
            # The i-th hop value corresponds to the transition ending at frame (i+1)*frame_interval
            # This hop value should fill the transitions from the previous interval up to this one.
            start_transition_idx = i * frame_interval
            end_transition_idx = min((i + 1) * frame_interval, total_transitions)
            # interpolated_avg_hop[start_transition_idx:end_transition_idx] = avg_hop_list[i]  # Copy the same hop value to all transitions in this interval for a step-wise reward
            # uniform split across all transitions in this interval
            interpolated_avg_hop[start_transition_idx:end_transition_idx] = (avg_hop_list[i] / frame_interval)

        avg_reward = interpolated_avg_hop + completion_reward
        print("Per-transition average reward calculated.")

        # 3. Save the per-transition avg_reward to its own JSON file with transition keys
        avg_reward_dict = {f"transition_reward_{i+1}": reward for i, reward in enumerate(avg_reward)}
        avg_reward_path = run_root / "avg_reward.json"
        
        with open(avg_reward_path, "w", encoding="utf-8") as f:
            json.dump(avg_reward_dict, f, indent=2, ensure_ascii=False)
        print(f"Per-transition average reward saved to {avg_reward_path}")

        # Visualization step
        if visualize and only_vis_avg:
            print(f"Generating visualization video for average mode...")
            plot_video_reward(Path(run_root))
            print(f"Visualization for average mode complete.")
            
    return avg_progress_list, avg_hop_list, avg_reward

if __name__ == "__main__":
    main(None)

    # app.run(main)

