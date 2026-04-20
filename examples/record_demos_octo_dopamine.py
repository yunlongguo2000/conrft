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
from robo_dopamine.examples.inference import GRMInference, plot_video_reward, build_samples_json, make_sample_indices_by_interval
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
    train_cls = CONFIG_MAPPING[FLAGS.exp_name].TrainConfig
    config = train_cls() # from learner
    # init server env
    client_local.get_environment(FLAGS.exp_name, dict(train_cls.__dict__), fake_env=False, save_video=False, classifier=True, stack_obs_num=2)
    env = CONFIG_MAPPING[FLAGS.exp_name].get_environment(dict(train_cls.__dict__), fake_env=True, save_video=False, classifier=True, stack_obs_num=2)
   
    print("Start GRMInference model Initialization")
    grm_model = GRMInference(config.weight_path, gpu_memory_utilization=0.5)
    output_root = Path(__file__).resolve().parent / "experiments" / FLAGS.exp_name / "results"
    os.makedirs(output_root, exist_ok=True)
    goal_image_path = Path(__file__).resolve().parent / "experiments" / FLAGS.exp_name / "goal_image.png"
    print("=========== GRMInference model Initialization done ===========")

    print("Start Octo model Initialization")
    octo_model = OctoModel.load_pretrained(config.octo_path)
    print("=========== Octo model Initialization done ===========")
    tasks = octo_model.create_tasks(texts=[config.task_desc])

    obs, _ = client_local.env_reset(options={"regrasp": False})
    warm_up(env, client_local)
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
        actions = np.zeros(env.action_space.sample().shape)
        start = time.time()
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

            if info["succeed"]:
                trajectory = add_mc_returns_to_trajectory(
                    trajectory, config.discount, FLAGS.reward_scale, FLAGS.reward_bias, config.reward_neg, is_sparse_reward=False)
                trajectory = add_embeddings_to_trajectory(
                    trajectory, octo_model, tasks=tasks)
                trajectory = add_next_embeddings_to_trajectory(trajectory)
                for transition in trajectory:
                    transitions.append(deepcopy(transition))
                success_count += 1
                pbar.update(1)
            trajectory = []
            completion_rewards = []
            returns = 0
            obs, _ = client_local.env_reset()
            # Clear the frame lists and add the reset obs as the first frame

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

def warm_up(env, client_local):
    print("Starting warm up.")
    next_obs, reward, done, truncated, info = client_local.env_step(np.zeros(env.action_space.sample().shape).tolist())
    print("Warm up Finished.")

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

    result_path = run_root / "pred_vllm.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # print(f"All results saved to {result_path}")

    if visualize and not only_vis_avg:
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
        if visualize or only_vis_avg:
            print(f"Generating visualization video for average mode...")
            plot_video_reward(Path(run_root))
            print(f"Visualization for average mode complete.")
            
    return avg_progress_list, avg_hop_list, avg_reward

if __name__ == "__main__":
    import sys
    FLAGS(sys.argv)
    main(None)
    # app.run(main)

