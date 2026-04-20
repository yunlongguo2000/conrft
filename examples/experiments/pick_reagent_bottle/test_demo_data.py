import os
import pickle
import cv2
import numpy as np

# ====== 配置 ======
mode = "episode"   # 可选: "video", "episode", "action", "tcp_pose", "rewards", "video_only"（仅视频，不显示 reward)

file_path = "/home/suchenyu/conrft/examples/experiments/pick_reagent_bottle/demo_data/pick_reagent_bottle_30_demos_2026-04-15_02-25-44.pkl"
output_dir = os.path.dirname(file_path) + "/results/"
os.makedirs(output_dir, exist_ok=True)

# ====== 读取数据 ======
with open(file_path, "rb") as file:
    data = pickle.load(file)

# ====== 模式1：视频 ======
if mode == "video" or mode == "video_only":
    wrist_frames = []
    side_frames = []
    done_frames = []
    rewards = [] if mode == "video" else None  # 如果是 video 模式，才处理 rewards

    goal_dir = os.path.join(output_dir, "goal_image")
    os.makedirs(goal_dir, exist_ok=True)

    # ====== 收集数据 ======
    stop_at_done = mode == "video_only"  # video_only 模式下在第一次 dones 为 True 时停止
    for idx, entry in enumerate(data):
        wrist_frames.append(entry["observations"]["wrist_1"][0])
        side_frames.append(entry["observations"]["side_policy_256"][0])
        if mode == "video":
            rewards.append(entry.get("rewards", 0))

        if entry.get("dones", False):
            done_frames.append((idx, entry["observations"]["side_policy_256"][0]))
            if stop_at_done:
                break

    # ====== 保存视频（MP4） ======
    wrist_video_path = os.path.join(output_dir, "wrist_1_full_output.mp4")
    side_video_path = os.path.join(output_dir, "side_policy_256_full_output.mp4")

    h1, w1 = wrist_frames[0].shape[:2]
    h2, w2 = side_frames[0].shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    # 设置帧率为 30fps
    fps = 5

    wrist_writer = cv2.VideoWriter(wrist_video_path, fourcc, fps, (w1, h1))
    side_writer = cv2.VideoWriter(side_video_path, fourcc, fps, (w2, h2))

    for i, (wf, sf) in enumerate(zip(wrist_frames, side_frames)):
        wf = cv2.cvtColor(np.array(wf, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        sf = cv2.cvtColor(np.array(sf, dtype=np.uint8), cv2.COLOR_RGB2BGR)

        if mode == "video":
            reward = rewards[i]
            # 在左上角显示 reward
            font = cv2.FONT_HERSHEY_SIMPLEX
            wrist_font_scale = w1 / 500
            side_font_scale = w2 / 500
            thickness = 2
            color = (0, 0, 0)  # 黑色文字
            bg_color = (255, 255, 255)  # 白色背景
            text = f"Reward: {reward:.2f}"
            (text_width, text_height), baseline = cv2.getTextSize(text, font, wrist_font_scale, thickness)
            text_x, text_y = 0, text_height + baseline

            # 绘制背景矩形，宽度为整帧宽度
            cv2.rectangle(wf, (text_x, text_y - text_height - baseline), (w1, text_y + baseline), bg_color, -1)
            cv2.rectangle(sf, (text_x, text_y - text_height - baseline), (w2, text_y + baseline), bg_color, -1)

            # 绘制文字
            cv2.putText(wf, text, (text_x + 10, text_y), font, wrist_font_scale, color, thickness)
            cv2.putText(sf, text, (text_x + 10, text_y), font, side_font_scale, color, thickness)

        wrist_writer.write(wf)
        side_writer.write(sf)

    wrist_writer.release()
    side_writer.release()

    print(f"[VIDEO] wrist_1: {wrist_video_path}")
    print(f"[VIDEO] side_policy_256: {side_video_path}")

    # ====== 保存所有 done 帧 ======
    for i, (idx, frame) in enumerate(done_frames):
        img = cv2.cvtColor(np.array(frame, dtype=np.uint8), cv2.COLOR_RGB2BGR)
        save_path = os.path.join(goal_dir, f"done_{i:03d}_idx_{idx}.png")
        cv2.imwrite(save_path, img)

    print(f"[PNG] 共保存 {len(done_frames)} 张 dones 帧到: {goal_dir}")

# ====== 模式2：action → CSV ======
elif mode == "action":
    all_actions = []

    for entry in data:
        all_actions.append(entry["actions"])

    all_actions = np.array(all_actions)

    save_path = os.path.join(output_dir, "actions.csv")

    # 保存为 CSV
    np.savetxt(save_path, all_actions, delimiter=",", fmt="%.6f")

    print(f"[ACTION] 已保存到: {save_path}")
    print(f"shape: {all_actions.shape}")


# ====== 模式3：tcp_pose → CSV ======
elif mode == "tcp_pose":
    all_tcp_pose = []

    for entry in data:
        state = entry["observations"]["state"]   # (2, 19)

        tcp_pose = state[0, 4:10]   # xyz + rpy
        all_tcp_pose.append(tcp_pose)

    all_tcp_pose = np.array(all_tcp_pose)

    save_path = os.path.join(output_dir, "tcp_pose.csv")

    # 保存为 CSV
    np.savetxt(save_path, all_tcp_pose, delimiter=",", fmt="%.6f")

    print(f"[TCP_POSE] 已保存到: {save_path}")
    print(f"shape: {all_tcp_pose.shape}")


# ====== 模式4：reward ======
elif mode == "rewards":
    rewards = []

    for entry in data:
        rewards.append(entry.get("rewards", 0))

    rewards = np.array(rewards)

    save_path = os.path.join(output_dir, "rewards.csv")

    # 保存为 CSV
    np.savetxt(save_path, rewards, delimiter=",", fmt="%.6f")

    print(f"[REWARD] 已保存到: {save_path}")
    print(f"shape: {rewards.shape}")

# ====== 模式5：episode length 统计 ======
elif mode == "episode":
    episode_lengths = []
    current_len = 0

    for entry in data:
        current_len += 1

        # dones=True -> 一个episode结束
        if entry.get("dones", False):
            episode_lengths.append(current_len)
            current_len = 0

    # 防止最后一个 episode 没有 done
    if current_len > 0:
        episode_lengths.append(current_len)

    episode_lengths = np.array(episode_lengths)

    # ======================
    # 基础统计
    # ======================
    p50 = np.percentile(episode_lengths, 50)
    p90 = np.percentile(episode_lengths, 90)
    p95 = np.percentile(episode_lengths, 95)
    p99 = np.percentile(episode_lengths, 99)

    mean_len = np.mean(episode_lengths)
    max_len = np.max(episode_lengths)

    # ======================
    # 保存
    # ======================
    save_path = os.path.join(output_dir, "episode_lengths.csv")
    np.savetxt(save_path, episode_lengths, delimiter=",", fmt="%d")

    # ======================
    # 打印统计
    # ======================
    print("\n===== EPISODE LENGTH STATS =====")
    print(f"num episodes: {len(episode_lengths)}")
    print(f"mean: {mean_len:.2f}")
    print(f"p50 : {p50:.2f}")
    print(f"p90 : {p90:.2f}")
    print(f"p95 : {p95:.2f}")
    print(f"p99 : {p99:.2f}")
    print(f"max : {max_len}")
    print(f"[SAVED] -> {save_path}")

    # ======================
    # RL 推荐策略（核心）
    # ======================

    # step 1: base recommendation
    base = p95 * 1.2

    # step 2: safe bounds
    lower = p90
    upper = p99

    recommended = int(np.clip(base, lower, upper))
    conservative = int(np.clip(p95 * 1.1, lower, upper))
    aggressive = int(np.clip(p95 * 1.3, lower, upper))

    # step 3: enforce monotonicity (非常关键)
    conservative = min(conservative, recommended)
    aggressive = max(aggressive, recommended)

    # ======================
    # 最终推荐（唯一答案）
    # ======================
    final_max = recommended

    print("\n===== RL EPISODE LENGTH RECOMMENDATION =====")
    print(f"conservative (stable training): {conservative}")
    print(f"recommended  (default ⭐): {recommended}")
    print(f"aggressive   (exploration): {aggressive}")

    print("\n👉 FINAL SUGGESTION (use this):")
    print(f"max_episode_steps = {final_max}")

    print("\n👉 rule of thumb:")
    print("P95 × 1.2, clamped in [P90, P99]")

else:
    raise ValueError("mode 必须是 'video' / 'action' / 'tcp_pose'")