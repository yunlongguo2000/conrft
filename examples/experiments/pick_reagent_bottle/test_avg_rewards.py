import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from robo_dopamine.examples.inference import plot_video_reward

# ===== 参数配置 =====
RESULTS_DIR = Path("./results")

MODE = "average"   # 可选: "forward", "backward", "incremental", "average"
N = 50             # 需要处理的数量
MAX_WORKERS = min(6, os.cpu_count())  # ⚠️ 建议 4~8


# 👉 如果不为空，则优先使用这里的列表（忽略 MODE 自动筛选）
MANUAL_ITEMS = [
    # "26-04-16-23-32-28_average_mode_xxx",
]


def extract_timestamp(name):
    """
    从文件名中提取时间戳：26-04-16-20-15-14
    """
    try:
        parts = name.split('_')[0].split('-')
        return tuple(map(int, parts))  # (yy, mm, dd, HH, MM, SS)
    except:
        return (0, 0, 0, 0, 0, 0)


def process_one(run_root):
    """
    单个任务：生成 reward 视频
    ⚠️ 必须是顶层函数（给多进程用）
    """
    if not run_root.exists():
        return f"⚠️ Skipping (not found): {run_root}"

    try:
        print(f"▶ Processing: {run_root}")

        # 如果内部用 matplotlib，建议打开这个（安全）
        try:
            import matplotlib
            matplotlib.use("Agg")
        except:
            pass

        plot_video_reward(run_root)

        output_path = run_root / "reward_vis.mp4"
        if output_path.exists():
            size = output_path.stat().st_size
            return f"✅ Generated: {output_path} ({size} bytes)"
        else:
            return f"❌ Not generated: {output_path}"

    except Exception as e:
        return f"❌ Error processing {run_root}: {e}"


def plot_latest_events(results_dir, mode, N, manual_items=None):
    # ===== 1. 选择数据 =====
    if manual_items:
        print("Using MANUAL_ITEMS (ignore MODE)")
        selected = manual_items[:N]
    else:
        print(f"Auto selecting by mode = {mode}")

        all_items = os.listdir(results_dir)

        # 筛选包含 mode 的文件/文件夹
        filtered = [item for item in all_items if mode in item]

        # 按时间排序（最新在前）
        filtered.sort(key=extract_timestamp, reverse=True)

        # 取前 N 个
        selected = filtered[:N]

    # ===== 2. 打印选择结果 =====
    print("\nSelected items:")
    for item in selected:
        print(item)

    # 转换为 Path
    run_roots = [results_dir / item for item in selected]

    # ===== 3. 并行执行 =====
    print(f"\n🚀 Starting parallel processing (workers={MAX_WORKERS})...\n")

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_one, r) for r in run_roots]

        for future in as_completed(futures):
            result = future.result()
            print(result)

    print("\n🎉 All tasks completed.")


# ===== 执行 =====
if __name__ == "__main__":
    plot_latest_events(RESULTS_DIR, MODE, N, MANUAL_ITEMS)