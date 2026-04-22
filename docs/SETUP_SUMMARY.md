# ConRFT 两机复现 · 完整配置总结

> **日期**: 2026-04-22
> **环境名**: `hilserl`（与 [`serl_robot_infra/README.md`](../serl_robot_infra/README.md) 和上游 HIL-SERL 保持一致）
> **整理自**: Copilot 会话（见 [`env-setup-troubleshooting-log.md`](env-setup-troubleshooting-log.md)）+ Claude 会话（2026-04-22）
>
> 本文档是**跑通后的实测配置**。上游 [`../README.md`](../README.md) 里的老安装指南（JAX 0.4.20 + CUDA 11）保留原貌供参考，但那套版本在当前 PyPI 已装不上；实际用这里的 CUDA 12 / JAX 0.4.28 方案。本地化的入口文档见 [`../README_new.md`](../README_new.md)。

---

## 阶段零：部署架构

```
┌─────────────────────┐        Pyro5:9090       ┌──────────────────────┐
│  A800 (learner +    │ ◄─────────────────────► │  Robot 机 (连 Franka)│
│         actor)      │     Flask:5000 (franka) │  • env_server.py     │
│  • hilserl conda    │                         │  • franka server     │
│  • CUDA 12 / JAX    │                         │  • record_*.py 采集  │
└─────────────────────┘                         └──────────────────────┘
```

- **A800**：learner + actor，不需要 ROS / RealSense / franka_env 硬件栈
- **Robot 机**：env_server（Pyro5）+ franka server（Flask）+ 所有数据采集脚本
- **A800 无显示器**，所以 `record_success_fail.py` / `record_demos_octo.py` 里的 `pynput` 必然报错 — 这是预期现象，不是 bug

---

## 阶段一：数据准备流程

task2 完整流水线（都在 Robot 机上采集）：

```
1. record_success_fail.py  → 采集成功/失败样本
       ↓ 
2. train_reward_classifier.py → 训练奖励分类器 (checkpoint_150)
       ↓
3. record_demos_octo.py    → 采集 30 条 demo 轨迹
       ↓
4. 把 classifier_ckpt + demos.pkl scp 到 A800
```

采集脚本的关键操作规则：
- 进度条计数 = 按空格标记的 **成功 transition 数**（目标 200）
- 失败样本：**超时未按空格 → 自动判 failure**
- 用蓝牙鼠标/键盘遥操作，成功到位后按空格

---

## 阶段二：脚本路径与账号修复

| 问题 | 修复 |
|---|---|
| 脚本里硬编码 `/home/szl/...`（原作者路径） | 改为 `/home/yunlong/projects/real_world_rl/...` |
| `run_env_server.sh` 任务名错 | 改为 `task2_insert_vial` |
| `DEMO_PATH` 旧 | 更新为 `task2_insert_vial_30_demos_2026-04-21_15-40-18.pkl` |
| `CUDA_VISIBLE_DEVICES=6`（硬编码不可见卡） | 改为 `${CUDA_VISIBLE_DEVICES:-0}`（尊重外部注入，默认 0） |

---

## 阶段三：JAX 栈初装

| 组件 | 初装版本 | 装法 |
|---|---|---|
| jax / jaxlib | **0.4.20** (CUDA 11) | 本地 wheel：`/home/yunlong/jaxlib-0.4.20+cuda11.cudnn86-cp310-cp310-manylinux2014_x86_64.whl` |
| flax | 0.7.5 | 清华源 |
| optax | 0.1.5 / 0.2.2 | 清华源 |
| chex | 0.1.85 | 清华源 |
| orbax-checkpoint | 0.5.3 / 0.4.1 | 清华源 |
| dlimp | 0.0.1 | git+github 或本地 |

初装结束后已知未决冲突：
- `tensorstore 0.1.74 requires ml_dtypes>=0.3.1, have 0.2.0` — 忽略
- `dlimp 0.0.1 requires tensorflow==2.15.0, have 2.15.1` — 忽略
- learner 启动但报 CuDNN 版本不匹配（进入阶段四）

---

## 阶段四：CUDA / cuDNN / JAX 栈对齐

### 4.1 cuDNN 版本不匹配
- **症状**：`Loaded runtime CuDNN library: 8.6.0 but source was compiled with: 8.9.4`
- **根因**：`nvidia-cudnn-cu11==8.6.0` 提供过时的 `libcudnn.so.8`；`nvidia-cudnn-cu12==9.21` 是错误主版本 9
- **修复**：卸载 cu11，`pip install nvidia-cudnn-cu12==8.9.7.29`

### 4.2 `pkg_resources` 缺失
- **症状**：wandb 导入失败 `ModuleNotFoundError: pkg_resources`
- **根因**：`setuptools==82` 删除了 `pkg_resources`
- **修复**：`pip install 'setuptools<81'`（最终 80.10.2）

### 4.3 cuBLAS / cuDNN ABI 不匹配
- **症状**：`CUDNN_STATUS_EXECUTION_FAILED; Reason: i >= cublas_heur.algoCount`
- **根因**：cuBLAS 12.9 与 cuDNN 8.9.7 算法启发表不对齐
- **修复**：把 10 个 CUDA 12 runtime 全部从 12.9.x 降到 **12.2.x**：
  ```
  nvidia-cublas-cu12==12.2.5.6
  nvidia-cuda-cupti-cu12==12.2.142
  nvidia-cuda-nvcc-cu12==12.2.140
  nvidia-cuda-nvrtc-cu12==12.2.140
  nvidia-cuda-runtime-cu12==12.2.140
  nvidia-cufft-cu12==11.0.8.103
  nvidia-cusolver-cu12==11.5.2.141
  nvidia-cusparse-cu12==12.1.2.141
  nvidia-nccl-cu12==2.20.5
  nvidia-nvjitlink-cu12==12.2.140
  ```

### 4.4 OCDBT checkpoint 格式读不了
- **症状**：`FileNotFoundError: Checkpoint structure file does not exist`
- **根因**：classifier_ckpt 是 orbax 0.5.15+ 存的纯 OCDBT 格式（只有 `_METADATA` + `manifest.ocdbt`，没有老的 aggregate 文件）；orbax 0.4/0.5 早期版本读不了
- **修复**：整条栈升级

  | 包 | 旧 → 新 |
  |---|---|
  | jax / jaxlib / jax-cuda12-* | 0.4.23 → **0.4.28** |
  | flax | 0.7.5 → **0.8.5** |
  | orbax-checkpoint | 0.4.1 → **0.6.4**（有 OCDBT fallback） |
  | tensorstore | 0.1.45 → **0.1.60** |
  | ml-dtypes | 0.2.0 → **0.3.2** |

---

## 阶段五：硬件诊断

`nvidia-smi` 显示：

| GPU | 状态 | 用途 |
|---|---|---|
| 0-4 | **ERR!**（风扇/温度/功耗/ECC 传感器全挂） | 禁用 |
| 5 | 健康，UUID `GPU-0857f3c3-be80-9403-b74b-1e8e4c20459c` | learner |
| 6 | 健康，UUID `GPU-b29f124b-fee8-6095-4994-831e17d42d6b` | actor |
| 7 | 健康，UUID `GPU-131e5922-7c26-23b3-f87e-dbf96712be56` | 备用 |

判断依据：`Disp.A=N/A`、`Fan/Temp/Perf=ERR!`、`Pwr:Usage/Cap=N/A/N/A`、`Volatile Uncorr. ECC=ERR!` 全字段失联；JAX 只能枚举出 3 张卡也印证。

---

## 阶段六：环境瘦身

卸载 8 个 cu11 nvidia 孤儿包（无依赖）：

| 包 | 大小 |
|---|---|
| nvidia-cublas-cu11 | 640 MB |
| nvidia-cusparse-cu11 | 267 MB |
| nvidia-cufft-cu11 | 268 MB |
| nvidia-nccl-cu11 | 222 MB |
| nvidia-cusolver-cu11 | 190 MB |
| nvidia-cuda-nvcc-cu11 | 52 MB |
| nvidia-cuda-cupti-cu11 | 43 MB |
| nvidia-cuda-runtime-cu11 | 5 MB |
| **合计** | **≈1.95 GB** |

环境大小：**7.2 GB → 5.5 GB**

---

## 阶段七：工作空间代码修改

为匹配 JAX 0.4.28 API + 修复性能 bug：

| 文件 | 行 | 改动 | 原因 |
|---|---|---|---|
| `octo/octo/utils/typing.py` | 5 | `jax.random.KeyArray` → `jax.Array` | JAX 0.4.26+ 移除了 `KeyArray` |
| `octo/octo/model/octo_model.py` | 261 | 删掉 `static_argnames=("sample_shape","argmax")` | 函数签名没这俩参数，JAX 0.4.28 从 warn 升为 error |
| `examples/train_conrft_octo.py` | 327-353 | Pretraining iterator 复用 + tasks batch 缓存 | 原来每步重建 tf.data 管道，**3.51 s/it → 3.81 it/s（13× 提速）** |

---

## 阶段八：脚本最终状态

### `task2_insert_vial/run_learner_conrft_remote.sh`

```bash
# Respect externally assigned GPUs; default to GPU 5 (healthy A800, UUID-pinned
# so index shuffles don't land us on the ERR! cards 0-4).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-GPU-0857f3c3-be80-9403-b74b-1e8e4c20459c}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.5

# HuggingFace offline: t5-base 已缓存，避免 10s 连接超时
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
...
# cd to project root so relative paths like "classifier_ckpt/" resolve correctly.
cd /home/yunlong/projects/real_world_rl
python examples/train_conrft_octo.py ...
```

### `task2_insert_vial/run_actor_conrft_remote.sh`

同上三处修改，默认 GPU 改成 `GPU-b29f124b-...`（GPU 6）。

### 未修改

task1_pick_banana 的脚本还没应用同样的修改（会出现在 git status 里）。

---

## 阶段九：辅助服务

### wandb

升级链：0.16.0（40 字符 key 硬校验）→ 0.18.7（支持长 key）→ 最终 **0.24.0**（用户指定，注意 pypi 标 yanked，但可装）。

### HuggingFace 离线

t5-base 缓存在 `~/.cache/huggingface/hub/models--t5-base/snapshots/<hash>/`（`config.json`、`spiece.model`、`tokenizer.json` 三文件齐）。脚本里的 `HF_HUB_OFFLINE=1 + TRANSFORMERS_OFFLINE=1` 完全跳过在线 HEAD 校验，消除 10 秒超时 × 5 次重试的 30-60 秒卡顿。

---

## 阶段十：运行时验证

### Learner（GPU 5）
- pretraining：**3.88 it/s**
- GPU 利用率 22-40%（CPU 端单线程 tf.data 是剩余瓶颈，不阻塞）
- checkpoint 每 2000 步自动保存：3.2 GB，~16 秒，OCDBT + zstd
- `keep=100` 最大磁盘占用 320 GB

### Actor（GPU 6）
- Pyro5 连通 Robot 机 `100.64.0.3:9090`
- 加载 Octo-small 预训练（270000 步）+ ResNet-10 ImageNet 权重
- 环境步速 **2.03 Hz**（真机控制频率，正常范围）
- `last return: -5`（未训练 baseline；随 online 更新应上升）

---

## 阶段十一：最终依赖画像

### 已知软冲突（`pip check` 报但运行时 OK）

```
tensorflow 2.15.0     requires ml-dtypes~=0.2.0    (we have 0.3.2 — JAX 0.4.28 要新版)
tensorflow-metadata   requires protobuf>=4.21.6    (we have 3.20.3 — TF 2.15 要老版)
```

### editable 安装（项目内）

- `octo` → `/home/yunlong/projects/real_world_rl/octo`
- `serl_launcher` → `/home/yunlong/projects/real_world_rl/serl_launcher`
- `serl_robot_infra` → `/home/yunlong/projects/real_world_rl/serl_robot_infra`

### 关键脆弱点

- `setuptools<81`（否则 wandb 依赖 `pkg_resources` 崩）
- GPU 必须用 **UUID** 指定，不能用 index（ERR! 卡会随机洗牌）
- `wandb==0.24.0` 是 yanked，新机器 `pip install` 需要显式版本号

---

## 阶段十二：导出的配置文件

[`env_snapshot/`](../env_snapshot/) 目录：

- [`requirements.txt`](../env_snapshot/requirements.txt) — `pip freeze --exclude-editable`（~180 行）
- [`environment.yml`](../env_snapshot/environment.yml) — `conda env export --no-builds`
- [`environment.from-history.yml`](../env_snapshot/environment.from-history.yml) — 只含显式安装

相关文档：
- 本文档（`docs/SETUP_SUMMARY.md`）— 配置决策总结
- [`env-setup-troubleshooting-log.md`](./env-setup-troubleshooting-log.md) — 原始排障日志（Copilot 会话）

---

## 重建命令（新机器完整流程）

```bash
# 1. conda 环境
conda create -n hilserl python=3.10 -y
conda activate hilserl

# 2. 基础
pip install 'setuptools<81' -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 项目依赖（冻结版本）
pip install -r env_snapshot/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. editable 本项目包
pip install -e octo -e serl_launcher -e serl_robot_infra

# 5. 数据文件（从 Robot 机 scp）
#    - classifier_ckpt/checkpoint_150
#    - demo_data/task2_insert_vial_30_demos_<timestamp>.pkl
#    - ~/.cache/huggingface/hub/models--t5-base (可选但建议)
#    - ~/.serl/resnet10_params.pkl (SERL ResNet-10 预训练)
#    - octo-small/270000/ (Octo 预训练 checkpoint)

# 6. 启动（Robot 机先 env_server，A800 先 learner 再 actor）
bash examples/experiments/task2_insert_vial/run_learner_conrft_remote.sh
# 新 terminal
bash examples/experiments/task2_insert_vial/run_actor_conrft_remote.sh
```

---

## 遗留事项

1. **task1_pick_banana 脚本** 还没同步 HF offline / cd 根目录 / UUID GPU 三项修改
2. **CPU 单线程 tf.data 管道** 限制 GPU 利用率在 40%；要更高需要改 `MemoryEfficientReplayBufferDataStore` 内部 `num_parallel_calls`
3. **wandb 0.24.0 yanked**：换机器装时要点名版本号
4. **`checkpoint_period=2000` + `keep=100`**：online 长跑到几十万步时磁盘要关注
5. **`octo/` 未做成 submodule**：目前被 `.gitignore` 排除，本地改动（`typing.py`、`octo_model.py`）只存在本地。正规做法是 fork `cccedric/octo` → push 改动 → `git submodule add`。详见 [`../README_new.md`](../README_new.md#关于-octo-子目录)

---

## Git 仓库拓扑（本 fork）

三方仓库关系 + 本地 remote 约定见 [`../README_new.md`](../README_new.md#-git-仓库拓扑)。简要：

```
Shenzhaolong1330/real_world_rl (szl)  ──┐
                                        ├── 都 fork 自 cccedric/conrft，线性共祖
yunlongguo2000/conrft (origin)        ──┘
    └── deploy/franka_pyro5  ← 本套 A800 部署工作在这
```

- `origin/deploy/franka_pyro5`：`7b43f91` 及其后续（你自己的工作）
- `szl/main`：同事 `Shenzhaolong1330` 的部署主干（同步命令见 `README_new.md`）
