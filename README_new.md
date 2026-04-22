# ConRFT 本地部署说明（A800 + Franka 两机）

> 这是**本仓库本地化后的入口文档**。
> 原作者的上游 README 保留在 [`README.md`](README.md)（未改动，供参考）。

项目是 [ConRFT](https://cccedric.github.io/conrft/) 的 fork，在 A800 上 fine-tune Octo + HIL-SERL 框架。

---

## 📐 部署架构

```
┌─────────────────────┐        Pyro5:9090       ┌──────────────────────┐
│  A800 (learner +    │ ◄─────────────────────► │  Robot 机 (连 Franka)│
│         actor)      │     Flask:5000 (franka) │  • env_server.py     │
│  • hilserl conda    │                         │  • franka server     │
│  • CUDA 12 / JAX    │                         │  • record_*.py 采集  │
└─────────────────────┘                         └──────────────────────┘
```

- **A800**：跑 learner + actor。不需要 ROS / RealSense / franka_env 硬件栈。
- **Robot 机**：跑 franka server + Pyro5 env server，所有数据采集脚本也在这里跑（因为需要本地交互设备）。

---

## 🗺️ 文档地图

| 需要做什么 | 看哪里 |
|---|---|
| **配置 A800 端 conda 环境**（`hilserl`） | [`docs/SETUP_SUMMARY.md`](docs/SETUP_SUMMARY.md) |
| 重建环境的一键命令 + 已冻结的依赖清单 | [`env_snapshot/`](env_snapshot/) |
| 配置 Robot 机的 Franka / ROS / libfranka | [`serl_robot_infra/README.md`](serl_robot_infra/README.md) |
| **两机之间用 Pyro5 通信**（端口、防火墙、测试） | [`docs/pyro5_deployment.md`](docs/pyro5_deployment.md) |
| **端到端训练流程**（采数据 → 训 reward classifier → 录 demo → pretrain → online） | [`docs/franka_walkthrough.md`](docs/franka_walkthrough.md) |
| 原作者上游文档（论文引用、代码结构） | [`README.md`](README.md) |
| 历史排障原始日志（遇到相同错误时搜关键词） | [`docs/env-setup-troubleshooting-log.md`](docs/env-setup-troubleshooting-log.md) |

---

## 🚀 Quick Start（A800 端环境重建）

```bash
# 1. 建 conda 环境（环境名统一用 hilserl，与上游 HIL-SERL 惯例一致）
conda create -n hilserl python=3.10 -y
conda activate hilserl

# 2. 关键前置：setuptools 必须 < 81（wandb 的 pkg_resources 依赖）
pip install 'setuptools<81' -i https://pypi.tuna.tsinghua.edu.cn/simple

# 3. 冻结依赖
pip install -r env_snapshot/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. editable 安装本项目的三个子包
pip install -e octo -e serl_launcher -e serl_robot_infra
```

> 上游 README 的 `conda create -n conrft` + `jax[cuda11_pip]==0.4.20` 方案在当前 PyPI 已装不上。实测可用的 CUDA 12 / JAX 0.4.28 组合详见 [`docs/SETUP_SUMMARY.md`](docs/SETUP_SUMMARY.md)。

### 启动训练（task2 为例）

```bash
# A800 上（先 learner，再 actor）
bash examples/experiments/task2_insert_vial/run_learner_conrft_remote.sh

# 新 terminal
bash examples/experiments/task2_insert_vial/run_actor_conrft_remote.sh
```

Robot 机上需要先起 franka server（5000）+ env_server（9090），详见 [`docs/pyro5_deployment.md`](docs/pyro5_deployment.md)。

---

## ⚠️ 本地环境关键约束

配置此仓库时的**非显然**约束，记录在这里避免踩坑：

- **环境名用 `hilserl`**（不是上游 README 的 `conrft`）。`serl_robot_infra/README.md` 也按这个名字。
- **GPU 必须用 UUID 指定**：本机 A800 GPU 0-4 是 `ERR!` 坏卡，只有 5/6/7 可用。`CUDA_VISIBLE_DEVICES` 用 index 有可能被调度到坏卡，用 UUID 才稳。现有 `run_*_conrft_remote.sh` 已默认使用 UUID。
- **t5-base 必须预缓存到 `~/.cache/huggingface/hub/`**，并在脚本里 `export HF_HUB_OFFLINE=1`。否则每次启动卡 30-60 秒做在线 HEAD 校验。
- **`setuptools` 必须 `<81`**，否则 wandb 0.24 的 `pkg_resources` 调用崩。
- **脚本必须 `cd` 到项目根**（不是 `examples/`），否则相对路径 `classifier_ckpt/` 解析错位置。
- **`wandb==0.24.0` 是 PyPI yanked 版本**，新机重装时要显式点名。

---

## 🎯 任务

目前仓库里有两个任务实验：
- [`examples/experiments/task1_pick_banana/`](examples/experiments/task1_pick_banana/) — 抓取香蕉
- [`examples/experiments/task2_insert_vial/`](examples/experiments/task2_insert_vial/) — 插入试管

两个任务的训练 pipeline 相同（见 [`docs/franka_walkthrough.md`](docs/franka_walkthrough.md)），只是 config.py、demo 数据、奖励分类器各自独立。

---

## 🌿 Git 仓库拓扑

这个 fork 和两个上游仓库的关系：

```
cccedric/conrft              (ultimate upstream, 原作者)
    │
    ├─ fork → Shenzhaolong1330/real_world_rl   (同事的部署 fork, 有 pyro5 两机通信改造)
    │                                          │
    │                                          └─ Yunlong 在此之上继续工作
    │                                             (A800 环境 + 文档 + perf fix)
    │                                             │
    └─ fork → yunlongguo2000/conrft            ← │ push 目的地
                    ├─ main            (=cccedric)│
                    ├─ ur-dopamine                │
                    └─ deploy/franka_pyro5  ◄─────┘
```

本地 git remote 约定：

| Remote | URL | 用途 |
|---|---|---|
| `origin` | `yunlongguo2000/conrft.git` | push 自己的工作、日常开发 |
| `szl` | `Shenzhaolong1330/real_world_rl.git` | fetch 同事的部署更新 |

当前工作分支：`deploy/franka_pyro5`。

### 常用命令

**日常开发 push 到自己的 fork**
```bash
git add . && git commit -m "..."
git push                              # 默认推到 origin/deploy/franka_pyro5
```

**同步同事（Shenzhaolong1330）的新推送**
```bash
git fetch szl
git merge szl/main                    # 线性 fast-forward（两 fork 历史直线相关）
git push origin deploy/franka_pyro5
```

**同步上游 ConRFT（cccedric）的新版本**（如需）
```bash
git remote add upstream https://github.com/cccedric/conrft.git   # 一次性
git fetch upstream
git merge upstream/main
git push origin deploy/franka_pyro5
```

### 关于 `octo/` 子目录

`octo/` 目前被 `.gitignore` 排除，里面有为适配 JAX 0.4.28 做的**本地修改**（`typing.py` 的 `KeyArray → jax.Array`、`octo_model.py` 删除多余 `static_argnames`）。新机 clone 后需要手动 reapply 这些 patch，或者未来把 octo fork 一份并做成 submodule（详见 [`docs/SETUP_SUMMARY.md`](docs/SETUP_SUMMARY.md) "工作空间代码修改" 一节）。

---

## 📜 引用 / License

见上游 [`README.md`](README.md#-citation)。
