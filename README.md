# 安装配置[Conrft](https://github.com/cccedric/conrft)环境

1. 参考 [config.md](./config.md) 步骤安装，franka配置环境需要参考conrft原本 [README.md]([./README.md]) 的机器人部分。
2. 下载 [octo-small](https://huggingface.co/rail-berkeley/octo-small) 模型于 `examples/` 下。


# 安装配置[Robo-Dopamine](https://github.com/FlagOpen/Robo-Dopamine)

1. 按照 `Robo-Dopamine` 仓库说明，单独创建其 Conda 环境进行奖励模型的训练。
2. 将全参微调后的模型复制到 `examples/weights/` 路径下，例如：
   `examples/weights/finetune-Robo-Dopamine-GRM-2.0-8B-Preview (~17G)`
3. 将 `Robo-Dopamine` 环境直接安装到 Conrft Conda 环境里面。

# 开始运行

- 按照 [start.md](./start.md) 步骤进行：

1. 若使用 Conrft 原本的基于视觉的稀疏奖励，则进行步骤 `1、3、4、5、6、7`
   不建议采用其稀疏奖励，因为到达目标后完全可以通过人为按键判断任务完成，走`3、4`流程纯粹浪费时间。
2. 若采用 `Robo-Dopamine` 的密集 + 稀疏奖励，则进行步骤 `1、5、6、7`。

# 说明
1. `start.md` 中，除了`步骤 1` 的机器人启动和`步骤 7` 的 server.py 是在本地运行，其他均在服务器。

2. `examples/experiments/mappings.py` 中存储的是程序运行所需要的配置文件：
   - 服务器端选择 `config_learner`
   - 本地选择 `config_actor`

3. `config_actor` 中存储的是本地运行需要的配置：
   - EnvConfig 和 get_environment 会直接影响训练和收数据配置

4. `config_learner` 中存储的是服务器运行需要的配置：
   - TrainConfig 的内容会直接影响训练和收数据配置
   - EnvConfig 和 get_environment 的内容更改不会影响训练和收数据配置, 但程序内部 learner 需要 env 对象进行一些 actor 或 obs 的 shape 采样，所以保留了这两个配置用于 fake env 的加载

5. `conrft_single_octo_cp.py` 的 `341` 行将 `karras` 修改成了 `uniform`：
   - 原因：在非短序列任务上，karras 配置会出现离线 RL 时 diffusion 的 bc_loss 震荡不收敛，而 uniform 不会
   - 实测：虽然指标上 karras 震荡而 uniform 收敛，但实际机械臂性能上二者没有明显区别

6. 如果要`conrft`原本仓库的代码，配置用的就是`config.py`，训练用的是`train_conrft_octo.py`。但建议直接配conrft仓库，因为这个repo代码已经有一些改动，很久没跑过原代码了，可能会有不知道的bug.
   
# 其他工具
1. `pick_reagent_bottle/test_demo_data.py:` 用于测试`步骤5`收集的demo的内容
2. `pick_reagent_bottle/test_avg_rewards.py:` 在进行在线RL的时候，每一个episode都生成dopamine的视频会等待过多的时间。因此，可以在`config_learner`中将`visualize`和`only_vis_avg`都设置为`False`，则不会保存视频但会保存数据，等结束在线RL后，通过该程序进行视频生成。