# 1.本地电脑启动ur服务 (Franka服务)
```bash
cd ~/conrft/serl_robot_infra/robot_servers_ur
python left_ur_server.py
```

# 2.本地电脑查询和设置机器人服务相关信息
```bash
curl -X POST 127.0.0.1:5001/getpos_euler
curl -X POST 127.0.0.1:5001/getpos_quat
curl -X POST 127.0.0.1:5001/reset -H "Content-Type: application/json" -d '{"reset": true}'
```

# 3.收集基于视觉的二分类数据
```bash
cd examples
python record_success_fail.py --exp_name pick_reagent_bottle --successes_needed 200
```

# 4.训练基于视觉的二分类数据
```bash
cd experiments/pick_reagent_bottle
python ../../train_reward_classifier.py --exp_name pick_reagent_bottle
```

# 5.收集离线RL的demo数据
```bash
# 服务器运行
python ../../record_demos_octo_sparse.py --exp_name pick_reagent_bottle --successes_needed 30 #稀疏奖励demo收集
python ../../record_demos_octo_dopamine.py --exp_name pick_reagent_bottle --successes_needed 30 #robo-dopamine奖励demo收集
```

# 6.离线预训练
```bash
# 服务器运行
cd ~/conrft/examples/experiments/pick_reagent_bottle/
bash run_learner_conrft_pretrain.sh
```

# 7.在线RL
```bash
# 服务器运行
cd ~/conrft/examples/experiments/pick_reagent_bottle/
bash run_learner_conrft.sh # 终端1
bash run_actor_conrft.sh # 终端2
# 本地运行, 用于和train_conrft_octo_client中的actor通信
cd ~/conrft/examples
python server.py
```

# 8.训练后评估
```bash
# 服务器运行
cd ~/conrft/examples/experiments/pick_reagent_bottle/
bash run_actor_conrft_eval.sh
```

# 部分问题
```bash
function jax.tree.leaves to jax.tree_util.tree_leaves
function jax.tree.tree_map to jax.tree_util.tree_map
{
"python.analysis.extraPaths": [
    "${workspaceFolder}",
    "${workspaceFolder}/serl_robot_infra",
    "${workspaceFolder}/serl_launcher",
]
}
```

# 经验
## 显存占用
1. 预训练大概16G
2. 在线RL大概26G
3. robo-domapine 4B推理大概20G 8B大概26G
4. robo-dopamine推理的torch cuda初始化要在conrft model jax前面加载好
   
## 训练情况
1. insert_test_tube_random
- 1h-34000步基本收敛到100%成功率，整个在线RL过程成功率都挺高，感觉大多数时间花费在修复部分失败情况探索的收敛上。
2. pick_reagent_bottle
- 3h30min稀疏奖励没有收敛，密集奖励后半段约1h可以收敛，3h左右pick阶段仍然不收敛
  
## 总结
1. 机器人控制频率不要过高，否则感觉不稳定， 可能不容易收敛，现在left_ur_server中是0.02s的阻塞
2. 在线RL探索时，感觉首先自己想象出多条可达路径，然后对这些路径想象一个允许其探索波动的局部空间范围，早期通过多人工干预让机器人尽量在波动范围内探索，学会一个能大概成功到达目标的方法，然后后续当机器人探索到其他更大的不好地方时，只需要及时的将其干预到一个位于局部空间范围的正确方向，那么RL自己就可以根据局部范围的成功经验，来引导到达正确的目标。如果中期人工干预多了机械臂性能还行但没有进一步变好收敛，可能需要减少干预，多让机器人自主探索。
3. robo-dopamine密集奖励会出现OOD的情况，此时会给出错误的reward，实践上如果已知错误reward的行为，可以通过人在环避免陷入这样的动作.
4. 夹爪是个很大的问题，夹爪会主动闭合，打开也会闭合，夹爪如何学习？还有就是robo-dopamine pick时候闭合夹爪是正向进展，所以如果model闭合后自己主动打开夹爪会给-reward.