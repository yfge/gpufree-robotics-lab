# 在 GPUFree 的 MTT S4000 上微调 G1：连续十秒行走实测与完整复现

在 GPUFree S4000 Pod 上，G1 已完成原生 MUSA 物理中的真实 PPO 残差微调。训练后的首轮独立评估中，10/10 个回合连续行走 10 秒，前进约 5.14–5.18 米，并产生双脚交替抬升。物理、基策略推理、残差网络参数与梯度均在 MUSA，训练与评估的 CPU `mj_step` 调用审计为 0。

**这是基于官方预训练控制器的真实微调。官方基策略在微调前也能走满十秒；本结果不能解释为从随机权重学会了步态。** 此前从随机权重训练的简化 G1 任务仍会跌倒，其结果、权重和失败记录保持独立。

实验日期：2026-11-28。代码见 [GPUFree Robotics Lab](https://github.com/yfge/gpufree-robotics-lab)，实验包、权重和视频见 [Releases](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.0)。

本篇保留预训练微调对照；从随机权重的最终训练与十秒验收见 [最新技术文章](from-scratch.md)。

## 为什么延长时间上限没有解决跌倒

旧任务本来允许每回合运行 20 秒。简化 PPO 的固定种子评估约 1.4 秒便触发跌倒终止；固定 home 姿态的 CPU 与 MUSA 对照均约 1.24 秒结束。增加录像长度或放宽回合上限不能建立稳定行走能力。

因此新增一个独立任务：按官方 MuJoCo Playground 的行走模型、观测、控制周期和基策略建立对照，再用原生 MUSA VecEnv 接入实际 PPO 微调。模型和训练配方发生了变化，不能将旧任务与新任务的时长差当成某项补丁或训练加速效果。

## 官方来源与本地改动

MuJoCo Playground 固定提交为 `e8fd2fb4b0372960b0fa785e08c31f1e0960b44e`，对应 [G1 行走实现](https://github.com/google-deepmind/mujoco_playground/tree/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/_src/locomotion/g1) 和 [官方 ONNX 控制器](https://github.com/google-deepmind/mujoco_playground/blob/e8fd2fb4b0372960b0fa785e08c31f1e0960b44e/rss2025/mujoco_playground/experimental/sim2sim/play_g1_joystick.py)。当前上游把这套实现保留在 `rss2025/` 目录，下载脚本不依赖过时的根目录路径。

`packaging/playground-g1.lock.json` 记录 XML、ONNX 策略、参考实现和许可证的 URL、字节数及 SHA256。网格来自已锁定的 Menagerie G1，共 64 个文件，见 `packaging/model.lock.json`。加载时只改写 XML 中指向原上游工作区的网格相对路径，使用相同网格字节。

新任务采用官方 feet-only 平面模型：29 个执行器、自由根关节、重力、真实足部接触；物理步长 0.002 秒、Euler、求解迭代 3 次、线搜索 5 次；每 10 个物理步更新一次控制，即 50 Hz。使用 `knees_bent` 初始姿态。它与旧 Menagerie `scene_mjx.xml` 任务的接触与阻尼设置不同。

官方 ONNX actor 的归一化和网络被等价实现为 Torch：103 维输入、三层 SiLU 隐藏网络 512/256/128，输出 29 维确定性动作。固定样本对照中，Torch CPU 相对 ONNX Runtime 最大误差约 `2.98e-7`，Torch MUSA 约 `4.17e-7`。这是所测输入的数值对照，不是任意输入的误差上界。

## 分三步验证，分别留底

| 步骤 | 控制与物理 | 实测 |
|---|---|---|
| CPU 对照 | 官方预训练策略，CPU MuJoCo | 连续 10 秒，前进约 5.13 米 |
| MUSA 迁移 | 同一基策略移到 Torch MUSA，原生 MUSA 物理 | 连续 10 秒，前进约 5.11 米；CPU 积分 0 次 |
| 真实微调 | 冻结官方 actor，新增 PPO 残差网络在 S4000 上更新 | 131072 次采样、137 次 Adam 更新；最终首轮评估 10/10 通过 |

前两步属于策略对照与迁移，明确标记 `pretrained_weights=true`、无训练。第三步保存优化器、训练前后参数哈希、梯度设备、每批指标、最终权重和源码快照，不能用前两步替代。

## 实际训练了什么

冻结的官方 actor 根据自身的观测归一化、关节状态、指令和步态相位给出基动作。PPO 残差网络随机初始化，在其目标关节位置上叠加至多 0.05 rad 的调整。官方 actor 权重保持不变；更新的是残差策略和价值网络。

```text
原生 MUSA 物理状态 → 原生传感器 / Torch 观测
  ├─ 冻结的官方 G1 actor → 基控制
  └─ 本次 PPO 残差策略 → 位置修正
                    ↓
            合成目标关节位置 → 原生 MUSA 积分
```

观测和奖励在 MUSA 张量上计算。SB3 的 NumPy VecEnv 接口仍使动作和观测经过 CPU/GPU 传输；Python 调度也在 CPU。DLPack 视图的状态指针相等不能解释为整个训练无复制。初始原生观测相对 CPU 对照的最大误差约 `8.74e-8`。

主要训练参数：128 个并行环境、131072 次采样、种子 123、每环境每批 128 步、批量 512、学习率 `1e-4`、每批最多 10 个优化 epoch、KL 阈值 0.01。残差网络与价值网络各用 128/128 隐藏层，初始 `log_std=-2`。奖励包含存活、速度跟踪、直立、垂直/侧向速度、角速度、残差幅度和变化量；跌倒终止并扣分。

本次 KL 提前停止参与了优化，实际 Adam 计数为 137；不能将配置中的最多 10 epoch 乘以批次数冒充实际更新数。学习阶段墙钟约 142.64 秒，不含初始化、前后评估、视频渲染和发布。这不是硬件加速倍率。

| 证据 | 值 |
|---|---|
| 残差策略训练前 SHA256 | `dcbf207260e0ed26bcb239ef08682fe5b9aa3772484b088bdbddac381a5015ed` |
| 残差策略训练后 SHA256 | `4723b78da8d57e345c2afb0160002ff1f2c7cb930b65bce57d4d668080818b35` |
| 参数 / 梯度 | `musa:0` / `musa:0` |
| 官方 actor | 哈希保持不变 |
| CPU 积分审计 | `mj_step = 0` |
| 微调前平均评估回报 | 1300.18 |
| 微调后平均评估回报 | 1304.31 |

这组固定种子回报仅小幅变化；没有统计证据证明步态或性能显著改善。可以确认的是更新过程真实、保存了新策略、微调后仍保持十秒行走。

## 十秒如何验收

每回合 500 个控制步，每步 0.02 秒。要求所有状态有限、根高度保持在 0.45–1.3 米之间、根朝上分量大于 0.7，未触发跌倒；同时前进至少 1 米、双脚高度差跨过 ±0.015 米的交替事件至少 6 次。首次最终评估的 10 个回合全部通过。

评价同时检查前进与抬脚，站立满十秒不算通过。视频为原生 MUSA 积分得到的轨迹，按 25 fps、1 倍速播放。CPU `mj_forward` 负责离线渲染准备，其中有前向计算；视频生成不会用 CPU 重新积分一条轨迹。

训练内评估使用种子 `20261128`。另提供独立程序，在新进程重新加载保存权重，用新种子复测，结果单独留在 `artifacts/g1-walking-reloaded-*`，以各次 `result.json` 和退出码为准。

![GPUFree 十秒行走的原始状态和训练指标](assets/g1-walking-validation.png)

图中行走状态来自独立重载后的十回合原始轨迹；训练回报保持真实量程，缺测批次不补零。

## 在 GPUFree 浏览器中复现

先按仓库 README 完成匹配 GPUFree MUSA 基础环境的检查和构建。新增入口：

```bash
source scripts/env.sh
python -m pip install --no-deps -r packaging/requirements-g1.txt
python scripts/fetch_g1_reference.py
python scripts/g1_locomotion_train.py --check --worlds 4 --out artifacts/my-walking-check
python scripts/g1_locomotion_train.py --mode fine-tune --worlds 128 --steps 131072 --seed 123 --out artifacts/g1-walking-my-run
python scripts/g1_walking_dashboard.py --run artifacts/g1-walking-my-run
```

也可在 GPUFree 现有 JupyterLab 中打开 `G1_Walking.ipynb` 并运行全部单元格。默认 full 模式；quick 模式执行更短的真实训练，结果以本次评估为准。每轮生成新的运行目录。

看板 `web/walking.html` 沿用 Jupyter `/files/`，不新增外部服务。页面突出 GPUFree，显示真实采样、曲线、前后视频和逐回合验收。训练权重需要配合同一锁定官方 actor；独立复测命令为：

```bash
python scripts/g1_locomotion_evaluate.py \
  --policy artifacts/g1-walking-my-run/policy.zip \
  --seed 20261129 --out artifacts/my-reloaded-evaluation
```

## 版本、失败与边界

硬件与基础环境沿用 [原生 MUSA 实验文章](article.md)：GPUFree MTT S4000 48 GiB、驱动 5.2.0-server、SDK 5.2.0、Python 3.10.12、Torch 2.11.0.post1、torch_musa 2.11.0.post1+b431668、MuJoCo 3.4.0、SB3 2.7.0。新增 ONNX 1.17.0 和 ONNX Runtime 1.23.2；Runtime 仅用于参考数值对照，真实微调的 actor 使用 Torch MUSA。

本次只验证指定平面、固定前进指令和有限初始关节扰动。实际速度对命令仍有偏差，并有侧向漂移；没有验收复杂地形、外力抗扰、真实机器人或从随机权重学会完整步态。

上游原生 MUSA 测试的两项盒体边碰撞失败仍未解决；图压力路径也未修复。因此所有新行走训练默认直接步进，不更改宿主驱动，不重置 GPU。新任务成功不能抹去旧失败。镜像模板尚未完成新 Pod 冷启动验收；完整失败、版本与原始证据见 [失败记录](failures.md) 和 [证据索引](evidence-index.md)。

Releases 保留完整实验归档、官方原始源码、分开的基策略与本次残差权重、评估视频、中文说明和 SHA256。下载并校验后，用户可以在自己的 GPUFree Pod 中重新训练和核验，而不是只能观看一段演示。
