# 在 GPUFree 的 MTT S4000 上，让宇树 G1 从随机权重学会十秒行走

我们在 GPUFree 的 MTT S4000 Pod 上完成了一条真实训练链：**从随机初始化的神经网络开始，最终保存权重在新进程、原生 MUSA 物理中，10/10 回合连续行走十秒，前进约 2.47–3.24 米，每回合双脚交替 19 次。** 没有加载官方预训练 actor。

这条路线使用 **CPU 物理课程采样 + S4000 / MUSA 策略训练**，最后再在 **原生 MUSA 物理中真实更新 PPO**。所有阶段的策略参数、推理与梯度都在 MUSA。视频按真实轨迹一倍速播放，画面由 CPU Mesa 渲染。阶段分工会影响用户选择 Pod，因此先说明这一点。

![GPUFree 从随机权重训练及原生 MUSA 验收](assets/g1-from-scratch-validation.png)

## 从什么开始，最后验收了什么

机器人使用固定提交的 Menagerie G1，保留自由浮动根关节、重力和全部 29 个执行器。策略只输出 12 个腿部位置目标，其余 17 个关节保持固定目标；没有固定机器人基座，没有施加外部扶持力。

策略和价值网络均为两层 128 维 Tanh 网络，输入 50 维本体观测、速度命令和相位信息。PPO 的初始参数由种子 125 随机产生。后续阶段只接续本项目自己的检查点；为重新增加探索和进行局部继续训练，两次显式调整动作分布的 `log_std`，保留调整前后哈希和父检查点 SHA256。

`verify_scratch_lineage.py` 用同一种子、相同形状重新构造网络，不读取保存权重或教师策略，重建的初始参数哈希与首轮记录完全一致。然后逐级检查父 ZIP、网络参数、优化器与累计采样，追溯最终策略的随机初始化来源。

验收标准在结果出现前已固定：每个回合连续 500 个控制步、控制周期 0.02 秒、不跌倒、前进至少一米、双脚高度差越过正负 0.015 米并交替至少六次。最终十回合每回合均交替 19 次。新进程重新加载后再检查全部原始状态，而不是只读取成功计数。

仿真时钟、qpos、qvel、控制目标、策略动作、双脚位置和结束标记全部保存。验证程序核对有限值、四元数范数、位置连续性、根部高度与直立程度、无中途重置、权重哈希、重力、自由根关节和外力信息。原生 MUSA 训练及独立评估的 CPU `mj_step` 调用审计均为零。

## 四个实际训练阶段

| 阶段 | 物理采样 | PPO 参数与梯度 | 新增采样 | 学习阶段墙钟 |
|---|---|---|---:|---:|
| 随机初始化 pilot，seed 125 | CPU | S4000 / MUSA | 32768 | 约 14.2 秒 |
| `legged12-v1`，自有检查点续训 | CPU | S4000 / MUSA | 4194304 | 约 436.0 秒 |
| `legged12-v3`，探索与步态课程，seed 127 | CPU | S4000 / MUSA | 8388608 | 约 935.3 秒 |
| 原生 MUSA 物理继续训练，seed 129 | MUSA | S4000 / MUSA | 65536 | 约 71.3 秒 |

最终累计 **12681216 次采样、50635 次 Adam 更新**；四阶段学习时间合计约 24.3 分钟。时间不包含依赖构建、前后评估和视频渲染，且部分阶段与另一个候选实验并发，因此不能把这些数字直接当作 S4000 的独占性能基准。小型 MLP 的 GPU 更新也不意味着一定比 CPU 更快。

CPU 课程结束时，保存权重已在独立原生 MUSA 评估中 10/10 通过，前进约 3.03–3.27 米。追加原生 MUSA PPO 后，新权重再次 10/10 通过。最后一段主要验证 GPU 物理、采样和真实梯度更新的闭环；本次数据不支持宣称这一小段提高了行走能力。

## 为什么先前走满十秒还不能算成功

早期原生 MUSA 从零训练一百万次，仍在约 1.4 秒时跌倒。改用 12 动作任务后，`v1` 虽然能前移约 3.2 米并存活十秒，但脚部交替次数全为零，属于贴地滑步，因此判为 0/10 通过。`v2` 加强滑移惩罚和高度误差后，又退回了站立。

`v3` 保持相同物理模型和 PD 参数，改用摆动期线性离地分数、支撑期脚高分数、落脚时的腾空时间奖励，将相位改为 1 Hz，并重新增加探索噪声。中途检查点在原生 MUSA 上先达到 7/10：十回合都存活十秒并交替抬脚，但三回合距离不足一米。继续训练后才达到全部通过。

这些失败都保留了代码、参数、权重和完整轨迹。奖励改变后，各阶段回报量纲也会改变，不能跨阶段直接比较回报数值；训练回合长度只能说明存活，最终仍以独立步态验收为准。额外的 `v4` 重心课程是独立候选实验，不属于最终权重来源，CPU 内评估为 5/10 通过，五个未通过回合的距离不足一米，结果另行留存。

官方 MuJoCo Playground 的预训练策略迁移与残差 PPO 微调也保留为独立对照。它在微调前就有行走能力，不计入本次从随机权重学习的结果。

## 在 GPUFree 浏览器中复现

已验证环境为 GPUFree MTT S4000 48 GiB、30 CPU / 100 GiB、Ubuntu 22.04、Python 3.10.12、驱动 `5.2.0-server`、MUSA SDK 5.2.0、厂商 `torch==2.11.0.post1`、`torch_musa==2.11.0.post1+b431668`、MuJoCo 3.4.0、SB3 2.7.0、NumPy 1.26.4。完整依赖以仓库的锁定文件和原始环境记录为准。

先在新的独立目录中取项目：

```bash
cd /root/gpufree-data
git clone https://github.com/yfge/gpufree-robotics-lab.git
cd gpufree-robotics-lab
bash scripts/build_vendor.sh
source scripts/env.sh
python scripts/doctor.py --out artifacts/my-preflight.json
```

保留 GPUFree 基础镜像中的厂商 Torch/MUSA。构建会固定源码提交、验证下载哈希，并在本目录私有解包 Mesa，不替换宿主驱动。构建前结束本实验目录的活动训练；不在使用中的共享库上重建。

在 GPUFree Web OS / JupyterLab 中打开 **`G1_From_Scratch.ipynb`**，运行全部单元格。默认 `full` 执行上述课程；`quick` 是真实短训练的流程检查，通常仍会跌倒，不代表学会行走。笔记本末尾给出本轮独立看板入口；训练时也能在新标签页查看 `web/walking.html` 的实际曲线。

命令行等价入口：

```bash
source scripts/env.sh
python scripts/run_g1_scratch.py --mode full --prefix my-g1-scratch-run
```

每次用新的前缀，避免覆盖数据。训练后默认换种子 20261204 重新评估，按结果产生独立验证；失败也会保留，不会自动替换成 Release 中已经训练好的权重。

当前 Pod 上已真实执行完整课程的各个阶段，以及新版笔记本的 quick 流程。新的空 Pod、全新镜像的冷启动，以及所有随机种子的成功率仍未验收。完整模式的可复现基础是固定源码、依赖、种子、四阶段命令和原始代码快照，不能将其扩展解释为任意 GPUFree 镜像都兼容。

## 源码、权重、视频与镜像方案

[GPUFree Robotics Lab 仓库](https://github.com/yfge/gpufree-robotics-lab) 保留代码、补丁、锁定文件和精选证据；[v0.1.0 Release](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.0) 提供完整实验包、独立权重、十秒演示、离线文章及 SHA256。新的完整包包含本次从零训练链、早期失败和预训练对照，各自使用不同运行目录。

- 原生后端：[MooreThreads/mujoco_warp_musa_c](https://github.com/MooreThreads/mujoco_warp_musa_c)，固定 `ff587abf71f3f93adfd293003a9d42268ca2a40c`，标记版本 v0.0.6；两个原生依赖也固定提交和归档哈希。
- G1 模型：[google-deepmind/mujoco_menagerie / unitree_g1](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_g1)，64 个模型文件逐一核验。
- 封装：[Dockerfile.experimental](https://github.com/yfge/gpufree-robotics-lab/blob/main/packaging/Dockerfile.experimental) 复用现有 GPUFree 镜像及 Jupyter/SSH 入口。基础镜像 digest 尚未锁定，模板未完成镜像构建与新 Pod 冷启动验收。

固定后端的完整测试仍是 779 项中 776 通过、2 项盒体边碰撞失败、1 项跳过，退出码 1。图压力路径仍有已记录错误，本项目默认直接步进；已测批量中原生 MUSA 纯物理吞吐也未超过 CPU 线程基准。成功范围是这张 S4000、这组依赖和当前 G1 平面任务，不能扩展为通用兼容或性能保证。

这是一组固定种子、固定平面和固定速度命令的十秒行走结果。复杂地形、强扰动、长时间稳定性、实时浏览器三维交互和实机迁移尚未验证。GPUFree 提供的是可观察、可留底、可继续迭代的机器人训练实验入口。
