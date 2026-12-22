# 在 GPUFree，用国产 GPU 让宇树 G1 从零学会行走

从随机权重练到第 14 轮，宇树 G1 连测 20 次，每次都走满了 10 秒。

可把镜头转到侧面，它一直挺着肚子往后仰。

## 1. 在 gpufree.cn 选一张 S4000

登录 GPUFree，进[摩尔线程专区](https://www.gpufree.cn/market/mthreads)，选 **S4000 / 48GB**，按量计费，GPU 数量选 1。

我们起初用的是 `vLLM MUSA/261118` 镜像。想看实时演示，还要确认镜像支持图形桌面。

![S4000 单卡配置，价格以当前页面为准](assets/onboarding/03-ready-to-create.jpg)

点「立即创建」。在「控制台 → 容器实例」等到「运行中」，打开 JupyterLab，点「＋ → 终端」。

## 2. 配环境，在 GPU 上试训

用 `mthreads-gmi` 确认能看到 S4000。使用 Python 3.10、MUSA 5.2 和 MuJoCo 3.5，保留了镜像自带的 PyTorch 和 torch_musa。

在 GitHub 搜 [yfge/gpufree-robotics-lab](https://github.com/yfge/gpufree-robotics-lab/tree/v0.3.0/experiments/warp-musa-g1)，从 [Releases 的 v0.3.0](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.3.0) 下载源码，再从同页 Assets 下载[后端包 mujoco-warp-musa-s4000-runtime-20261208.zip](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.3.0/mujoco-warp-musa-s4000-runtime-20261208.zip)，在实例上解压。

按后端包里 `REPRODUCE.txt` 第 2 至 5 节建虚拟环境、编译 Warp-MUSA、下载 G1 模型并自检。在同一终端保留 `CHECK_ROOT` 环境变量，进入源码的 `experiments/warp-musa-g1` 目录，运行下面的命令。

```bash
export MUSA_VISIBLE_DEVICES=0
MODEL="$CHECK_ROOT/models/unitree_g1/scene_mjx.xml"
"$CHECK_ROOT/.venv/bin/python" train.py \
  --model "$MODEL" --out first-ppo \
  --recipe legged12-v7 --reset-graph \
  --worlds 32 --steps 256 --rollout 8 \
  --batch 128 --epochs 1 --note first-ppo
```

第 0 张卡同时跑 32 个仿真环境，共采样 256 步。

打开 `first-ppo/result.json` 检查结果。我们实测 `gradient_devices` 显示 `["musa:0"]`，优化器更新了 2 次，`parameters_changed` 为 `true`。

试训只验证 GPU 能跑通。练到第 14 轮累计采样约 3054 万步，参数见 `ROUNDS.md`。

## 3. 同一起点，看第 7 秒

![同一回合第 7 秒，左侧为原版，右侧为续训版](assets/warp-musa-g1/g1-r20.png)

左边的 R14 后仰 32°，走了 1 米。右边的 R20 略微前倾，走了 1.49 米。

两边双脚都交替了 10 次。

原先只要求走满 10 秒、前进至少 1 米、双脚交替至少 6 次，仰着走也能过关。续训时，我们把躯干倾角计入奖励，让 G1 用腰稳住上身，再根据速度调整髋、膝和脚踝。

同样 20 个起始姿态，**平均后仰从 31.6° 降到 0.2°，10 秒平均前进从 1.37 米增至 2.10 米。**

换了 200 个起始姿态，R20 仍摔了 7 次。这些都是平地仿真结果。

## 4. 源码和工具

MuJoCo Warp-MUSA 模拟关节运动和脚底接触，`train.py` 用 PPO 算法更新行走策略。想调整动作得分，改 `g1_scratch_recipe.py`。想从轨迹复算位移和步数，用 `verify_results.py`。

[v0.3.0 的 R20 源码](https://github.com/yfge/gpufree-robotics-lab/tree/v0.3.0/experiments/warp-musa-g1/gait)包含续训和桌面工具。下载同版 `G1-R20.tar.gz`，按包内说明安装配套权重和反馈控制器。

在桌面上打开「G1 步态训练」，按 B 看原版，按 N 看续训版。双击「G1 再训练一轮」，就能边看它走，边看后仰角度怎么变。
