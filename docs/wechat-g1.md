# 在 GPUFree，用国产 GPU 让宇树 G1 从零学会行走

从租用一台 S4000 开始，在浏览器里完成环境检查、机器人仿真、强化学习训练和十秒行走验收。

每轮改动、失败视频和完整源码，都放在这篇文章里。

先看最终结果：**从随机权重出发，保存后的策略在原生 MUSA 物理中独立重载，10 个回合全部连续行走 10 秒，前进 2.47—3.24 米，每回合交替抬脚 19 次。**

[![GPUFree · G1 从随机权重到十秒行走](assets/g1-from-scratch-preview.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.0/gpufree-g1-from-scratch-10s-demo.mp4)

视频：GPUFree S4000 上训练得到的最终策略，真实仿真轨迹，1 倍速。

这条路线经历了摔倒、滑步、退回站立，最后才出现交替迈步。前半段用 CPU 并行采样，后半段切到 S4000 原生 MUSA 物理继续训练；**所有阶段的策略推理、反向传播和参数更新都在 S4000 上**。

图像由 CPU Mesa 渲染，浏览器显示训练曲线和保存的运动视频。

下面从 GPUFree 的选机页面开始。想直接复现成功主线，按步骤操作；想了解为什么这样训练，接着看各轮复盘。文末提供全部项目源码和固定第三方源码下载。

## 01 · 在 GPUFree 租用一台 S4000

打开 [GPUFree 算力自由](https://www.gpufree.cn/)，登录自己的账户。首次使用需要先完成账户注册，并按控制台提示准备可用余额。本文从已经登录的选机页面演示，验证码和支付信息由你自己填写。

进入顶部的 **“摩尔专区”**，点击 **“摩尔线程 S4000 / 48GB”** 卡片，展开租用配置。也可以直接打开 [摩尔线程专区](https://www.gpufree.cn/market/mthreads)。

这次选择：

- 计费方式：**按量计费**。
- 算力区域：**摩尔线程02区**。
- GPU 数量：**1 张 MTT S4000 / 48GB**。
- 配套配置：**30 核 vCPU、100GB 内存**。
- 系统盘：30GB；当前页面基础数据盘为 50GB。先使用基础容量，后面按实际空间决定是否扩容。

![GPUFree S4000 按量实例的真实创建配置](assets/onboarding/03-ready-to-create.jpg)

截图于 2026 年 11 月 28 日采集，当时单卡算力报价为 **1.98 元/小时**，未加购磁盘。

价格、库存、可选区域以你创建时的页面为准；这个价格也不代表整次复现的固定费用。

接着点击 **“选择镜像”** 区域的加号，选中 **`vLLM MUSA/261118`**。这是本次已完成实验使用的 GPUFree 基础镜像，选择它是为了复用已有 MUSA 软件栈。

![GPUFree 选择 vLLM MUSA/261118 镜像](assets/onboarding/02-select-musa-image.jpg)


名字带 vLLM 不影响我们在独立目录中安装 MuJoCo 和训练依赖。

这里需要的是匹配的厂商 Torch、torch_musa 与 MUSA 运行时；普通 CUDA 镜像不能直接照搬。

核对卡数、按量计费、镜像和右侧合计，再点击 **“立即创建”**。实例进入“运行中”后，在 **控制台 → 容器实例** 中点击该实例的 **JupyterLab**。

首次开机要等待镜像拉取和初始化。

![GPUFree 新实例运行中及 JupyterLab 入口](assets/onboarding/07-new-instance-running.jpg)

以后每个读者都应使用自己实例的 JupyterLab 入口，文章不提供他人的 Pod 地址或登录凭据。

## 02 · 打开浏览器终端，检查这台机器

在 JupyterLab 左上角点击“＋”，进入启动页，点击 **“终端”**。后面命令都在这里执行，本地电脑只需要浏览器。

![GPUFree JupyterLab 启动页中的终端入口](assets/onboarding/04-jupyter-terminal-entry.jpg)

先进入数据盘，下载固定版本。若目录已经存在，请换一个新目录名，保留旧实验。

```bash
cd /root/gpufree-data
git clone --branch v0.1.1 https://github.com/yfge/gpufree-robotics-lab.git
cd gpufree-robotics-lab
source scripts/env.sh
python3 scripts/doctor.py --out artifacts/preflight-before-build.json
```

`doctor.py` 会记录设备权限、CPU/内存配额、驱动、固件、编译器和依赖。

再检查一次真实 MUSA 运算：

```bash
python3 - <<'PYCODE'
import importlib.metadata as md
import torch, torch_musa
assert md.version('torch') == '2.11.0.post1'
assert md.version('torch_musa') == '2.11.0.post1'
assert torch_musa.__version__ == '2.11.0.post1+b431668'
assert torch.musa.is_available()
assert 'S4000' in torch.musa.get_device_name(0)
x = torch.tensor([1., 2.], device='musa')
assert float((x * 2).sum().cpu()) == 6.
print(torch.musa.get_device_name(0), 'MUSA 运算通过')
PYCODE
```

本次原始实验的环境如下。`torch_musa` 的发行包版本与模块构建号是两个字段，核对时要分别看。

| 项目 | 实测版本 |
|---|---|
| 系统 / Python | Ubuntu 22.04 x86_64 / 3.10.12 |
| 驱动 / 固件 | 5.2.0-server / MTBios 3.4.8 |
| MUSA SDK | 5.2.0 |
| Torch 发行包 | 2.11.0.post1 |
| torch_musa 发行包 | 2.11.0.post1 |
| torch_musa 模块构建号 | 2.11.0.post1+b431668 |
| MuJoCo / SB3 / NumPy | 3.4.0 / 2.7.0 / 1.26.4 |

![新建 GPUFree S4000 实例的 MUSA 运行时检查](assets/onboarding/08-fresh-pod-musa-check.jpg)

检查输出应包含 S4000 设备名称、匹配的 Torch/torch_musa 版本，以及结果为 6 的张量运算。

如果设备不可见、版本不匹配或运算失败，先解决环境问题，再开始训练。

本文不涉及修改宿主机驱动、固件或生产集群。

## 03 · 构建后端，先让 G1 出现在画面里

最初搜索的 `MooreThreads/mujoco_warp_musa` 入口为空。继续核验官方仓库后，实际找到并编译的是 **[mujoco_warp_musa_c](https://github.com/MooreThreads/mujoco_warp_musa_c)**。本项目固定在 v0.0.6 对应提交，并锁定其两个原生依赖；G1 模型来自官方 **[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_g1)**。

在刚才的终端执行：

```bash
bash scripts/build_vendor.sh
source scripts/env.sh
python scripts/doctor.py --out artifacts/preflight-after-build.json
python scripts/verify_model.py
```

脚本会下载并校验固定源码、核对 G1 的 64 个模型文件，在项目目录编译原生库，并安装固定 Python 依赖。

它保留镜像已有的厂商 Torch/MUSA。遇到下载或构建错误，保留日志，不要跳过后继续宣称安装成功。

`verify_model.py` 应输出 `Verified 64 official model files`。依赖提交和 SHA256 见 `packaging/source-lock.json`，本轮原生库哈希保存在 `artifacts/built-libraries.sha256`。

先渲染一张静态图，确认模型、网格和图形库都能用：

```bash
python - <<'PYCODE'
from pathlib import Path
import mujoco, imageio.v2 as imageio
m = mujoco.MjModel.from_xml_path('reference/sources/menagerie/unitree_g1/scene_mjx.xml')
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
m.vis.global_.offwidth, m.vis.global_.offheight = 960, 540
r = mujoco.Renderer(m, height=540, width=960)
c = mujoco.MjvCamera()
c.distance, c.azimuth, c.elevation = 3.2, 125, -16
c.lookat[:] = [0, 0, .7]
r.update_scene(d, camera=c)
Path('artifacts').mkdir(exist_ok=True)
imageio.imwrite('artifacts/g1-render-check.png', r.render())
r.close()
PYCODE
```

在左侧文件列表中打开 `artifacts/g1-render-check.png`，应看到完整 G1 和地面。原始镜像部分图形库存在问题，我们将 Mesa 放在项目私有目录，用 CPU llvmpipe 成像。

这一步只验证渲染，不代表已经训练。

![GPUFree 上的 G1 模型渲染检查](assets/onboarding/10-g1-original-render.png)

检查自己生成的图像，确认机器人模型完整、地面正常显示。

继续检查 GPU 物理和训练接口：

```bash
python scripts/native_smoke.py --scene g1 --worlds 8 --steps 128 \
  --out artifacts/tutorial-native-smoke
python -m json.tool artifacts/tutorial-native-smoke/result.json
python scripts/g1_locomotion_train.py --mode scratch --physics musa \
  --recipe legged12-v3 --check --worlds 4 --out artifacts/tutorial-gait-check
```

检查 MUSA 状态、共享指针、有限数值和首步 CPU 数值对照；32 个控制步应推进约 0.64 秒。这个最小检查会主动做 CPU 对照积分，

后面正式原生训练才要求 CPU `mj_step` 调用为零。

## 04 · 先把“学会走路”的标准写清楚

只看训练曲线，很容易把滑步当成行走。

本次任务使用固定平面、0.4 m/s 前进命令，初始关节扰动为正负 0.005 rad；另外注明的 v4 旁路将速度命令降到 0.2 m/s。

我们固定了同一套验收标准：

1. 10 个评估回合，每个连续运行 500 步，每步 0.02 秒，也就是 10 秒。
2. 全程不跌倒、不在中途重置，前进至少 1 米。
3. 双脚高度差交替越过正负 0.015 米，至少交替 6 次。

视频保留每轮固定第一环境的完整回合，短失败视频按真实终止时间结束。

最终是否通过，看全部十回合的原始轨迹。

想先确认整条操作链能运行，可以执行一个短流程：

```bash
python scripts/run_g1_scratch.py --mode quick --prefix first-quick-check
```

quick 会真实采样、更新参数、切到原生 MUSA 重载，并生成看板。它的采样量不足以学会行走；看到机器人约一秒后摔倒，并不意外。

下面的完整训练会从另一个全新随机网络起步。

## 05 · 从随机权重开始，逐步训练

给本次实验一个新名字。以下训练命令应在同一个终端执行；重开终端时恢复这个名称，才能接续正确的检查点。

```bash
source scripts/env.sh
G1_RUN="g1-tutorial-$(date +%Y%m%d-%H%M%S)"
printf '%s\n' "$G1_RUN"
```

为方便逐轮对照，这里也提供一段 **2 分 17.52 秒的完整结果合集**：18 个回合均按原始 25 fps、1 倍速播放，每轮前加 2 秒标题卡；摔倒回合没有拉长到十秒。

[![GPUFree · 18 轮真实训练与验证结果合集](assets/g1-from-scratch-preview.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.2/gpufree-g1-all-18-rounds.mp4)

下面每轮同时保留独立视频和合集中的起始时间，方便对照改动。

### 第一次尝试：后端能训练，机器人仍会摔

最初只跑 2048 次采样，用 CPU 物理检查 Gym 接口、MUSA 梯度和保存功能。结果第 60 步结束，约 1.2 秒，未形成步态。

[![GPUFree · CPU 初步训练 2048 次 · CPU 物理 / MUSA 策略 · 1.2 秒 · 60 步后跌倒，未学会行走](assets/rounds/cpu_smoke.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-cpu_smoke.mp4)

视频 01 · 合集 00:02.00 开始 · CPU 初步训练 2048 次｜1.2 秒｜CPU 物理 / MUSA 策略。

随后换到原生 MUSA 物理：32 个环境、29 个动作、131072 次采样。目标是验证 GPU 状态、接触物理与 PPO 参数更新真的接通。结果仍在约 1.4 秒后摔倒。

[![GPUFree · 早期原生 29 动作训练 · MUSA 物理 / MUSA 策略 · 1.4 秒 · 早期任务，未学会行走](assets/rounds/early.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-early.mp4)

视频 02 · 合集 00:05.20 开始 · 早期原生 29 动作训练｜1.4 秒｜MUSA 物理 / MUSA 策略。

这一早期运行使用图执行；后来图压力测试出现错误，正式教程改用直接步进。一次小规模运行成功，只能说明当次通路跑过。

### 做一个预训练对照，确认已有步态能跑

为了区分模型/后端问题和学习配方问题，试用了官方行走 actor：冻结原 actor，只训练随机残差网络，128 个环境、131072 次采样。

[![GPUFree · 预训练 actor 冻结后的残差对照 · MUSA 物理 / MUSA 策略 · 10 秒 · 预训练对照，排除从零结果](assets/rounds/control.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-control.mp4)

视频 03 · 合集 00:08.60 开始 · 预训练 actor 冻结后的残差对照｜10 秒｜MUSA 物理 / MUSA 策略。

它在微调前就能走十秒，微调后为 10/10。这个对照说明已有控制器能运行；从零训练的验收另开一条权重链。

### 去掉已有 actor，训练一百万次仍失败

接着完全移除官方 actor，保留当时的 103 维观测，只控制 12 个腿部目标，动作尺度 0.25 rad。原生 MUSA 采样 1048576 次后，平均存活约 1.41 秒，0/10 达标。

[![GPUFree · 去掉 actor 后从零训练一百万次 · MUSA 物理 / MUSA 策略 · 1.4 秒 · 0/10](assets/rounds/legacy.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-legacy.mp4)

视频 04 · 合集 00:20.60 开始 · 去掉 actor 后从零训练一百万次｜1.4 秒｜MUSA 物理 / MUSA 策略。

这次失败说明，延长采样仍未解决当前任务的跌倒问题。

于是重新检查模型、PD 控制、观测与奖励设计。

### pilot：重新简化任务，建立自己的随机初始化起点

新的任务改用锁定的 Menagerie 模型和 home 姿态，将观测从 103 维减到 50 维，动作保留 12 个腿部目标，尺度从 0.25 调到 0.5 rad；另外 17 个关节保持固定目标。

每侧腿 Kp 为 `[100,100,100,150,40,40]`，Kd 为 `[2,2,2,4,2,2]`。Kd 放在执行器速度偏置中，腿部被动阻尼置零，避免重复叠加。

采样改为 16 个持久 CPU 工作线程，策略推理和 PPO 更新仍用 S4000。已测纯物理基准中，MUSA 直接步进并未超过 CPU 线程基准，因此先用这条路线迭代任务，再回到 GPU 物理验证。

```bash
python scripts/g1_locomotion_train.py \
  --mode scratch --physics cpu --recipe legged12-v1 \
  --worlds 128 --rollout-steps 128 --batch-size 512 --epochs 10 \
  --optimizer foreach --defer-render --steps 32768 --seed 125 \
  --out "artifacts/${G1_RUN}-pilot"
```

这里没有加载检查点，策略/价值网络均为两层 128 维 Tanh 网络，从 seed 125 随机初始化。32768 次采样、约 14.2 秒学习后，仍为 0/10。

[![GPUFree · 随机初始化 pilot · CPU 物理 / MUSA 策略 · 1.28 秒 · 0/10](assets/rounds/pilot.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-pilot.mp4)

视频 05 · 合集 00:24.00 开始 · 随机初始化 pilot｜1.28 秒｜CPU 物理 / MUSA 策略。

这次同时调整了模型、控制和任务条件，无法把结果归因到其中一个参数。pilot 的意义是建立可追溯的起点。

### v1：能站十秒、能前移，但在滑步

接续自己的 pilot，追加 4194304 次采样：

```bash
python scripts/g1_locomotion_train.py \
  --mode scratch --physics cpu --recipe legged12-v1 \
  --worlds 256 --rollout-steps 64 --batch-size 1024 --epochs 5 \
  --optimizer foreach --defer-render --steps 4194304 --seed 125 \
  --resume "artifacts/${G1_RUN}-pilot/policy.zip" \
  --out "artifacts/${G1_RUN}-v1"
```

pilot 的时间剖析显示，频繁 PPO 更新和框架调度占了不少时间。因此环境数 128→256、rollout 长度 128→64、batch 512→1024、epoch 10→5；每批采集量仍为 16384。

约 436 秒后，十个回合都能存活十秒，前移约 3.2 米。但双脚交替次数为零，行走验收 **0/10**。

[![GPUFree · v1 稳定前移但滑步 · CPU 物理 / MUSA 策略 · 10 秒 · 0/10](assets/rounds/v1.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v1.mp4)

视频 06 · 合集 00:27.28 开始 · v1 稳定前移但滑步｜10 秒｜CPU 物理 / MUSA 策略。

视频暴露了曲线没说明的问题：机器人找到了一种贴地移动的办法。接下来需要让抬脚、落脚和前进同时得到合理反馈。

### v2：想抑制滑步，却退回站立

从 v1 接续，追加约 419 万次采样。目标脚高 0.10→0.06 米，速度跟踪 sigma 0.25→0.06，脚高 Gaussian 奖励权重 1→2、误差尺度 0.01→0.0016；脚低于 0.015 米时增加权重 3 的滑移代价，yaw 奖励移除常数项，entropy 设为 0.003，seed 126。

设计意图是拉开滑步与迈步的收益。实际累计 8421376 次采样后，只前移约 0.05 米，双脚交替仍为零，**0/10**。

[![GPUFree · v2 退回站立 · CPU 物理 / MUSA 策略 · 10 秒 · 0/10](assets/rounds/v2.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v2.mp4)

视频 07 · 合集 00:39.28 开始 · v2 退回站立｜10 秒｜CPU 物理 / MUSA 策略。

较强的滑移约束与已经缩小的探索，可能使站立成为更容易保持的选择。这是对结果的解释，还没有单因素实验来证明因果。

下一轮回到会前移的 v1 检查点。

### v3：重新鼓励离地与落脚，开始交替迈步

v3 的重点是让探索到的小幅抬脚得到连续反馈：

- 脚高奖励改为“摆动期线性离地分数＋支撑期脚高分数”。
- 增加落脚时的腾空时间奖励，权重 4、阈值 0.1 秒、上限 0.4 秒。
- 相位频率 1.5→1 Hz，目标脚高 0.10→0.06 米。
- 速度跟踪 sigma 调为 0.16，脚高低于 0.01 米时的滑移代价降到权重 0.5。
- `log_std` 重设为 -0.9，初始标准差约 0.407；entropy 调为 0.01，重新鼓励探索。

重设探索分布不重置 actor 权重。这里接续 **v1**，跳过失败的 v2：

```bash
python scripts/g1_locomotion_train.py \
  --mode scratch --physics cpu --recipe legged12-v3 \
  --worlds 256 --rollout-steps 64 --batch-size 1024 --epochs 5 \
  --optimizer foreach --entropy-coef 0.01 --reset-log-std -0.9 \
  --defer-render --steps 8388608 --seed 127 \
  --resume "artifacts/${G1_RUN}-v1/policy.zip" \
  --out "artifacts/${G1_RUN}-v3"
```

中途检查点放到原生 MUSA 新进程里，先达到 **7/10**。十回合均存活十秒，双脚有 12—16 次交替，但三回合前进不足一米。

[![GPUFree · v3 中途独立 MUSA 检查点 · MUSA 物理 / MUSA 策略 · 10 秒 · 7/10](assets/rounds/v3_mid.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v3_mid.mp4)

视频 08 · 合集 00:51.28 开始 · v3 中途独立 MUSA 检查点｜10 秒｜MUSA 物理 / MUSA 策略。

继续训练，约 935 秒后，累计 12615680 次采样。CPU 训练内评估达到 **10/10**，前进约 2.84—3.23 米、交替 19 次；保存权重再经原生 MUSA 独立重载，也达到 10/10。

[![GPUFree · v3 完成后的 CPU 训练内评估 · CPU 物理 / MUSA 策略 · 10 秒 · 10/10](assets/rounds/v3.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v3.mp4)

视频 09 · 合集 01:03.28 开始 · v3 完成后的 CPU 训练内评估｜10 秒｜CPU 物理 / MUSA 策略。

这轮同时修改奖励、探索并增加训练量。能确认的是整套配方在本次运行中学出了步态，单个奖励项的作用仍需消融实验。

### v4 旁路：加强重心引导，结果只有 5/10

另从 v1 开始试了一条重心课程：沿用 v3 奖励形式，脚部相位权重 2→10，目标脚高 0.06→0.05 米，相位频率 1→0.8 Hz；骨盆横向目标设为“双脚中点 y 坐标减去 `0.07 × sin(phase)`”，权重 5、sigma 0.0036。速度命令从 0.4 降到 0.2 m/s，探索重设为 -0.9、entropy 0.01，以 seed 128 再训练约 839 万次。

思路是让抬脚与重心转移更协调，奖励只使用状态，没有教师动作。结果每回合交替 15 次，但五回合前进不足一米，只得到 **5/10**。

[![GPUFree · v4 旁路重心课程 · CPU 物理 / MUSA 策略 · 10 秒 · 5/10](assets/rounds/v4.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v4.mp4)

视频 10 · 合集 01:15.28 开始 · v4 旁路重心课程｜10 秒｜CPU 物理 / MUSA 策略。

最终采用 v3 路线，v2 和 v4 都没有进入最终权重链。

### 最后一段：切回 S4000 原生 MUSA 物理继续训练

已有步态后，将物理从 CPU 切到 MUSA。环境数 256→128、batch 1024→512；学习率从 0.0003 降到 0.0001，entropy 从 0.01 降到 0.001，探索 `log_std` 调到 -1.5，减少破坏已有步态的风险。

```bash
python scripts/g1_locomotion_train.py \
  --mode scratch --physics musa --recipe legged12-v3 \
  --worlds 128 --rollout-steps 64 --batch-size 512 --epochs 5 \
  --optimizer foreach --entropy-coef 0.001 --reset-log-std -1.5 \
  --learning-rate 0.0001 --defer-render --steps 65536 --seed 129 \
  --resume "artifacts/${G1_RUN}-v3/policy.zip" \
  --out "artifacts/${G1_RUN}-native-training"
```

追加 65536 次真实采样，约 71.3 秒，新增 212 次 Adam 更新。参数哈希发生变化，物理状态、策略参数和梯度均在 MUSA，CPU `mj_step` 调用为零，训练内评估 10/10。

[![GPUFree · 原生 MUSA 物理继续训练 · MUSA 物理 / MUSA 策略 · 10 秒 · 10/10](assets/rounds/native.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-native.mp4)

视频 11 · 合集 01:27.28 开始 · 原生 MUSA 物理继续训练｜10 秒｜MUSA 物理 / MUSA 策略。

这段验证了原生 GPU 物理与 PPO 的闭环。它没有让行进距离超过此前 v3 的独立评估，不能据此说步态质量进一步提升。

成功主线为：**随机 pilot → v1 → v3 → 原生 MUSA 继续训练**。累计 12681216 次采样、50635 次 Adam 更新。学习时间合计约 24.3 分钟，不含构建、评估与渲染；当时还有候选实验并发，这个数字不能当作硬件性能排行榜。

## 06 · 新进程重新加载，验收真正的十秒

结束训练后，用新进程加载保存的权重：

```bash
python scripts/verify_scratch_lineage.py \
  --training "artifacts/${G1_RUN}-native-training"
python scripts/g1_locomotion_evaluate.py \
  --policy "artifacts/${G1_RUN}-native-training/policy.zip" \
  --mode scratch --recipe legged12-v3 --seed 20261204 \
  --out "artifacts/${G1_RUN}-native-evaluation"
```

先看本次 `result.json` 的 `walking_10s_episodes_passed`。达到 10 后，再核算全部轨迹：

```bash
python scripts/verify_walking_evidence.py \
  --run "artifacts/${G1_RUN}-native-evaluation" \
  --training "artifacts/${G1_RUN}-native-training"
```

验收脚本会检查随机初始化来源、父检查点哈希、保存权重一致性，以及仿真时钟、重力、自由根关节、零外力、状态连续性和全程无重置。`20261204` 是固定随机种子，不是实验日期。

本次最终独立评估 **10/10**：连续十秒，前进 **2.47—3.24 米**，每回合交替 **19 次**。

[![GPUFree · 最终权重新进程独立重载 · MUSA 物理 / MUSA 策略 · 10 秒 · 10/10](assets/rounds/reloaded.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-reloaded.mp4)

视频 12 · 合集 01:39.28 开始 · 最终权重新进程独立重载｜10 秒｜MUSA 物理 / MUSA 策略。

如果你自己这一轮未达到标准，保留失败文件和视频，再调整配方。不要换成文末下载的成功权重，作为自己本轮训练达标的证据。

## 07 · 在 GPUFree 浏览器里看曲线和运动

训练时已经保存轨迹，下面只做成像和整理，不重新积分动力学：

```bash
python scripts/render_walking_run.py --run "artifacts/${G1_RUN}-pilot" --label before
python scripts/render_walking_run.py --run "artifacts/${G1_RUN}-pilot" --label after
python scripts/render_walking_run.py --run "artifacts/${G1_RUN}-v1" --label after
python scripts/render_walking_run.py --run "artifacts/${G1_RUN}-v3" --label after
python scripts/render_walking_run.py --run "artifacts/${G1_RUN}-native-training" --label after
python scripts/g1_walking_dashboard.py \
  --run "artifacts/${G1_RUN}-native-training" \
  --evaluation "artifacts/${G1_RUN}-native-evaluation" \
  --initial "artifacts/${G1_RUN}-pilot"
```

已有视频的对应渲染命令可以跳过。在 JupyterLab 左侧打开 `web/`，找到本次的 `<G1_RUN>-native-training.html`。如需要直接浏览，沿用自己 Pod 域名与登录会话，将路径换为：

```text
/files/gpufree-data/gpufree-robotics-lab/web/<本次 G1_RUN>-native-training.html
```

![GPUFree 浏览器中的真实训练曲线与验收看板](assets/onboarding/05-browser-training-dashboard.jpg)

页面把采样量、存活曲线、随机策略视频、最终独立评估视频和十回合验收表放在一起。这里展示的是训练日志和保存轨迹的视频，实时浏览器三维交互还没有实现。

需要自己的报告和演示视频，执行：

```bash
python scripts/g1_scratch_report.py \
  --training "artifacts/${G1_RUN}-native-training" \
  --evaluation "artifacts/${G1_RUN}-native-evaluation" \
  --out "artifacts/${G1_RUN}-figures"
python scripts/make_walking_demo.py \
  --run "artifacts/${G1_RUN}-native-training" \
  --evaluation "artifacts/${G1_RUN}-native-evaluation" \
  --out "artifacts/${G1_RUN}-10s-demo.mp4"
```

![GPUFree 实际训练过程、十回合距离与双脚轨迹](assets/g1-from-scratch-validation.png)

熟悉各阶段后，也可打开 `G1_From_Scratch.ipynb` 逐格运行，或用一个命令执行成功主线：

```bash
python scripts/run_g1_scratch.py --mode full --prefix another-new-run
```


这个命令仍然会真实从随机初始化训练。它自动接续 pilot、v1、v3 和原生 MUSA 阶段；v2、v4 是复盘分支，未放进成功主线。

## 08 · 用完下载结果，再去控制台关机

每轮 `artifacts/` 都保留配置、代码快照、权重、父检查点哈希、指标、TensorBoard 和原始轨迹。

先下载本次需要的实验目录与视频，再回 GPUFree **控制台 → 容器实例 → 关机**，确认显示“已关机”。

![GPUFree 实例已关机](assets/onboarding/09-verification-pod-stopped.jpg)

按量实例关机后停止算力计费；已购买的扩容磁盘仍可能继续计费。连续关机七天后实例会释放，所以需要长期保存的源码、权重和日志应另行备份。**“释放”会删除数据**，不能用它代替普通关机。[GPUFree 计费与数据保留说明](https://www.gpufree.cn/docs/guide/instance/qa.html)

## 还有六段短流程视频，也一并留底

这些是入口和修复验证，训练量很小。它们与正式步态训练分开记录；旧 Notebook 的某一 G1 轮完成，也不代表整本 Notebook 的后续单元都成功。

**短流程 1：图模式入口。** 8 环境、4096 次采样、4 epochs，用于检查原生训练与 Notebook 执行，1.28 秒后跌倒。

[![GPUFree · Notebook 短流程：g1-native-notebook-20261128-154714-312556 · MUSA 物理 / MUSA 策略 · 1.28 秒 · 短验证，不计行走成功](assets/rounds/nb1547.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nb1547.mp4)

视频 13 · 合集 01:51.28 开始 · Notebook 短流程：g1-native-notebook-20261128-154714-312556｜1.28 秒｜MUSA 物理 / MUSA 策略。

**短流程 2：关闭 host early-exit。** 保留 8 环境和 4096 次采样，检查这个选项变化后的运行；约 1.24 秒后跌倒，没有行走成功。

[![GPUFree · Notebook 短流程：g1-native-notebook-20261128-160955-621776 · MUSA 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功](assets/rounds/nb1609.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nb1609.mp4)

视频 14 · 合集 01:54.56 开始 · Notebook 短流程：g1-native-notebook-20261128-160955-621776｜1.24 秒｜MUSA 物理 / MUSA 策略。

**短流程 3：切换直接步进。** 关闭图执行和 host early-exit，检查修复后的入口；仍为 4096 次采样，约 1.24 秒后跌倒。这个变化用于稳定执行，不等同奖励改进。

[![GPUFree · Notebook 短流程：g1-native-notebook-20261128-165921-989714 · MUSA 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功](assets/rounds/nb1659.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nb1659.mp4)

视频 15 · 合集 01:57.80 开始 · Notebook 短流程：g1-native-notebook-20261128-165921-989714｜1.24 秒｜MUSA 物理 / MUSA 策略。

**短流程 4：预训练残差 Notebook。** 16 环境、16384 次采样，视频走满十秒；因为加载了已有 actor，只作为入口对照。

[![GPUFree · Notebook 短流程：g1-walking-notebook-20261128-193615-982129 · MUSA 物理 / MUSA 策略 · 10 秒 · 预训练对照，排除从零结果](assets/rounds/nbteacher.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nbteacher.mp4)

视频 16 · 合集 02:01.04 开始 · Notebook 短流程：g1-walking-notebook-20261128-193615-982129｜10 秒｜MUSA 物理 / MUSA 策略。

**短流程 5：新版从零 Notebook pilot。** CPU 物理、MUSA 策略，16384 次随机初始化采样；约 1.24 秒后跌倒。

[![GPUFree · Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-pilot · CPU 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功](assets/rounds/nbpilot.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nbpilot.mp4)

视频 17 · 合集 02:13.04 开始 · Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-pilot｜1.24 秒｜CPU 物理 / MUSA 策略。

**短流程 6：新版 Notebook 原生继续训练。** 接续上一短流程，在 8 个 MUSA 物理环境追加 1024 次采样，累计 17408；约 1.24 秒后跌倒。它验证保存与重载通路，没有达到行走标准。

[![GPUFree · Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-native-training · MUSA 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功](assets/rounds/nbnative.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nbnative.mp4)

视频 18 · 合集 02:16.28 开始 · Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-native-training｜1.24 秒｜MUSA 物理 / MUSA 策略。

## 这次做到哪里，还有哪些问题

GPUFree 上已经完成的是：真实随机初始化训练、S4000 上的策略更新、原生 MUSA 物理继续训练与独立十秒验收，以及浏览器中的曲线和视频展示。固定平面、固定前进命令、有限初始扰动下的结果有完整留底。

后端仍有边界：先前 779 项测试中，776 通过、2 项盒体边碰撞失败、1 项跳过，整体退出码为 1；图压力问题未修复，当前使用直接步进。复杂地形、强扰动、长期稳定和实机迁移尚未验收。详见仓库的[失败记录](https://github.com/yfge/gpufree-robotics-lab/blob/v0.1.1/docs/failures.md)。

现有[镜像封装模板](https://github.com/yfge/gpufree-robotics-lab/blob/v0.1.1/packaging/Dockerfile.experimental)会复用 GPUFree 的 Jupyter/SSH 设施。同款基础镜像的新建实例与 MUSA 基础运行时已核对；新封装镜像的构建、digest 固定和冷启动尚未验收，本文先按基础镜像加构建脚本复现。

## 完整源码、逐轮视频和权重下载

建议先收藏仓库，再开自己的 GPUFree S4000 实例，从步骤 01 开始复现。对照文章中的失败结果，往往比只看最终十秒视频更容易找到问题。

- **[GitHub 完整项目：yfge/gpufree-robotics-lab](https://github.com/yfge/gpufree-robotics-lab)**：训练脚本、Notebook、依赖锁、构建和验收入口。
- **[完整源码包 v0.1.1](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/gpufree-robotics-lab-v0.1.1-source.tar.gz)**：全部项目源码、固定的三份第三方原生源码及原始归档、G1 模型、补丁和历史代码快照。厂商 SDK/Torch 由匹配基础镜像提供。
- **[全部项目源码全文](https://github.com/yfge/gpufree-robotics-lab/blob/v0.1.1/docs/full-source.md)**：逐文件完整展开，附 SHA256，方便直接参考。
- **[18 轮结果视频下载包](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/gpufree-g1-round-videos-v0.1.1.tar.gz)**：全部独立 MP4、来源轨迹与哈希清单，包含失败轮和预训练对照。
- **[公众号逐轮结果合集](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.2/gpufree-g1-all-18-rounds.mp4)**：18 轮原速完整视频及逐轮标题，可集中插入公众号；[章节与来源清单](https://github.com/yfge/gpufree-robotics-lab/blob/v0.1.2/docs/wechat-round-chapters.json)。
- **[逐轮视频与元数据](https://github.com/yfge/gpufree-robotics-lab/blob/v0.1.1/docs/round-videos.json)**：核对后端、采样量、视频时长和文件来源。
- **[原始实验、最终权重与失败现场 v0.1.0](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.0)**：用于核验本文已完成的结果；复现从零训练时无需加载其中的成功权重。
- **[下载文件校验清单](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/SHA256SUMS)**：下载后用 `sha256sum -c SHA256SUMS --ignore-missing` 校验。

GPUFree 体验入口：[www.gpufree.cn/market/mthreads](https://www.gpufree.cn/market/mthreads)。逐条命令的补充说明见[原始技术教程](https://github.com/yfge/gpufree-robotics-lab/blob/v0.1.1/docs/from-scratch.md)。

本文环境与界面核对日期：2026 年 11 月 28 日。训练证据基线为 v0.1.0，源码与逐轮视频包为 v0.1.1，公众号排版与视频合集为 v0.1.2。
