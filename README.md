# GPUFree Robotics Lab · GPUFree 机器人实验室

**在 GPUFree 浏览器里，用国产 GPU 做机器人仿真与强化学习。**

基于 GPUFree MTT S4000 Pod，复用现有 Web OS / JupyterLab、MUSA SDK 和厂商 PyTorch，连接宇树 G1、原生 MUSA MuJoCo、PPO、训练曲线和评估视频。目标是让用户创建 GPUFree Pod 后，能在浏览器里复现机器人学习过程。

## 宇树 G1 续训 · 从走满十秒到减少后仰

[下载 v0.3.0](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.3.0) · [R20 桌面包和权重](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.3.0/G1-R20.tar.gz) · [10 秒步态对比](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.3.0/G1-compare.mp4)

在摩尔线程 MTT S4000 上，G1 从随机权重练到第 14 轮，已经能走满 10 秒，但上身明显后仰。我们继续用 PPO 训练，并加入腰部姿态、摆臂和速度反馈。**在相同的 20 个仿真起点上，R20 平均后仰从 31.6° 降至 0.2°，10 秒平均前进从 1.37 米增至 2.10 米。** 新版平均前倾分量约 3.2°。

[![同起点第 7 秒，左为 R14，右为 R20](docs/assets/warp-musa-g1/g1-r20.png)](docs/wechat-warp-g1.md)

[短文与同屏对比](docs/wechat-warp-g1.md) · [续训、桌面演示和复测](experiments/warp-musa-g1/gait/README.md) · [按批次查看测试数据](experiments/warp-musa-g1/gait/evidence/summary.json)

扩展评估中，用于比较候选的一批通过 98/100，另一批独立复测通过 95/100。仍有滑步和跌倒，只验证过平地仿真。

### 复现第 14 轮基线

Warp-MUSA 版基线从随机初始化累计训练 30,539,776 步。仿真采样、策略推理、反向传播和 Adam 更新运行在 MUSA。R20 的反馈参数另用 CPU MuJoCo 搜索。v0.2.0 发布包对应第 14 轮，使用续训版时请配套加载 R20 控制器和权重。

[环境与训练命令](experiments/warp-musa-g1/README.md) · [14 轮训练记录](experiments/warp-musa-g1/ROUNDS.md) · [设备与梯度证据](experiments/warp-musa-g1/evidence/) · [v0.2.0 基线权重与原始视频](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.2.0)

## 历史实验：旧 `_c` 后端

以下为此前独立保留的实验及教程，CPU/GPU分工与新版不同；后续旧版命令使用旧入口。新版入口是 `experiments/warp-musa-g1/README.md`。

**旧 `_c` 后端课程链的 G1 已从随机权重学会十秒行走：最终保存权重在原生 MUSA 新进程中 10/10 回合通过，前进约 2.47–3.24 米，每回合交替抬脚 19 次。没有加载预训练 actor。** 训练链明确采用 CPU 物理课程采样、全程 S4000 / MUSA 策略更新，以及最后的原生 MUSA 物理 PPO 继续训练。

[![GPUFree S4000 G1 从随机权重学会十秒行走](docs/assets/g1-from-scratch-preview.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.0/gpufree-g1-from-scratch-10s-demo.mp4)

[查看实验发布包](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.0) · [从随机权重学会行走：技术文章](docs/from-scratch.md) · [原生后端实测](docs/article.md) · [失败记录](docs/failures.md) · [实验留底](evidence/README.md)

新版 **[逐步复现教程](docs/from-scratch.md)** 已加入 18 段逐轮结果视频、每次调整的参数与思路，以及 [全部项目源码全文](docs/full-source.md)。教程和完整源码附件见 [v0.1.1](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.1)；原始实验留底保留在 v0.1.0。

新增 **[公众号从 0 到 1 图文教程](docs/wechat-g1.md)**：从 GPUFree 选机、选镜像、开通实例和打开终端开始，保留每轮调整思路与视频，文末附完整源码；[18 轮原速视频合集](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.2/gpufree-g1-all-18-rounds.mp4) 可用于公众号视频素材。排版稿、离线参考版和全部发布素材见 [v0.1.2](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.2)，操作见[公众号发布说明](docs/wechat-publishing.md)。

## 从随机权重开始

完成下方基础构建后，在 GPUFree JupyterLab 打开 **`G1_From_Scratch.ipynb`**。完整课程先使用 CPU 物理采样和 S4000 / MUSA 策略训练，再进入原生 MUSA 物理执行真实 PPO 更新和独立验收；不加载官方预训练 actor。所有阶段保持分开的配置、代码快照、权重和轨迹，见 [从零训练记录](docs/from-scratch.md)。

```bash
source scripts/env.sh
python scripts/run_g1_scratch.py --mode full --prefix my-g1-scratch-run
```

## 独立对照：官方基策略 + S4000 真实微调

在 GPUFree MTT S4000 上完成 **131,072 次真实采样、137 次 Adam 更新**。残差策略参数与梯度位于 MUSA；训练后 10/10 个回合连续行走 10 秒，前进约 5.14–5.18 米并交替抬脚。新进程重新加载权重、换种子后再次 10/10 通过，保存权重哈希匹配。

**训练方式是冻结官方预训练 G1 actor，在 S4000 上训练残差控制器。官方基策略在微调前也能走满十秒；本结果不能解释为从随机权重学会步态。** 此前从零训练的简化 G1 任务仍会跌倒，其结果和权重保持独立。

完成下方基础构建后，在 GPUFree JupyterLab 打开 **`G1_Walking.ipynb`**，或执行：

```bash
source scripts/env.sh
python -m pip install --no-deps -r packaging/requirements-g1.txt
python scripts/fetch_g1_reference.py
python scripts/g1_locomotion_train.py --mode fine-tune --worlds 128 --steps 131072 --seed 123 --out artifacts/g1-walking-my-run
python scripts/g1_walking_dashboard.py --run artifacts/g1-walking-my-run
```

浏览器看板为 `web/walking.html`，沿用当前 Pod 的 Jupyter `/files/` 入口。完整来源、验收标准、CPU/GPU 分工和命令见 [十秒行走实测文章](docs/g1-walking-10s.md)。

## 已完成的真实实验

| 项目 | GPUFree S4000 实测结果 |
|---|---|
| G1 原生 GPU 物理 | 真实接触仿真；状态位于 `musa:0`；短程 CPU 数值对照通过 |
| 早期 G1 PPO 训练 | 简化任务从随机权重采样 131,072 次，32 并行环境，5,120 次 Adam 更新；**仍会跌倒，未学会稳定行走** |
| 最小平衡任务 | 从随机权重训练 131,072 次；10/10 个评估回合达到 1,000 步；学习阶段约 218 秒 |
| 从零行走主结果 | 累计 12,681,216 次采样；CPU 物理课程 + 原生 MUSA 物理继续训练；全程策略与梯度在 MUSA；最终独立验收 10/10 |
| 原生阶段审计 | 物理状态、策略参数和梯度在 MUSA；原生阶段 CPU `mj_step` 调用审计为 0 |
| 浏览器体验 | Jupyter 笔记本、曲线、训练前后视频；沿用 GPUFree 现有访问入口 |
| 后端测试 | 779 项中 776 通过、2 项盒体边碰撞失败、1 项跳过，进程退出码 1 |

早期简化 G1 策略评估平均存活约 1.4 秒，回报下降；参数更新不代表学会行走。预训练微调对照使用专用模型和官方基控制器；从随机权重的主结果另行保留完整训练链。默认入口使用直接步进，图压力路径仍存在未解决错误。当前实测批量中 MUSA 纯物理吞吐低于 CPU 线程基准，详见文章。

## 在 GPUFree Pod 中开始

### 1. 选择匹配的环境

本次验证组合为 Ubuntu 22.04 x86_64、Python 3.10.12、MTT S4000 48 GiB、驱动 `5.2.0-server`、MUSA SDK `5.2.0`、厂商 `torch==2.11.0.post1`、`torch_musa` 发行包 `2.11.0.post1`（模块构建号 `2.11.0.post1+b431668`）。Pod 提供 30 CPU / 100 GiB 内存。基础镜像控制台显示名为 GPUFree `vLLM MUSA / 261118`，registry digest 尚未锁定。

保留 GPUFree 镜像原有 Torch/MUSA。构建脚本会核验版本；其他镜像、驱动和设备组合需要重新验证。图像由 CPU Mesa llvmpipe 渲染。

### 2. 在独立数据盘目录取源码并构建

```bash
cd /root/gpufree-data
git clone https://github.com/yfge/gpufree-robotics-lab.git
cd gpufree-robotics-lab
python3 scripts/fetch_model.py
bash scripts/build_vendor.sh
source scripts/env.sh
python scripts/doctor.py --out artifacts/my-preflight.json
python scripts/verify_model.py
python scripts/native_smoke.py --scene g1 --worlds 8 --steps 128 --out artifacts/my-g1-check
```

官方源码自动按固定提交下载并检查 SHA256；G1 的 64 个文件也逐一核验。Mesa 依赖解到本项目私有目录，不更换宿主驱动。构建前结束本实验目录的活动训练；新的运行使用新名称，避免覆盖数据。

### 3. 打开 GPUFree 浏览器入口

通过该 Pod 的 GPUFree Web OS / JupyterLab 打开 `gpufree-data/gpufree-robotics-lab/Browser_Lab.ipynb`，选择“运行 → 运行所有单元格”。默认 `quick` 模式为 4,096 次采样，检查真实采样和优化；将 `MODE` 改为 `full` 可重新训练 131,072 次。

末尾单元格给出看板入口。默认 Jupyter 根目录为 `/root` 时，路径是 `/files/gpufree-data/gpufree-robotics-lab/web/index.html`。页面每 15 秒更新，训练结束后可播放本次评估视频。先登录该 Pod 的 Jupyter 建立会话；不同部署的 Jupyter 根目录或 URL 前缀需按实际配置调整。

每轮保留独立代码快照、参数、曲线、TensorBoard、检查点、最终权重、评估和轨迹。训练入口从随机权重开始，不自动加载 Release 里的策略。

## 命令行训练与基准

```bash
source scripts/env.sh
python scripts/native_train.py --task g1 --worlds 32 --steps 131072 --seed 42 --out artifacts/my-g1-training
python scripts/native_train.py --task pendulum --worlds 16 --steps 131072 --seed 43 --host-early-stop --out artifacts/my-balance-training
python scripts/dashboard.py
# 结束其他实验后，再测纯物理吞吐。
python scripts/native_benchmark.py --out artifacts/my-g1-throughput
```

`--host-early-stop` 只对倒立摆直接模式开放；G1 严格数值对照未通过，接口禁止启用。`--graph` 为实验选项，不能据个别成功运行宣称图压力路径可用。基准使用固定 home 控制，机器人可能倒下；它不包含策略、奖励、重置和渲染。

CPU 负责 Python 调度、SB3 NumPy 接口、数据传输、评估组织与 Mesa 渲染。DLPack 共享状态指针不等于整个训练无复制。渲染准备使用 CPU `mj_forward`，其中包含前向计算；训练轨迹的动力学积分在 MUSA。

## 下载实验包、权重和视频

大文件统一放在 [v0.1.0 Releases](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.0)，Git 仓库保留可读代码、依赖锁、补丁和精选证据。

| Release 文件 | 内容 |
|---|---|
| `gpufree-g1-musa-repro-20261128.tar.gz` | 早期原生 MUSA 实验快照：固定源码、G1 模型、私有 Mesa、日志、失败、权重、轨迹及视频 |
| `gpufree-musa-official-sources-20261128.tar.gz` | 三份未经本地补丁修改的官方源码归档与哈希 |
| `gpufree-g1-walking-s4000-20261128.tar.gz` | 完整追加发行快照：固定原生源码与依赖、从零训练链、独立验收、失败和对照、权重与轨迹 |
| `g1-from-scratch-musa-final-seed129-policy.zip` | 最终从随机权重训练链的策略；与锁定的 `legged12-v3` 环境配套 |
| `gpufree-g1-from-scratch-10s-demo.mp4` / `.srt` | 最终保存权重在原生 MUSA 中的十秒行走，1 倍速，突出 GPUFree |
| `gpufree-g1-from-scratch-article.html` | 嵌入实测图表的离线技术文章 |
| `g1-walking-finetune-seed123-r1-policy.zip` | 本次训练的残差策略；需要配合同一锁定的官方基策略 |
| `playground-g1-official-reference-policy.onnx` | 单独标明来源的官方基策略，不是本次训练产生的权重 |
| `gpufree-g1-walking-10s-demo.mp4` | 训练后十秒实际行走，1 倍速；画面标明微调方式 |
| `g1-native-seed42-r2-policy.zip` | 本次 G1 训练权重；尚未学会稳定行走 |
| `pendulum-native-seed43-host-r2-policy.zip` | 本次倒立摆训练权重；10/10 评估达到上限 |
| `gpufree-musa-robotics-demo.mp4` / `.srt` | 25 秒实际实验短片及中文字幕 |
| `gpufree-robotics-lab-20261128.tar.gz` | 历史第一阶段 CPU 物理实验，非当前原生 MUSA 主结果 |
| `SHA256SUMS` / `release-manifest.json` | 下载校验与资产来源 |

完整实验包是保留的原始快照；公开仓库另补充下载入口和发布说明。查阅原始证据时，解包到**新的空目录**，不要覆盖已有工作目录。下载后执行 `sha256sum -c SHA256SUMS --ignore-missing`。完整包不包含厂商 SDK、Torch 安装或虚拟环境，仍需匹配的 GPUFree 基础环境。

## 版本、授权与后续工作

- [源码提交和归档哈希](packaging/source-lock.json)、[G1 模型锁](packaging/model.lock.json)、[Python 依赖](requirements.txt)、[局部补丁](packaging/patches)。
- [镜像模板](packaging/Dockerfile.experimental) 复用 GPUFree 基础镜像及现有服务；镜像构建、新 Pod 冷启动、重启数据保留和独立 Web OS 实时三维交互尚未验收。
- 从随机权重的十秒行走已通过当前平面任务验收。复杂地形、强扰动、长时间稳定性和实机迁移尚未验收。

本仓库项目代码按 Apache-2.0 发布；第三方代码、模型与依赖遵循各自许可证，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。宇树 G1 模型保留 Unitree 的 BSD 风格许可证。本实验不代表设备或模型厂商的背书。
