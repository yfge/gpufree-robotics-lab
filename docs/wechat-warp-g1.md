# 在 GPUFree，用 S4000 让宇树 G1 从随机权重学会十秒行走

这次我们在 GPUFree 的摩尔线程 MTT S4000 Pod 中，完成了一条新的训练链：**从随机权重开始，GPU 物理采样、GPU 策略训练，最终在两个新进程中独立验收，20/20 回合都连续走满 10 秒。**

每回合沿世界 +X 前进 1.20—1.49 米，左右脚交替 15 次。不是加载官方行走 actor 后回放，也没有把旧后端权重接过来。这是当前 Pod、平地、10 秒任务的结果；视频中仍能看到僵硬和躯干倾斜，暂不宣称长时间鲁棒行走或实机可用。

**先看视频 A：GPUFree S4000 最终保存权重，独立新进程，原速 10 秒。** 原片与下载入口统一放在文末〔1〕。

![GPUFree 新版 G1 从随机权重到独立验收](assets/warp-musa-g1/success-chain.png)

本文从选机、检查驱动和第一次物理实验开始，再拆解 PPO 如何更新，最后逐轮复盘 14 次调整。完整源码、实验数据、权重、每轮原片和引用都在文末。此前旧 `_c` 后端教程保留，本篇只讲新的 Python/Warp 后端。

## 01 · 在 GPUFree 选择机器和镜像

登录 GPUFree，进入摩尔线程专区，选择 MTT S4000 / 48GB，打开按量租用配置。根据余额和预计运行时长核对计费，再选择镜像 `vLLM MUSA / 261118` 并创建 Pod。该镜像提供这次沿用的厂商 Torch/MUSA 环境；本实验不调用 vLLM。

![GPUFree S4000 按量租用配置](assets/onboarding/03-ready-to-create.jpg)

![GPUFree 选择 vLLM MUSA / 261118 镜像](assets/onboarding/02-select-musa-image.jpg)

截图记录的是 2026 年 11 月 28 日的单卡创建流程，当时报价 1.98 元/小时；价格、库存、磁盘计费以自己创建时控制台为准。新版训练实际在用户提供的双卡 Pod 上运行：2×48GiB S4000、30 核 CPU 配额、200GB 内存。两张卡用于独立分支并行；每个 PPO 进程只用一张卡，不能写成单进程双卡训练。单卡顺序训练同样的分支路径尚未另做完整验收。

实例运行后，从 GPUFree 控制台打开已有 Web OS / JupyterLab，再打开终端。无需新开公网服务或修改生产集群。

![GPUFree 实例运行与 JupyterLab 入口](assets/onboarding/07-new-instance-running.jpg)

![GPUFree JupyterLab 打开终端](assets/onboarding/04-jupyter-terminal-entry.jpg)

## 02 · 先检查机器，不急着运行训练工程

先在终端建立自己的空目录。不要覆盖别人的代码、权重和缓存。

```bash
cd /root/gpufree-data
mkdir "g1-learning-$(date +%Y%m%d-%H%M%S)"
# 进入刚建立的目录，后续命令在同一终端执行。
mthreads-gmi
/usr/local/musa/bin/musaInfo
/usr/local/musa/bin/mcc --version
python3 --version
```

本次实测 Ubuntu 22.04、Python 3.10.12、驱动 5.2.0-server、SDK/MCC 5.2.0、架构 mp_22。没有改驱动或固件。随后自己写一个最小的 MUSA 计算检查：

```bash
cat > inspect_musa.py <<'PYCODE'
import torch, torch_musa
print('torch:', torch.__version__)
print('torch_musa:', torch_musa.__version__)
assert torch.musa.is_available()
print('device:', torch.musa.get_device_name(0))
x = torch.tensor([1., 2.], device='musa', requires_grad=True)
(x.square().sum()).backward()
assert x.device.type == x.grad.device.type == 'musa'
assert x.grad.cpu().tolist() == [2., 4.]
print('MUSA tensor and gradient passed')
PYCODE
python3 inspect_musa.py
```

本次 Torch 为 2.11.0.post1，torch_musa 模块为 2.11.0.post1+b431668。这里通过只代表张量和反向传播可用，还不能证明机器人物理、PPO 或行走成功。

## 03 · 把官方后端、G1 模型和最小实验跑通

我们固定三个提交：MuJoCo Warp MUSA `f6888062`、Warp-MUSA `b8c38aa9`、Menagerie G1 `79a68d43`，完整 SHA 在文末〔3〕—〔5〕。配套 MuJoCo 3.5.0、Warp-MUSA 1.12.0、mujoco-warp 3.6.0、隔离环境 NumPy 1.26.4。

**官方该提交的文档验证的是 S5000/mp31，不能直接据此宣称官方支持 S4000。** 我们在这台 S4000/mp_22 上实际编译、步进、训练和渲染，得到的是这个版本组合的实测兼容证据。

按文末〔2〕兼容性包的 `REPRODUCE.txt`，在独立目录创建继承厂商 Torch 的 `.venv`，编译固定源码；不要替换系统 Torch，也不要直接把含本地 wheel 路径的环境快照当成通用 requirements 安装。

安装中确实遇到过故障：官方 setup.py 试图复制没有构建目标的 optimizer 输出。libwarp.so 和 libwarp-clang.so 已生成；我们复用同一官方提交自带的 optimizer 二进制，核对 SHA256 后完成安装，没有修改物理内核。原始错误、修复命令和二进制摘要随包保留；不能写成原版 pip 开箱即用。

安装后设置自己的实际后端位置，再写第一段 G1 模型检查：

```bash
export GPUFREE_BACKEND_ROOT=/root/gpufree-data/你的后端目录
export PATH=/usr/local/musa/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:${LD_LIBRARY_PATH:-}
export MUSA_VISIBLE_DEVICES=0
export WARP_CACHE_PATH=$GPUFREE_BACKEND_ROOT/cache/warp
export MODEL=$GPUFREE_BACKEND_ROOT/models/unitree_g1/scene_mjx.xml
export PY=$GPUFREE_BACKEND_ROOT/.venv/bin/python
cat > inspect_g1.py <<'PYCODE'
import os, mujoco
m = mujoco.MjModel.from_xml_path(os.environ['MODEL'])
assert (m.nq, m.nv, m.nu) == (36, 35, 29)
print('G1:', m.nq, m.nv, m.nu, 'gravity:', m.opt.gravity)
PYCODE
"$PY" inspect_g1.py
```

Menagerie 模型包含 64 个文件，按模型锁逐项校验。接着执行兼容性包的 `run_checks.py`、`verify_physics_graph.py`，验证数值 kernel、落球接触、G1 非零控制、完整物理 Graph、Torch 共享状态与梯度，再运行其中选定的 4 项渲染测试。

本次这些检查通过；完整官方测试套件没有全跑。第一次 G1 物理 JIT 约 141 秒，后续命中缓存更快。最小实验只推进 0.4 秒，不能把它当作训练成果。

## 04 · 再引入训练工程，先理解动作和更新

前面的机器、模型和物理验证通过后，再取文末〔6〕的配套源码。代码都公开，不需要一开始下载最终权重。

```bash
git clone --branch v0.2.0 https://github.com/yfge/gpufree-robotics-lab.git
cd gpufree-robotics-lab/experiments/warp-musa-g1
python3 launch.py --gpu 0 --out "$PWD/my-first-check" \
  --model "$MODEL" --worlds 128 --seed 225 \
  --recipe legged12-v7 --reset-graph --check \
  --note 'my random-weight minimum check'
```

观察输入是 50 维，包含基座运动、重力投影、关节状态、历史动作和步态/任务信息；v7 额外把两个原本恒为 0 的指令通道换成 sin(yaw)、cos(yaw)-1 朝向反馈，维数不变，语义已经改变。不能拿 v3 网络随便套 v7 输入解释结果。

网络输出 12 个腿部关节的位置偏移，按 `home + 0.5 × clip(action,-1,1)` 得到 PD 目标。腿部 Kp 为 `[100,100,100,150,40,40]×2`，Kd 为 `[2,2,2,4,2,2]×2`；其余上身关节维持 home 目标。机器人有浮动根、正常 -9.81 重力和接触，没有外力托举、根部锁定或参考动作覆盖。

**控制与学习分成三层：** 每 0.02 秒策略给一次动作；每次动作由 5 个 0.004 秒 GPU 物理步推进；收集一批 transition 后才做 PPO 更新。1024 个世界、rollout32 就是一批 32,768 次交互，不是 32,768 秒。

Actor 和 Critic 各是 50→128→128→输出的 Tanh 网络，初始为正交随机权重。采样时 Actor 给动作分布，环境根据接触后的真实状态算奖励和终止；Critic 估值，GAE 汇总优势，再用 PPO 的截断目标反传并由 Adam 更新参数。

共同参数为 gamma0.99、GAEλ0.95、PPO clip0.2、5 epochs、价值系数0.5、梯度裁剪0.5、Adam eps1e-5、近似 KL 大于0.03提前结束这一批更新。每轮具体学习率、探索噪声和采样规模下面分别列出。

步态相位、足部净空、横向重心目标是人工设计的奖励先验，必须如实说明。它们告诉网络什么动作值得奖励，没有直接替网络生成腿部动作；本实验也不是完全无先验的通用行走学习。

## 05 · CPU 和 GPUFree S4000 各做什么

**CPU：** XML 和模型解析、初始化、Python 调度、生成复位扰动、整理回合日志、独立参考校验、视频 ffmpeg 编码。日志汇总和 reset mask 等路径仍有主机参与，不宣称全程零复制。

**S4000：** Warp-MUSA 接触与约束求解、积分、批量状态；MUSA 观测/奖励计算；Actor/Critic 推理、rollout 张量、GAE、loss、反向传播、梯度裁剪和 Adam 参数更新。物理状态通过共享指针进入 Torch。

**结果视频：** 从保存的 qpos/qvel 读取同一条真实轨迹，做前向运动学与渲染，不进行第二次动力学积分。初始及前3轮使用 CPU MuJoCo 渲染，第4—14轮使用 Warp-MUSA GPU 光线追踪，最终视频也是 GPU 渲染；编码在 CPU。

怎样证明 GPU 参与了训练？我们同时保留 device、progress、原始 GPU 日志和权重审计，而不是只截图 GPU 利用率：

```json
{
  "state_device": "musa:0",
  "policy_devices": ["musa:0"],
  "gradient_devices": ["musa:0"],
  "cpu_mj_step_calls": 0,
  "final_round_adam_updates": 20480,
  "steps_total": 30539776
}
```

以上是不同证据文件字段的摘要，不是单一日志原文。独立审计确认每轮 actor 和 critic 都发生变化、父检查点匹配、相同随机种子的初始根一致，并检查无预训练 actor/旧后端权重加载。最终文件 SHA256 为 `bf7213cf…eba2abf`；完整摘要、参数 SHA256 和原始文件放在文末〔7〕。

## 06 · 14轮调整，失败视频也保留

**视频 B：初始随机策略 + 14 轮结果，原速共 124.68 秒。** 每段固定取环境0完整首回合，不挑表现最好的环境，不为跌倒短片补时间。章节时间见下面每轮。每轮视频和原始状态的 SHA256 在 video-manifest 中。

![GPUFree S4000 每轮距离与真实优化器更新次数](assets/warp-musa-g1/rounds-distance-and-updates.png)

验收门槛提前固定：保存权重由新进程重载；10 回合都连续 500 个控制步，即 10 秒；单回合不重置、不跌倒，沿世界 +X 至少 1 米，脚步交替至少 6 次。站得久、训练平均回报高、随机探索时抬脚，都不能替代这个验收。

### 第01轮 · 先确认随机策略确实能更新

v3从随机权重开始。65,536次交互、320次更新后，复位forward分配失败；当时显存约9GB，不能直接称为48GB显存耗尽，也没有证实内存泄漏。保留最近权重后独立重评，仍会跌倒。

参数：legged12-v3；256世界、rollout64、batch1024、epochs5；lr=0.0003、entropy=0.01、seed225；初始logstd=-1。父权重：随机初始化。本轮实际新增65,536次交互，320次Adam更新。

结果：0/10通过行走验收；10回合前进范围0.532—0.557米，交替0—0次。视频为固定环境0，完整1.34秒。

视频 01：合集 00:01.24—00:02.58；原片在文末〔2〕完整包的 `r01b-interrupted-checkpoint-eval/reloaded.mp4`。

### 第02轮 · 先修复复位，再判断奖励

沿r01继续，仅把官方reset、关键帧设置和forward捕获为Graph。做40步、5次部分复位对照，最大qpos误差约0.0001202后再跑训练。机器人学会站住，但没有迈步。

参数：legged12-v3；256世界、rollout64、batch1024、epochs5；lr=0.0003、entropy=0.01、seed225；沿用父logstd，不重设。父权重：r01-random-pilot。本轮实际新增1,048,576次交互，5,120次Adam更新。

结果：0/10通过行走验收；10回合前进范围0.001—0.005米，交替0—0次。视频为固定环境0，完整10.00秒。

视频 02：合集 00:02.58—00:12.58；原片在文末〔2〕完整包的 `r02-v3-reset-graph/after.mp4`。

### 第03轮 · 做另一个随机根的基础奖励对照

v1从同seed225重新随机初始化，初始网络摘要与r01一致，没有接r02权重。希望较简单的奖励先产生前移；结果仍是站立。

参数：legged12-v1；256世界、rollout64、batch1024、epochs5；lr=0.0003、entropy=0.01、seed225；初始logstd=-1。父权重：随机初始化。本轮实际新增2,097,152次交互，10,240次Adam更新。

结果：0/10通过行走验收；10回合前进范围-0.001—0.004米，交替0—0次。视频为固定环境0，完整10.00秒。

视频 03：合集 00:12.58—00:22.58；原片在文末〔2〕完整包的 `r03-v1-random-control/after.mp4`。

### 第04轮 · 扩大采样与探索

从r02继续，256→1024世界、batch1024→2048，重设logstd=-0.9以扩大探索。采样更多后仍只站住，说明问题不只是样本量。

参数：legged12-v3；1024世界、rollout64、batch2048、epochs5；lr=0.0003、entropy=0.01、seed226；重设logstd=-0.9。父权重：r02-v3-reset-graph。本轮实际新增4,194,304次交互，10,240次Adam更新。

结果：0/10通过行走验收；10回合前进范围0.006—0.011米，交替0—0次。视频为固定环境0，完整10.00秒。

视频 04：合集 00:22.58—00:32.58；原片在文末〔2〕完整包的 `r04-v3-exploration-1024/after-musa.mp4`。

### 第05轮 · 验证基础奖励训练更久是否足够

从r03的v1继续，扩大到1024世界，保持原分支噪声而不重设。延长训练仍不迈步，这条分支作为对照保留。

参数：legged12-v1；1024世界、rollout64、batch2048、epochs5；lr=0.0003、entropy=0.01、seed226；沿用父logstd，不重设。父权重：r03-v1-random-control。本轮实际新增2,097,152次交互，5,120次Adam更新。

结果：0/10通过行走验收；10回合前进范围0.006—0.010米，交替0—0次。视频为固定环境0，完整10.00秒。

视频 05：合集 00:32.58—00:42.58；原片在文末〔2〕完整包的 `r05-v1-longer-1024/after-musa.mp4`。

### 第06轮 · 把抬脚奖励与真正前进关联

从r02另起v5，速度权重1→3，足部相位与腾空奖励按实际前进速度门控，并将偏航奖励零中心化。希望减少站着领奖；结果会漂移，仍无交替。

参数：legged12-v5；1024世界、rollout64、batch2048、epochs5；lr=0.0003、entropy=0.01、seed226；重设logstd=-0.9。父权重：r02-v3-reset-graph。本轮实际新增4,194,304次交互，10,240次Adam更新。

结果：0/10通过行走验收；10回合前进范围-0.429—0.418米，交替0—0次。视频为固定环境0，完整10.00秒。

视频 06：合集 00:42.58—00:52.58；原片在文末〔2〕完整包的 `r06-v5-velocity-gated/after-musa.mp4`。

### 第07轮 · 先教重心转移和交替支撑

从r04继续v4，步态0.8Hz、足高0.05m、相位权重10；横向重心摆幅0.07m、权重5、sigma0.0036。rollout64→32、batch2048→1024。终于形成15次交替，但只在原地附近移动。

参数：legged12-v4；1024世界、rollout32、batch1024、epochs5；lr=0.0003、entropy=0.01、seed227；重设logstd=-0.9。父权重：r04-v3-exploration-1024。本轮实际新增8,388,608次交互，40,924次Adam更新。

结果：0/10通过行走验收；10回合前进范围0.054—0.150米，交替15—15次。视频为固定环境0，完整10.00秒。

视频 07：合集 00:52.58—01:02.58；原片在文末〔2〕完整包的 `r07-v4-weight-shift/after-musa.mp4`。

### 第08轮 · 比较另一条课程是否能形成步态

从r05的v1切到v3，采样规模与r07相同，重设相同探索噪声。结果仍站立，说明不同父策略对进入步态课程的影响很大。

参数：legged12-v3；1024世界、rollout32、batch1024、epochs5；lr=0.0003、entropy=0.01、seed227；重设logstd=-0.9。父权重：r05-v1-longer-1024。本轮实际新增8,388,608次交互，38,755次Adam更新。

结果：0/10通过行走验收；10回合前进范围0.026—0.034米，交替0—0次。视频为固定环境0，完整10.00秒。

视频 08：合集 01:02.58—01:12.58；原片在文末〔2〕完整包的 `r08-v1-to-v3-curriculum/after-musa.mp4`。

### 第09轮 · 减少噪声，检验确定性动作

从r08继续，v3奖励不变，把logstd重设为-1.8，即std约0.165，entropy降为0。训练中抬脚不等于保存策略会抬脚；最终仍0次交替。实际更新也明显减少。

参数：legged12-v3；1024世界、rollout32、batch1024、epochs5；lr=0.0003、entropy=0、seed228；重设logstd=-1.8。父权重：r08-v1-to-v3-curriculum。本轮实际新增8,388,608次交互，3,053次Adam更新。

结果：0/10通过行走验收；10回合前进范围0.283—0.643米，交替0—0次。视频为固定环境0，完整10.00秒。

视频 09：合集 01:12.58—01:22.58；原片在文末〔2〕完整包的 `r09-v3-low-noise/after-musa.mp4`。

### 第10轮 · 在已有交替基础上强调前进

从r07的交替步态继续v6，速度跟踪权重1→10，新增权重2的有界前向速度奖励，logstd=-1.8、entropy0.001。虽然继续抬脚，却向世界-X移动；中途检查yaw漂移到-2.85rad。多项参数同时调整，不能做单因素因果结论。

参数：legged12-v6；1024世界、rollout32、batch1024、epochs5；lr=0.0003、entropy=0.001、seed228；重设logstd=-1.8。父权重：r07-v4-weight-shift。本轮实际新增8,388,608次交互，482次Adam更新。

结果：0/10通过行走验收；10回合前进范围-0.347—-0.126米，交替11—15次。视频为固定环境0，完整10.00秒。

视频 10：合集 01:22.58—01:32.58；原片在文末〔2〕完整包的 `r10-v6-forward-objective/after-musa.mp4`。

### 第11轮 · 把世界方向和朝向反馈说清楚

从r07继续v7，把前进目标改到世界+X，朝向误差惩罚权重5，观测增加sin(yaw)、cos(yaw)-1。每批实际中位仅更新1次；保留中途权重后停止，最终检查点重评还会跌倒。视频用最终检查点，不用较早站立画面替代。

参数：legged12-v7；1024世界、rollout32、batch1024、epochs5；lr=0.0003、entropy=0.001、seed229；重设logstd=-1.8。父权重：r07-v4-weight-shift。本轮实际新增4,947,968次交互，279次Adam更新。

结果：0/10通过行走验收；10回合前进范围-0.441—-0.112米，交替2—4次。视频为固定环境0，完整2.10秒。

视频 11：合集 01:32.58—01:34.68；原片在文末〔2〕完整包的 `r11f-interrupted-final-eval/reloaded-musa.mp4`。

### 第12轮 · 保持v7，换已有步态的父权重

与r11同配置，从r10继续，比较父步态的影响。每批中位仅2次更新，最终仍不够1米；中途冻结的权重后来作为r14起点，不能与停止时的最终权重混为一谈。

参数：legged12-v7；1024世界、rollout32、batch1024、epochs5；lr=0.0003、entropy=0.001、seed229；重设logstd=-1.8。父权重：r10-v6-forward-objective。本轮实际新增4,882,432次交互，560次Adam更新。

结果：0/10通过行走验收；10回合前进范围0.173—0.311米，交替13—16次。视频为固定环境0，完整10.00秒。

视频 12：合集 01:34.68—01:44.68；原片在文末〔2〕完整包的 `r12f-interrupted-final-eval/reloaded-musa.mp4`。

### 第13轮 · 先解决KL过早停止

从r11冻结中途权重继续，v7不变，lr从3e-4降到3e-5，不重设logstd。每批恢复完整160次、全轮20,480次Adam更新；但前进仍不足1米。这证明有效更新恢复了，也证明恢复更新本身还不够。

参数：legged12-v7；1024世界、rollout32、batch1024、epochs5；lr=3e-05、entropy=0.001、seed230；沿用父logstd，不重设。父权重：r11-v7-heading-from-r07。本轮实际新增4,194,304次交互，20,480次Adam更新。

结果：0/10通过行走验收；10回合前进范围0.256—0.466米，交替15—16次。视频为固定环境0，完整10.00秒。

视频 13：合集 01:44.68—01:54.68；原片在文末〔2〕完整包的 `r13-v7-low-lr-from-r11/after-musa.mp4`。

### 第14轮 · 同样降低学习率，从更合适的父步态继续

使用r12冻结中途权重，其他设置同r13。全轮20,480次更新后，训练后10/10通过；随后换两个新种子、新进程独立20/20通过。不能把成功全部归因于学习率：父检查点与前面的步态课程共同构成这条链。

参数：legged12-v7；1024世界、rollout32、batch1024、epochs5；lr=3e-05、entropy=0.001、seed230；沿用父logstd，不重设。父权重：r12-v7-heading-from-r10。本轮实际新增4,194,304次交互，20,480次Adam更新。

结果：10/10通过行走验收；10回合前进范围1.292—1.616米，交替15—15次。视频为固定环境0，完整10.00秒。

视频 14：合集 01:54.68—02:04.68；原片在文末〔2〕完整包的 `r14-v7-low-lr-from-r12/after-musa.mp4`。

## 07 · 成功链怎么重跑，如何避免把回放当训练

成功血缘只有：**r01 → r02 → r04 → r07 → r10 → r12中途 → r14**。r03/r05/r08/r09是另一随机根的对照，不计入成功链。r12被选中的是新增4,259,840次交互处的中途快照；成功累计为30,539,776次，不是把全部14轮简单相加。

源码中的 `replay_success_chain.py`会输出这7段的具体计划，第一段不传resume；默认不执行。确认计划后加execute才启动真实训练。它从第1段就采用修复后的Graph复位，并按历史选中检查点的步数结束r01/r12，避免故意重现崩溃或异步中断。

```bash
python3 replay_success_chain.py \
  --out-root "$PWD/my-fresh-curriculum" --model "$MODEL"
# 确认计划后，加入 --execute 启动真实训练。
```

**这份新编排只做了语法和计划检查，尚未在全新Pod完整重跑；原始训练成功有完整证据，但不保证重建脚本逐位复现同一权重。** 每轮原始代码、真实参数、失败和权重都在完整包中，便于逐项对照。

第14轮新增419万次交互的训练循环用时962.27秒，约4358.74 transitions/s。这不是从随机权重到成功的总耗时；成功分支前面还训练了多轮。没有做CPU/GPU等配置受控对比，不能写加速多少倍。

验收自己训练的权重时，另开进程，保持相同v7环境：

```bash
python3 launch.py --gpu 0 --out "$PWD/my-independent-eval" \
  --model "$MODEL" --worlds 10 --seed 230 \
  --recipe legged12-v7 --reset-graph \
  --resume /你的训练目录/policy.pt \
  --eval-only --eval-seed 20261213 \
  --note 'new process, saved policy evaluation'
```

检查 reloaded-evaluation.json 和原始 NPZ；再换seed与新输出目录重测。要快速确认机器兼容，也可以下载最终权重做上述评估，但那只是运行已有策略，不能算自己完成从零训练。

## 08 · 在 GPUFree 浏览器看曲线、机器人和证据

运行 `dashboard.py --root 你的输出根目录`，在已有Jupyter文件浏览器打开生成的index.html。看板包括回合时长、距离与交替曲线、实际更新次数、设备信息、参数和结果视频。

当前实验的浏览器入口在文末〔8〕，需要自己的Pod会话授权，可能随Pod生命周期失效。Jupyter沙箱中相对视频子资源曾出现认证失败，当前页面内嵌本实验视频；自动刷新也已去掉，从Jupyter文件浏览器重新打开可读最新进度。没有关闭认证或放宽生产权限。

视频生成读取已记录状态，GPU做光线追踪、CPU做编码；完整首回合1倍速。最终独立视频已经在该Pod Chrome页面实际播放验证。

```bash
"$PY" render_video_musa.py --run /你的独立评估目录 \
  --model "$MODEL" --label reloaded
python3 dashboard.py --root /你的实验根目录
```

## 09 · 下一步做成“创建Pod即可体验”

GPUFree已经提供S4000算力、厂商环境和浏览器入口，这次实验复用了这些设施。接下来应把固定依赖与启动页加进现有Web OS镜像，继承原入口；输出写数据盘，清楚区分随机训练、已有策略评估和回放。

目前registry digest、完整镜像构建和新Pod冷启动尚未验收，也没有可声称开箱即用的新镜像地址。封装清单已随源码提供；不能直接搬走带绝对路径的编辑安装venv当成可迁移镜像。本次没有改生产集群或关停用户Pod。

## 历史视频保留说明

此前草稿的两段微信视频仍属于旧 `_c` 后端：旧课程前三阶段使用CPU物理、全程S4000策略更新，最后原生MUSA物理续训；其成绩不能作为本篇新后端的证据。已有草稿与这两个播放器不覆盖，历史文章及视频见〔9〕。

## 参考、原片与完整源码下载

〔1〕最终独立10秒视频；14轮原速合集。合集含初始随机策略及14段结果，共124.68秒、约6.5MB，另有逐片哈希和时间表。

https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.2.0/gpufree-g1-warp-independent-10s.mp4

https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.2.0/gpufree-g1-warp-all-14-rounds.mp4

〔2〕GPUFree完整实验包、官方源码兼容性包、最终权重、依赖版本、失败记录、逐轮原片和原始NPZ。下载后按SHA256SUMS核验，解包到新的空目录，不覆盖已有数据。

https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.2.0

〔3〕MuJoCo Warp MUSA固定源码与官方文档。

https://github.com/MooreThreads/mujoco_warp_musa/tree/f6888062fc059b2e98cc8434b09a34e6fef54e12

〔4〕Warp-MUSA固定源码。

https://github.com/MooreThreads/warp-musa/tree/b8c38aa9311704cecb436a731274842f742f5c8d

〔5〕Menagerie G1固定模型。

https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_g1

〔6〕全部项目源码；Release另附带提交号和SHA256的完整源码ZIP。训练、环境、奖励、评估、设备审计、视频与看板源码在experiments/warp-musa-g1。

https://github.com/yfge/gpufree-robotics-lab

https://github.com/yfge/gpufree-robotics-lab/tree/v0.2.0/experiments/warp-musa-g1

〔7〕设备、梯度、actor/critic更新、随机血缘与最终验收证据。

https://github.com/yfge/gpufree-robotics-lab/tree/v0.2.0/experiments/warp-musa-g1/evidence

〔8〕GPUFree官网；当前Pod浏览器看板（需已登录自己的实例）。

https://www.gpufree.cn/

https://xdhfqa0y-zs22zs1k-8888.s4kapi.gpufree.cn/files/gpufree-data/g1-warp-scratch-20261208/index.html

〔9〕旧后端完整实验与原两段视频的历史版本，保留其CPU/GPU分工说明。

https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.2
