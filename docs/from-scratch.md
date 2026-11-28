# 在 GPUFree 上从随机权重训练宇树 G1：逐步复现、逐轮视频与完整源码

这篇教程带你在 **GPUFree MTT S4000 Pod** 中，从环境检查开始，完成 G1 渲染、GPU 接触物理、四阶段 PPO 训练、新进程验收和浏览器展示。文末提供全部项目源码全文，以及包含固定第三方原生源码和 G1 模型的完整源码包。

已保存的最终权重在原生 MUSA 新进程中 **10/10 回合连续行走十秒，前进约 2.47–3.24 米，每回合交替抬脚 19 次**。起点是随机网络，没有加载预训练 actor。主路线是 **CPU 物理课程采样 → 原生 MUSA 物理继续训练**；所有阶段的策略推理、参数更新和梯度均在 S4000 / MUSA。视频来自保存的真实轨迹，CPU Mesa 负责成像。

**实验基线为 v0.1.0，教程与源码附录为 v0.1.1。** 训练内核和已留存结果保持原样。下文“实测结果”来自已完成的固定种子实验；“预期检查”是你重新运行时应核对的条件，不是对任意新 Pod 或随机种子的保证。

![GPUFree 真实训练曲线与原生 MUSA 验收](assets/g1-from-scratch-validation.png)

## 先看路径：哪些阶段接续，哪些只是失败分支

```text
随机初始化 pilot → v1 ─→ v3 → 原生 MUSA 继续训练 → 独立重载验收
                     ├→ v2：退回站立，未进入最终权重链
                     └→ v4：独立重心课程，5/10，未进入最终权重链
```

`v2` 和 `v4` 都从 `v1` 的自有检查点出发。实际复现主结果时，按下面步骤 1–11 操作；逐轮复盘区保留所有正式 G1 训练轮次的结果视频，短流程和技术对照另列。

## 步骤 1：创建 GPUFree Pod，确认环境和容器权限

首次使用可先看[从租用 S4000、选择镜像到打开终端的图文步骤](wechat-g1.md)，含真实控制台截图，再继续下面的构建与训练。

在 GPUFree 控制台选择 MTT S4000，进入该 Pod 的 Web OS / JupyterLab，打开 Terminal。以下是已经验证的环境组合：

| 项目 | 实测配置 |
|---|---|
| GPU | MTT S4000，48 GiB，mp_22 |
| Pod 配额 | 30 CPU / 100 GiB 内存 |
| 系统 / Python | Ubuntu 22.04 x86_64 / Python 3.10.12 |
| 驱动 / 固件 | 5.2.0-server / MTBios 3.4.8 |
| MUSA SDK | 5.2.0 |
| 厂商 Torch 发行包 | 2.11.0.post1 |
| torch_musa 发行包 / 模块构建号 | 2.11.0.post1 / 2.11.0.post1+b431668 |
| MuJoCo / SB3 / NumPy | 3.4.0 / 2.7.0 / 1.26.4 |
| 图形渲染 | CPU Mesa llvmpipe，不是 S4000 图形加速 |

本次基础镜像控制台显示为 GPUFree `vLLM MUSA / 261118`，registry digest 尚未锁定。其他镜像要重新核验，不能因为同为 S4000 就直接判定兼容。

在数据盘建立一个新目录，不覆盖已有实验：

```bash
cd /root/gpufree-data
git clone --branch v0.1.1 https://github.com/yfge/gpufree-robotics-lab.git
cd gpufree-robotics-lab
source scripts/env.sh
python3 scripts/doctor.py --out artifacts/preflight-before-build.json
```

`doctor.py` 只做只读检查：记录设备可读写权限、CPU/内存配额、驱动、固件、编译器、MUSA 可见性及已安装依赖，不导出凭据。它是一份清单，不会因为某个可选图形工具缺失而替你判定成功。

再做实际 Torch/MUSA 检查：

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
print('MUSA 设备：', torch.musa.get_device_name(0))
PYCODE
```

这个镜像的 `torch_musa` 发行包版本和模块构建号不同，上面分别核对；不要把两个字段混为一个版本。

**预期检查：** 设备为 S4000、运算得到 6，驱动/固件/SDK 与上表核对。若设备不可用、版本不符或无访问权限，先解决 Pod 环境问题，不要继续训练，也不要改用 CPU 后把结果标成 GPU 实验。本教程不修改生产集群、宿主驱动或 GPU 固件。

## 步骤 2：下载固定源码、构建原生 MUSA 后端

```bash
bash scripts/build_vendor.sh
source scripts/env.sh
python scripts/doctor.py --out artifacts/preflight-after-build.json
python scripts/verify_model.py
```

构建脚本完成以下实际工作：

1. 固定下载 `mujoco_warp_musa_c`、`mujoco_musa`、`axInfrastructure` 的提交并检查归档 SHA256。
2. 下载并逐一核对 G1 的 64 个模型文件。
3. 将 Mesa 依赖解包到本项目的 `sysroot/`，保留镜像原有厂商 Torch/MUSA。
4. 应用仓库中的局部补丁，在本目录编译两个原生共享库；构建参数明确针对 mp_22。

**预期检查：** 构建退出码为 0；`verify_model.py` 输出 `Verified 64 official model files`。`artifacts/built-libraries.sha256` 保留本次库的哈希。构建过程会更新本实验目录内的库，因此只在该目录没有活动训练时执行；已有实验用新目录复现。

固定原生依赖如下；下载地址、归档哈希和解包路径见 `packaging/source-lock.json`：

| 仓库 | 固定提交 |
|---|---|
| MooreThreads/mujoco_warp_musa_c，v0.0.6 | `ff587abf71f3f93adfd293003a9d42268ca2a40c` |
| MooreThreads/mujoco_musa | `dcf16eb7bd0783af070e09168ed2b0f6c5deb009` |
| MooreThreads/axInfrastructure，v0.0.4 | `9f838fe4e894335068f5883ed00f2fac4bfff046` |
| google-deepmind/mujoco_menagerie | `79a68d43c43bf2a2b281495be4c0fe7759506db2` |

最初的 `MooreThreads/mujoco_warp_musa` 入口为空；能实际编译的是这里固定的 `_c` 实现。源码能下载不等于整个后端兼容，后文保留测试失败和使用边界。

## 步骤 3：先验证 G1 渲染，再做 GPU 物理最小检查

先生成一张静态 G1 图像，排除模型、网格和 Mesa 渲染问题：

```bash
python - <<'PYCODE'
from pathlib import Path
import mujoco, imageio.v2 as imageio
from OpenGL import GL
m = mujoco.MjModel.from_xml_path('reference/sources/menagerie/unitree_g1/scene_mjx.xml')
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, 0)
mujoco.mj_forward(m, d)
m.vis.global_.offwidth = 960
m.vis.global_.offheight = 540
r = mujoco.Renderer(m, height=540, width=960)
c = mujoco.MjvCamera()
c.distance, c.azimuth, c.elevation = 3.2, 125, -16
c.lookat[:] = [0, 0, .7]
r.update_scene(d, camera=c)
Path('artifacts').mkdir(exist_ok=True)
imageio.imwrite('artifacts/g1-render-check.png', r.render())
print('Renderer:', GL.glGetString(GL.GL_RENDERER).decode())
r.close()
PYCODE
```

在 Jupyter 文件列表中打开 `artifacts/g1-render-check.png`，应该看到完整机器人和地面。这里调用 CPU `mj_forward` 准备图像，没有进行强化学习；实测 renderer 为 llvmpipe。

随后验证原生 GPU 接触物理：

```bash
python scripts/native_smoke.py --scene g1 --worlds 8 --steps 128 \
  --out artifacts/tutorial-native-smoke
python -m json.tool artifacts/tutorial-native-smoke/result.json
python scripts/g1_locomotion_train.py --mode scratch --physics musa \
  --recipe legged12-v3 --check --worlds 4 --out artifacts/tutorial-gait-check
```

**预期检查：** 状态/Torch 视图位于 `musa:0`，共享指针检查为 true，状态有限，第一步 CPU 数值对照通过；行走环境的 32 个控制步实际推进约 0.64 秒。`native_smoke.py` 为了数值对照会主动做 CPU 积分，不能要求它的 CPU 调用数为零；零 CPU 积分要求适用于后面的原生 MUSA 训练与独立验收。

以上通过，才开始长训练。图模式仍有未解决错误，本教程使用直接步进。

## 步骤 4：确定运行名称与固定验收标准

后面所有命令在同一个 Terminal、同一个项目目录执行：

```bash
source scripts/env.sh
G1_RUN="g1-tutorial-$(date +%Y%m%d-%H%M%S)"
printf '%s\n' "$G1_RUN"
```

每轮创建新目录。若重开 Terminal，需要恢复刚才打印的 `G1_RUN`；不要用已经存在的目录名重新开始。

固定标准是：10 个评估回合各连续 500 步，每步 0.02 秒，无中途重置或跌倒，前进至少一米；双脚高度差越过正负 0.015 米，并交替至少六次。只有存活曲线到 500，不能算学会行走。

想先检查完整操作通路，可单独运行短流程：

```bash
python scripts/run_g1_scratch.py --mode quick --prefix "${G1_RUN}-quick"
```

quick 也是真采样、真参数更新和原生物理重载，但训练量不足，通常仍会跌倒。下面完整教程从另一个全新随机网络开始，不接续 quick 权重。

## 步骤 5：从随机权重开始，运行 pilot

```bash
python scripts/g1_locomotion_train.py \
  --mode scratch --physics cpu --recipe legged12-v1 \
  --worlds 128 --rollout-steps 128 --batch-size 512 --epochs 10 \
  --optimizer foreach --defer-render --steps 32768 --seed 125 \
  --out "artifacts/${G1_RUN}-pilot"
```

这里没有 `--resume`，不会加载 Release 权重。机器人保持自由浮动根关节和重力；网络输出 12 个腿部位置目标，另外 17 个关节保持固定目标。策略/价值网络是两层 128 维 Tanh 网络，输入 50 维观测。

**检查文件：** `arguments.json`、`recipe.json`、`code/`、`policy.zip`、`metrics.jsonl`、`result.json`、`before/after-all-trajectories.npz`。`result.json` 中 `pretrained_actor_loaded` 和 `pretrained_weights` 应为 false，参数与梯度设备应为 MUSA。

本次实测：32768 次采样、约 14.2 秒学习；评估仍会跌倒，0/10 达标。此时结果失败是正常记录，不能靠把视频拉长到十秒来改变。

[![GPUFree · 随机初始化 pilot · CPU 物理 / MUSA 策略 · 1.28 秒 · 0/10](assets/rounds/pilot.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-pilot.mp4)

GPUFree · 随机初始化 pilot · CPU 物理 / MUSA 策略 · 1.28 秒 · 0/10。来源：`g1-cpu-legged12-seed125-pilot`。

## 步骤 6：接续自有 pilot，先建立稳定控制

```bash
python scripts/g1_locomotion_train.py \
  --mode scratch --physics cpu --recipe legged12-v1 \
  --worlds 256 --rollout-steps 64 --batch-size 1024 --epochs 5 \
  --optimizer foreach --defer-render --steps 4194304 --seed 125 \
  --resume "artifacts/${G1_RUN}-pilot/policy.zip" \
  --out "artifacts/${G1_RUN}-v1"
```

**这一轮改了什么：** 相比 pilot，并行环境 128→256，rollout 长度 128→64，mini-batch 512→1024，每轮 epoch 10→5。两种配置每批都采集 16384 个 transition。物理模型、观测和 v1 奖励保持相同。

**为什么这样改：** pilot 的实际时间剖析显示，物理采样只占一部分，较多时间在频繁 PPO 更新和框架调度上。扩大训练批、减少重复更新是减少调度开销的尝试；不是用合成优化器数据声称机器人加速。这里同时改变了采样和更新配置，不能据此推导单独某个参数的速度收益。

**实际结果：** 累计 4227072 次采样，追加学习约 436 秒。十回合都存活十秒并前移约 3.2 米，但双脚交替次数为零，因此是滑步，0/10 行走通过。独立原生 MUSA 重载也确认了这个问题。

[![GPUFree · v1 稳定前移但滑步 · CPU 物理 / MUSA 策略 · 10 秒 · 0/10](assets/rounds/v1.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v1.mp4)

GPUFree · v1 稳定前移但滑步 · CPU 物理 / MUSA 策略 · 10 秒 · 0/10。来源：`g1-cpu-legged12-seed125-4m`。

## 步骤 7：从 v1 接续 v3，训练交替迈步

```bash
python scripts/g1_locomotion_train.py \
  --mode scratch --physics cpu --recipe legged12-v3 \
  --worlds 256 --rollout-steps 64 --batch-size 1024 --epochs 5 \
  --optimizer foreach --entropy-coef 0.01 --reset-log-std -0.9 \
  --defer-render --steps 8388608 --seed 127 \
  --resume "artifacts/${G1_RUN}-v1/policy.zip" \
  --out "artifacts/${G1_RUN}-v3"
```

**注意接续来源：** 是 v1，不是后文失败的 v2 或旁路 v4。神经网络仍接续自有随机初始化链；`--reset-log-std` 只显式调整探索分布，父检查点和调整前后哈希都留存。

**这一轮改了什么、思路是什么：**

| 项目 | v1 | v3 | 设计意图 |
|---|---|---|---|
| 脚部奖励 | 双脚高度误差的 Gaussian 分数 | 摆动期线性离地分数 + 支撑期脚高分数 | 让小幅抬脚也能得到可区分的反馈，减少贴地滑动的局部解 |
| 相位频率 | 1.5 Hz | 1 Hz | 给转移重心、抬脚和落脚更多时间 |
| 目标摆动高度 | 0.10 m | 0.06 m | 降低最初探索到离地动作的难度；不是实际抬脚高度的硬上限 |
| 速度跟踪 sigma | 0.25 | 0.16 | 提高固定前进命令的区分度 |
| 腾空时间 | 无独立项 | 落脚时奖励，权重 4，阈值 0.1 s、上限 0.4 s | 奖励真实离地后落脚的过程 |
| 低脚位滑移 | 无该独立项 | 脚高低于 0.01 m 时，XY 速度平方代价权重 0.5 | 给贴地滑移代价，同时避免 v2 的过强抑制 |
| 探索 | v1 训练后标准差已明显收缩 | `log_std=-0.9`，初始标准差约 0.407；entropy 0.01 | 让已能站立/前移的策略重新尝试抬脚组合 |

**实际结果：** 追加 8388608 次采样，约 935.3 秒学习。中途独立原生 MUSA 检查先达到 7/10：三回合距离不足一米；继续训练后，CPU 训练内评估为 10/10，前进约 2.84–3.23 米、交替 19 次。最终保存权重再经原生 MUSA 独立重载为 10/10，前进约 3.03–3.27 米。

多项奖励和探索设置同时改变，又追加了训练量。这组结果支持“这套课程在本次实验中学出了步态”，不构成某一奖励项单独有效的消融证明。

**v3 中途检查点，7/10，尚未达标：**

[![GPUFree · v3 中途独立 MUSA 检查点 · MUSA 物理 / MUSA 策略 · 10 秒 · 7/10](assets/rounds/v3_mid.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v3_mid.mp4)

GPUFree · v3 中途独立 MUSA 检查点 · MUSA 物理 / MUSA 策略 · 10 秒 · 7/10。来源：`g1-scratch-candidate-d-native`。

**v3 完成后的本轮评估：**

[![GPUFree · v3 完成后的 CPU 训练内评估 · CPU 物理 / MUSA 策略 · 10 秒 · 10/10](assets/rounds/v3.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v3.mp4)

GPUFree · v3 完成后的 CPU 训练内评估 · CPU 物理 / MUSA 策略 · 10 秒 · 10/10。来源：`g1-cpu-legged12-v3-seed127`。

## 步骤 8：在原生 MUSA 物理中继续真实 PPO 训练

```bash
python scripts/g1_locomotion_train.py \
  --mode scratch --physics musa --recipe legged12-v3 \
  --worlds 128 --rollout-steps 64 --batch-size 512 --epochs 5 \
  --optimizer foreach --entropy-coef 0.001 --reset-log-std -1.5 \
  --learning-rate 0.0001 --defer-render --steps 65536 --seed 129 \
  --resume "artifacts/${G1_RUN}-v3/policy.zip" \
  --out "artifacts/${G1_RUN}-native-training"
```

**这一轮改了什么：** 物理后端 CPU→MUSA；环境数 256→128、batch 1024→512；学习率 0.0003→0.0001；entropy 0.01→0.001；`log_std` 调为 -1.5，标准差约 0.223。模型、v3 观测、奖励和固定速度命令保持一致。

**为什么这样改：** 先前策略已能行走，此时要验证原生 GPU 接触物理、采样和梯度更新闭环。较小学习率与探索幅度用于局部继续训练，降低破坏已有步态的风险。这一段是验证路径，不是重新从别人的预训练策略起步。

**实际结果：** 追加 65536 次采样、约 71.3 秒学习，新增 212 次 Adam 更新，训练前后参数哈希不同；状态、参数、梯度在 MUSA，CPU `mj_step` 调用为零。训练内评估 10/10 通过。追加原生训练后的行进距离没有高于 v3 独立评估，不能宣称这一小段提高了步态质量。

[![GPUFree · 原生 MUSA 物理继续训练 · MUSA 物理 / MUSA 策略 · 10 秒 · 10/10](assets/rounds/native.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-native.mp4)

GPUFree · 原生 MUSA 物理继续训练 · MUSA 物理 / MUSA 策略 · 10 秒 · 10/10。来源：`g1-scratch-musa-final-seed129`。

主训练链累计 **12681216 次采样、50635 次 Adam 更新**，四阶段学习时间合计约 24.3 分钟。该时间不含构建、评估与渲染，并且部分阶段存在候选实验并发，不能直接当作独占硬件性能基准。

## 步骤 9：新进程加载权重，独立核对十秒行走

```bash
python scripts/verify_scratch_lineage.py \
  --training "artifacts/${G1_RUN}-native-training"
python scripts/g1_locomotion_evaluate.py \
  --policy "artifacts/${G1_RUN}-native-training/policy.zip" \
  --mode scratch --recipe legged12-v3 --seed 20261204 \
  --out "artifacts/${G1_RUN}-native-evaluation"
```

先看本次 `result.json` 的 `walking_10s_episodes_passed`，达到 10 后再核算全部原始轨迹：

```bash
python scripts/verify_walking_evidence.py \
  --run "artifacts/${G1_RUN}-native-evaluation" \
  --training "artifacts/${G1_RUN}-native-training"
```

**通过条件：** `scratch-lineage-verification.json` 确认源头网络可由同一种子重新生成、各级父检查点哈希吻合；`independent-verification.json` 确认 10/10、真实仿真时钟推进十秒、500 步内无重置、保存权重一致、轨迹有限且连续、四元数合法、重力和自由根关节正确、外力为零，原生阶段 CPU 积分调用为零。

本次最终独立结果：10/10 走满十秒，前进 2.47–3.24 米，每回合交替 19 次。下面是最终权重的新进程独立评估，不是再次播放训练前的控制器：

[![GPUFree · 最终权重新进程独立重载 · MUSA 物理 / MUSA 策略 · 10 秒 · 10/10](assets/rounds/reloaded.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-reloaded.mp4)

GPUFree · 最终权重新进程独立重载 · MUSA 物理 / MUSA 策略 · 10 秒 · 10/10。来源：`g1-scratch-musa-final-reloaded`。

如果你本轮未通过，保留全部文件并如实记录失败；不要放宽距离、取消终止条件或换成 Release 中的成功权重来宣布本次训练达标。

## 步骤 10：在 GPUFree 浏览器查看曲线和训练前后视频

`--defer-render` 已保留轨迹，可在训练结束后成像：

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

此脚本只用保存的 qpos 做 CPU 前向成像，不重新积分动力学。已有视频不会覆盖；已经成像过的文件跳过对应命令。

沿用当前 Pod 的 Jupyter 登录会话，在文件列表打开 `web/${G1_RUN}-native-training.html`，或用 `/files/` 路由。若 Jupyter 根目录为 `/root`、项目目录与本教程相同，形式为：

```text
/files/gpufree-data/gpufree-robotics-lab/web/<本次 G1_RUN>-native-training.html
```

不要将另一个人的 Pod 域名复制给新 Pod 使用。页面展示实际曲线、最初随机策略的视频和最终原生 MUSA 独立评估；曲线中的回合长度只代表存活，不能代替脚步和距离验收。当前真实 Pod 的看板已在 Chrome 打开，并检查十秒视频可以完整播放。

## 步骤 11：导出本轮图表、视频和全部留底

通过独立验收后执行：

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

报告保留训练阶段的实际指标及全部十回合轨迹。视频为固定第一环境的完整回合，不挑选最好看的回合；是否成功仍看全部十回合。每轮目录保留配置、代码快照、模型/原生源码锁、权重、父检查点哈希、TensorBoard、指标与原始状态。短失败视频按真实终止时间结束，不补帧凑十秒。

相同流程也可在 `G1_From_Scratch.ipynb` 中点击运行全部单元格，或直接运行：

```bash
python scripts/run_g1_scratch.py --mode full --prefix another-new-run
```

当前 Pod 上各完整训练阶段已实际完成；新版笔记本的 quick 三个代码单元也已执行通过。新的空 Pod、全新镜像冷启动及所有随机种子的成功率仍未验收。

## 逐轮复盘：每次为什么调整，结果视频是什么

下面补齐主链以外的正式训练轮次。视频都来自各轮自己的保存轨迹，主链步骤中的 pilot、v1、v3、原生继续训练视频已经逐项列出。视频元数据还记录文件 SHA256、来源轨迹和物理后端，见 [完整视频清单](round-videos.json)。

### 最初 CPU 物理短训练：确认能更新参数，尚未学会行走

最初的 2048 次采样只检查 Gym 接口、有限轨迹和 MUSA 参数更新；物理在 CPU。评估到第 60 步因高度降到约 0.448 米而结束，未形成步态。下面由当时留存的 60 个状态重新成像，不是新做动力学回放。随后才转向原生 MUSA 物理实验。

[![GPUFree · CPU 初步训练 2048 次 · CPU 物理 / MUSA 策略 · 1.2 秒 · 60 步后跌倒，未学会行走](assets/rounds/cpu_smoke.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-cpu_smoke.mp4)

GPUFree · CPU 初步训练 2048 次 · CPU 物理 / MUSA 策略 · 1.2 秒 · 60 步后跌倒，未学会行走。来源：`g1-training-smoke`。

### 早期原生 29 动作任务：先确认“真训练”，结果仍会跌倒

**观察：** 原生接触物理、MUSA 状态与 PPO 更新已经接通，但机器人没有稳定步态。

**本轮设置：** 32 环境、131072 次采样、29 动作、seed 42；该早期留底运行使用图执行。**思路：** 先验证设备所有权、梯度和保存链路，再看是否产生可学习行为。**实际结果：** 平均约 1.4 秒结束，仍跌倒，未通过行走。后续图压力出现错误，因此当前教程默认直接步进；不能把此早期图运行视为长期图兼容证明。

[![GPUFree · 早期原生 29 动作训练 · MUSA 物理 / MUSA 策略 · 1.4 秒 · 早期任务，未学会行走](assets/rounds/early.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-early.mp4)

GPUFree · 早期原生 29 动作训练 · MUSA 物理 / MUSA 策略 · 1.4 秒 · 早期任务，未学会行走。来源：`g1-native-seed42-r2`。

### 预训练残差对照：验证模型和控制链，但不计入从零学习

**观察：** 需要区分“后端/模型能否运行已有步态”和“随机网络能否学会步态”。

**改动：** 使用固定版本 MuJoCo Playground G1 行走模型、103 维观测和官方 actor，冻结该 actor，只训练随机残差网络，128 环境、131072 次采样，seed 123。**思路：** 建立兼容性与控制链对照。**实际结果：** 微调前就能走十秒，微调后 10/10，不能归因于从零学会步态。模型与控制方式同时改变，也不能把它和早期任务当作同配置对照。

[![GPUFree · 预训练 actor 冻结后的残差对照 · MUSA 物理 / MUSA 策略 · 10 秒 · 预训练对照，排除从零结果](assets/rounds/control.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-control.mp4)

GPUFree · 预训练 actor 冻结后的残差对照 · MUSA 物理 / MUSA 策略 · 10 秒 · 预训练对照，排除从零结果。来源：`g1-walking-finetune-seed123-r1`。

### 去掉官方 actor，从随机网络训练一百万次：仍然失败

**改动：** 保留当时的行走模型/103 维观测，完全不实例化官方 actor；策略只控制 12 个腿部目标，动作尺度 0.25 rad，其他关节固定。128 环境，seed 124，原生 MUSA 采样和更新，1048576 次采样。

**思路：** 直接检验相同场景中随机策略的可学习性，而非只对能走的基策略做小修正。**实际结果：** 平均约 1.41 秒、最长 1.46 秒，0/10。延长训练本身没有解决这套配方的跌倒问题。

[![GPUFree · 去掉 actor 后从零训练一百万次 · MUSA 物理 / MUSA 策略 · 1.4 秒 · 0/10](assets/rounds/legacy.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-legacy.mp4)

GPUFree · 去掉 actor 后从零训练一百万次 · MUSA 物理 / MUSA 策略 · 1.4 秒 · 0/10。来源：`g1-walking-scratch-seed124-r1`。

### 转向 v1 pilot：同时重建任务条件和采样后端

**看到的问题：** 一百万次原生采样仍未形成稳定控制；纯物理基准中已测 MUSA 直接模式也没有超过 CPU 线程基准。

**调整：** 换用锁定的 Menagerie `scene_mjx.xml` 和 home 姿态；观测从 103→50，动作保留 12 个腿部目标、尺度从 0.25→0.5 rad；每侧腿 Kp 为 `[100,100,100,150,40,40]`，Kd 为 `[2,2,2,4,2,2]`，Kd 置于执行器速度偏置并将腿部被动阻尼置零，避免重复叠加。采样改用 16 个持久 CPU 工作线程，PPO 仍在 S4000。重新以 seed 125 随机初始化。

**思路：** 简化学习问题，明确 PD 条件，并缩短迭代周期。**实际结果：** pilot 仍失败，视频见步骤 5；接续到 4M 后才稳定前移，随后又发现滑步，见步骤 6。这是多项联合调整，不是严格的单因素实验。

### v2：想抑制滑步，结果退回站立

**看到的问题：** v1 可以前进，但脚部交替为零，说明奖励允许贴地移动。

**调整：** 从 v1 接续，目标摆动高度 0.10→0.06 m、速度跟踪 sigma 0.25→0.06、相位高度 Gaussian 权重 1→2、误差尺度 0.01→0.0016；增加脚高低于 0.015 m 时的 XY 滑移平方代价，权重 3；yaw 奖励移除常数项，entropy 设为 0.003，seed 126，追加 4194304 次。

**思路：** 拉开站立、滑步和抬脚的收益。**实际结果：** 累计 8421376 次后，十回合虽站满十秒，但仅前移约 0.05 米，交替仍为零，0/10；中途原生 MUSA 重载也未通过。较强的滑移抑制和已收缩的探索可能让策略偏向站立，这是一种解释，不是已完成的因果验证。因此 v3 回到会前移的 v1 检查点，并重新增加探索。

[![GPUFree · v2 退回站立 · CPU 物理 / MUSA 策略 · 10 秒 · 0/10](assets/rounds/v2.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v2.mp4)

GPUFree · v2 退回站立 · CPU 物理 / MUSA 策略 · 10 秒 · 0/10。来源：`g1-cpu-legged12-v2-seed126`。

### v4 旁路：加强重心课程，仍未全部达标

**看到的问题：** 抬脚需要与重心转移配合，单有脚高目标可能不够。

**调整：** 另从 v1 开始，沿用 v3 的线性脚高/腾空时间形式；脚部相位权重 2→10，目标脚高 0.06→0.05 m，相位频率 1→0.8 Hz；增加骨盆横向目标——双脚中点减去 `0.07 × sin(phase)`，权重 5、sigma 0.0036；速度命令 0.4→0.2 m/s。seed 128，同样追加 8388608 次，探索重设 -0.9、entropy 0.01。

**思路：** 用人工设计的状态奖励引导重心转移，不直接提供动作或教师网络。**实际结果：** CPU 内评估 5/10；每回合交替 15 次，但五回合距离不足一米。该分支不进入最终权重链，也没有据此宣布原生 MUSA 验收通过。

[![GPUFree · v4 旁路重心课程 · CPU 物理 / MUSA 策略 · 10 秒 · 5/10](assets/rounds/v4.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-v4.mp4)

GPUFree · v4 旁路重心课程 · CPU 物理 / MUSA 策略 · 10 秒 · 5/10。来源：`g1-cpu-legged12-v4-seed128`。

### 短流程验证轮次

以下轮次用于检查 Notebook、构建修复后的重新执行及短训练保存链路，不是正式的行走成功证据。没有记录到对应算法变更的轮次不编造“改动思路”；保留原参数、执行结果和本轮视频，方便复核。

### Notebook 短流程：g1-native-notebook-20261128-154714-312556

累计采样：4096；参数：`{"task": "g1", "steps": 4096, "worlds": 8, "epochs": 4, "seed": 42, "out": "artifacts/g1-native-notebook-20261128-154714-312556", "graph": true}`。该轮用于入口/短训练验证，不计入正式步态收敛。早期 G1 单轮完成不表示对应整本 Notebook 的后续单元均完成。

[![GPUFree · Notebook 短流程：g1-native-notebook-20261128-154714-312556 · MUSA 物理 / MUSA 策略 · 1.28 秒 · 短验证，不计行走成功](assets/rounds/nb1547.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nb1547.mp4)

GPUFree · Notebook 短流程：g1-native-notebook-20261128-154714-312556 · MUSA 物理 / MUSA 策略 · 1.28 秒 · 短验证，不计行走成功。来源：`g1-native-notebook-20261128-154714-312556`。

### Notebook 短流程：g1-native-notebook-20261128-160955-621776

累计采样：4096；参数：`{"task": "g1", "steps": 4096, "worlds": 8, "epochs": 4, "seed": 42, "out": "artifacts/g1-native-notebook-20261128-160955-621776", "graph": true, "host_early_stop": false}`。该轮用于入口/短训练验证，不计入正式步态收敛。早期 G1 单轮完成不表示对应整本 Notebook 的后续单元均完成。

[![GPUFree · Notebook 短流程：g1-native-notebook-20261128-160955-621776 · MUSA 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功](assets/rounds/nb1609.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nb1609.mp4)

GPUFree · Notebook 短流程：g1-native-notebook-20261128-160955-621776 · MUSA 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功。来源：`g1-native-notebook-20261128-160955-621776`。

### Notebook 短流程：g1-native-notebook-20261128-165921-989714

累计采样：4096；参数：`{"task": "g1", "steps": 4096, "worlds": 8, "epochs": 4, "seed": 42, "out": "artifacts/g1-native-notebook-20261128-165921-989714", "graph": false, "host_early_stop": false}`。该轮用于入口/短训练验证，不计入正式步态收敛。早期 G1 单轮完成不表示对应整本 Notebook 的后续单元均完成。

[![GPUFree · Notebook 短流程：g1-native-notebook-20261128-165921-989714 · MUSA 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功](assets/rounds/nb1659.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nb1659.mp4)

GPUFree · Notebook 短流程：g1-native-notebook-20261128-165921-989714 · MUSA 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功。来源：`g1-native-notebook-20261128-165921-989714`。

### Notebook 短流程：g1-walking-notebook-20261128-193615-982129

累计采样：16384；参数：`{"out": "artifacts/g1-walking-notebook-20261128-193615-982129", "steps": 16384, "worlds": 16, "seed": 123, "mode": "fine-tune", "check": false}`。该轮用于入口/短训练验证，不计入正式步态收敛。早期 G1 单轮完成不表示对应整本 Notebook 的后续单元均完成。

[![GPUFree · Notebook 短流程：g1-walking-notebook-20261128-193615-982129 · MUSA 物理 / MUSA 策略 · 10 秒 · 预训练对照，排除从零结果](assets/rounds/nbteacher.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nbteacher.mp4)

GPUFree · Notebook 短流程：g1-walking-notebook-20261128-193615-982129 · MUSA 物理 / MUSA 策略 · 10 秒 · 预训练对照，排除从零结果。来源：`g1-walking-notebook-20261128-193615-982129`。

### Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-pilot

累计采样：16384；参数：`{"out": "artifacts/g1-scratch-notebook-20261128-212301-759005-pilot", "steps": 16384, "worlds": 128, "seed": 125, "mode": "scratch", "check": false, "physics": "cpu", "recipe": "legged12-v1", "resume": null, "rollout_steps": 128, "batch_size": 512, "epochs": 10, "optimizer": "foreach", "entropy_coef": 0.0, "speed": 0.4, "learning_rate": null, "reset_log_std": null, "defer_render": true}`。该轮用于入口/短训练验证，不计入正式步态收敛。早期 G1 单轮完成不表示对应整本 Notebook 的后续单元均完成。

[![GPUFree · Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-pilot · CPU 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功](assets/rounds/nbpilot.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nbpilot.mp4)

GPUFree · Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-pilot · CPU 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功。来源：`g1-scratch-notebook-20261128-212301-759005-pilot`。

### Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-native-training

累计采样：17408；参数：`{"out": "artifacts/g1-scratch-notebook-20261128-212301-759005-native-training", "steps": 1024, "worlds": 8, "seed": 129, "mode": "scratch", "check": false, "physics": "musa", "recipe": "legged12-v1", "resume": "artifacts/g1-scratch-notebook-20261128-212301-759005-pilot/policy.zip", "rollout_steps": 64, "batch_size": 512, "epochs": 5, "optimizer": "foreach", "entropy_coef": 0.001, "speed": 0.4, "learning_rate": 0.0001, "reset_log_std": -1.5, "defer_render": true}`。该轮用于入口/短训练验证，不计入正式步态收敛。早期 G1 单轮完成不表示对应整本 Notebook 的后续单元均完成。

[![GPUFree · Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-native-training · MUSA 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功](assets/rounds/nbnative.jpg)](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/g1-round-nbnative.mp4)

GPUFree · Notebook 短流程：g1-scratch-notebook-20261128-212301-759005-native-training · MUSA 物理 / MUSA 策略 · 1.24 秒 · 短验证，不计行走成功。来源：`g1-scratch-notebook-20261128-212301-759005-native-training`。

中断或因运行错误未得到最终评估的尝试，继续保留为失败记录；不制作虚构的“最终结果视频”。有关动态库原地覆盖、图捕获/压力和两项碰撞失败的完整诊断见 [失败记录](failures.md) 及 v0.1.0 完整实验留底。

## 使流程可运行的工程调整：与步态改进分开记录

| 看到的问题 | 实际处理 | 调整思路及验证边界 |
|---|---|---|
| 原仓库入口为空 | 搜索到官方 `_c` 实现，锁定三份源码和 SHA256 | 先确认真实可用的实现，再做编译；不能由空入口推断没有 MUSA 源码 |
| 原镜像 EGL/GL 库含零字节文件 | 私有目录解包固定 Mesa，使用 llvmpipe | 先得到稳定成像路径；不修改宿主驱动，也不声称 GPU 图形加速 |
| 原生数组转 Torch 时上下文无效、退出时 Stream 报错 | 先建立 Torch MUSA 上下文，在所属 ScopedDevice 包装视图；Stream 析构补所属上下文保护 | 修复框架互操作与生命周期，不把退出正常当作已学会步态 |
| 图捕获临时分配与图压力错误 | 统一缓存 dtype；当前教程回到直接步进 | 小图成功不等于批量图长期稳定，32 世界以上图压力仍未验收 |
| 构建时原地覆盖活动共享库引发崩溃 | 复制到新文件后原子 rename，并在无活动训练时构建 | 保留中断现场，修复后重新运行；该操作错误不归为物理模型失败 |
| G1 可选 host early-exit 严格数值对照未通过 | 对 G1 禁止该选项 | 不为了吞吐放宽精度门槛；倒立摆验证不能替代 G1 验证 |
| 两项盒体边碰撞无接触 | 保留失败与诊断，没有盲改内核或删测试 | G1 平面任务通过也不能覆盖通用碰撞缺陷 |

这些工程修复都有独立原始日志，见 [完整失败记录](failures.md)。没有最终评估的中断尝试不进入行走成功计数，也不配上其他轮次的视频。

## 使用边界与镜像封装

固定后端先前完整测试为 779 项：776 通过、2 项盒体边碰撞失败、1 项跳过，退出码 1。这些失败没有通过删除测试或放宽容差消失。默认使用直接步进；图压力未修复，且已测批量的 MUSA 纯物理吞吐没有超过 CPU 线程基准。

本次行走只验证固定平面、固定前进命令与有限初始关节扰动。长时间稳定、复杂地形、强扰动、实时浏览器三维交互和实机迁移尚未验收。[镜像模板](https://github.com/yfge/gpufree-robotics-lab/blob/v0.1.1/packaging/Dockerfile.experimental) 复用 GPUFree 现有 Jupyter/SSH 服务，但基础 digest、新镜像构建及新 Pod 冷启动仍未验收。

## 文末附件：全部源码、逐轮视频与原始实验

- **[完整源码包：gpufree-robotics-lab-v0.1.1-source.tar.gz](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/gpufree-robotics-lab-v0.1.1-source.tar.gz)**：全部项目脚本、Notebook、构建配置、补丁、依赖锁，以及固定的三份第三方原生源码、原始归档和 G1 模型；不含训练权重、虚拟环境或厂商 SDK/Torch。SDK/Torch 由上面的匹配基础环境提供。
- **[项目逐文件源码全文](full-source.md)**：所有项目脚本和配置均展开到完整文件，附逐文件 SHA256；离线文章最末尾也内置了可展开的全文。
- **[逐轮视频包](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/gpufree-g1-round-videos-v0.1.1.tar.gz)**：包含本文各轮结果视频、来源清单、后端、采样量和文件哈希；离线文章已嵌入这些视频，可以断网播放。
- **[完整原始实验包、权重与失败现场 v0.1.0](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.0)**：保留原训练结果，不因本文重排而改写。
- **[v0.1.1 下载校验](https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/SHA256SUMS)**：下载后执行 `sha256sum -c SHA256SUMS --ignore-missing`。源码包内部另有 `SOURCE_MANIFEST.json`，列出所有文件的哈希。逐轮视频包解压到项目的 `artifacts/` 下，可按 `docs/round-videos.json` 重新导出带内嵌视频的文章。

解压源码包时使用新空目录，跳过步骤 1 的 `git clone`，进入解包目录后从 `source scripts/env.sh` 和环境检查继续；若源码和模型已经随包提供，构建会复用这些固定文件。镜像系统包和 Python 安装仍依赖匹配环境，不是脱离厂商运行时的完整离线安装盘。
