# GPUFree G1 从随机权重训练：实验记录

**最终验收尚未完成。** 必须从随机权重学会稳定前进行走，至少连续十秒。官方预训练 actor 的迁移和残差微调只作为技术对照，不计入本目标。

## 已完成与正在验证的路线

| 运行 | 物理 / 策略与梯度 | 采样 | 结果 |
|---|---|---:|---|
| `g1-native-seed42-r2` | MUSA / MUSA | 131072 | 简化 29 动作任务，仍跌倒，未学会步态 |
| `g1-walking-scratch-seed124-r1` | MUSA / MUSA | 1048576 | 无预训练 actor；最终 0/10 回合达标，平均约 1.41 秒，最长 1.46 秒 |
| `g1-cpu-legged12-seed125-pilot` | CPU / MUSA | 32768 | 新任务完整路径通过；平均评估约 1.25 秒，尚未学会行走 |
| `g1-cpu-legged12-seed125-4m` | CPU / MUSA | 累计 4227072 | 训练约 436 秒；十回合走满时间并前移约 3.2 米，但交替抬脚为零，**滑步，验收失败** |
| `g1-scratch-candidate-a-native` | 原生 MUSA 独立重载 | 不训练 | 10/10 存活十秒、前移 3.14–3.25 米，但双脚交替为零，**0/10 行走通过** |
| `g1-cpu-legged12-v2-seed126` | CPU / MUSA | 累计 8421376 | 追加训练约 337 秒；十回合均站满十秒，前移约 0.05 米、交替为零，**0/10 通过** |
| `g1-scratch-candidate-b-native` | 原生 MUSA 独立重载 | 不训练 | 中途检查点累计 6651904；前移约 0.03 米、交替为零，确认奖励诱导了站立 |
| `g1-cpu-legged12-v3-seed127` | CPU / MUSA | 追加 8388608 次的试验 | 使用自有 v1 检查点，提高探索、加入线性摆动脚高度与落脚腾空时间奖励；进行中 |
| `g1-scratch-candidate-d-native` | 原生 MUSA 独立重载 | 不训练 | v3 中途累计 8339456；十回合均存活十秒，已有交替抬脚，7/10 达到距离等全部门槛，尚未最终达标 |
| `g1-cpu-legged12-v4-seed128` | CPU / MUSA | 追加 8388608 次的试验 | 与 v3 独立，使用自有 v1 权重；加重脚部相位及骨盆横向转移奖励，速度命令 0.2 m/s；进行中 |

训练内随机动作回合、确定性评估、CPU 物理和原生 MUSA 独立验收分别记录。进程成功退出不等于机器人学会行走。

## 当前 `legged12-v1` 配方

- 模型直接来自已锁定的 Menagerie `unitree_g1/scene_mjx.xml`；不读取官方 ONNX 文件。机器人保留 29 个执行器，策略输出 12 个腿部目标，其余关节保持固定目标。
- 动作在 home 目标上缩放 0.5 rad，再按原模型控制范围裁剪。腿部 Kp 为每侧 `[100,100,100,150,40,40]`，Kd 为 `[2,2,2,4,2,2]`；Kd 明确由执行器速度偏置实现，腿部被动阻尼归零，避免重复叠加。
- 50 维观测包括本体速度、陀螺仪、重力、命令、腿部相对位置与速度、上一动作和相位。速度按代码中的固定比例缩放；不需要预训练归一化网络。
- 奖励包括速度跟踪、转动与直立代价、双脚相位高度、姿态和关节速度代价、跌倒代价。奖励按 0.02 秒控制周期缩放；跌倒代价为每次 2 个缩放后单位。
- CPU 使用 16 个工作线程和持久化的独立 `MjData`。每个线程通过 C 层 `nstep` 推进自己的状态，共享只读模型；控制周期为 0.02 秒。实现依据 [MuJoCo 3.4 Python 接口](https://mujoco.readthedocs.io/en/3.4.0/python.html#functions)。
- 策略参数、梯度和 PPO 更新位于 `musa:0`。原生 MUSA 物理另行加载相同模型设置和保存策略验收，不把 CPU 采样计为 GPU 物理。

源码、实际命令、任务规则、优化器设置、检查点来源、训练前后权重哈希与物理积分计数均保存在各运行目录。接续检查点仅来自本项目自己的随机初始化训练；保留父检查点的 SHA256。

`verify_scratch_lineage.py` 已对 pilot → v1 完成独立检查：以同一种子在没有读取保存权重、机器人模型或教师策略的形状环境中重建初始神经网络，其参数哈希与最初记录一致；再核对每级父 ZIP 的 SHA256、接续前后网络哈希及累计采样。后续提高探索标准差时单独记录变更，不将自有续训误写成重新随机初始化。

### 奖励迭代也保留失败

`v1` 的速度和宽松相位高度奖励允许机器人贴地移动。`v2` 收紧高度误差、加强贴地滑移代价，却使策略退回站立；存活曲线达到 500 步仍不能代表学会行走。`v3` 保持物理模型及 PD 参数，使用摆动期线性离地分数、支撑期高度分数、落脚时腾空时间奖励，并将相位频率改为 1 Hz；重新增加自有策略的探索噪声。各版本使用不同运行目录，旧配置、结果和检查点不覆盖。

`v4` 是明确的人工奖励课程：用脚部中点加相位偏移作为骨盆横向位置目标，帮助策略学习重心转移。它不直接给出动作，不载入教师网络；是否有益仍按独立结果判断，不能把奖励设计当作训练成功。

## 浏览器复现入口

先完成 README 中的匹配 GPUFree 基础环境构建，再打开 **`G1_From_Scratch.ipynb`**。默认 full 模式是真实训练，耗时取决于所选 Pod；quick 只检查短训练路径，不代表学会行走。

```bash
source scripts/env.sh
python scripts/g1_locomotion_train.py --mode scratch --physics cpu --recipe legged12-v1 \
  --worlds 256 --rollout-steps 64 --batch-size 1024 --epochs 5 --optimizer foreach \
  --steps 4194304 --seed 125 --out artifacts/g1-walking-my-scratch-run
python scripts/g1_locomotion_evaluate.py \
  --policy artifacts/g1-walking-my-scratch-run/policy.zip --mode scratch --recipe legged12-v1 \
  --seed 20261129 --out artifacts/g1-walking-my-native-evaluation
```

达到 10/10 后，再从全部原始轨迹重新核算，而非只读汇总或看一段视频：

```bash
python scripts/verify_walking_evidence.py --run artifacts/g1-walking-my-native-evaluation \
  --training artifacts/g1-walking-my-scratch-run
```

验收要求每个回合连续 500 个控制步、无中途重置或跌倒、前进至少一米、双脚交替至少六次；同时核对保存权重、MUSA 设备和外力信息。条件未满足时，不宣布目标完成。

## MUSA 优化器检查

当前 S4000 / Torch 2.11.0.post1 的独立合成网络检查中，普通 Adam 与 foreach Adam 相对 CPU 的首步最大误差均约 `1.49e-8`。`torch.optim.Adam(fused=True)` 明确报不支持，并提示厂商另有 `torch_musa.optim.FusedAdam`；当前机器人训练未依赖该未经实际验证的厂商融合类。

这项检查是优化器兼容性测试，不能当作 G1 端到端吞吐。原始脚本、失败信息和测量在 `artifacts/musa-optimizer-check`。已有图压力与两项盒体边碰撞失败仍保留，未通过跳过测试来宣称兼容。
