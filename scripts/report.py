"""Generate the reproducibility article from measured result files."""
import csv
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'docs';DOC.mkdir(exist_ok=True)
FIG=ROOT/'artifacts/figures';FIG.mkdir(exist_ok=True)

def read(relative):
    path=ROOT/relative
    return json.loads(path.read_text()) if path.is_file() else {}

names=['pendulum-native-seed42-r3','pendulum-native-seed43-host-r2','g1-native-seed42-r2']
runs={name:read(f'artifacts/{name}/result.json') for name in names}
training_rows=[]
curves=[]
for name,result in runs.items():
    path=ROOT/f'artifacts/{name}/metrics.jsonl'
    rows=[json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []
    curves.append((name,rows))
    training_rows.extend({'run':name,'steps':r['steps'],'mean_episode_length':r['mean_episode_length'],
                          'mean_episode_return':r['mean_episode_return'],'elapsed_seconds':r['elapsed_seconds']} for r in rows)
if training_rows:
    with (FIG/'training-curves.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=training_rows[0].keys());writer.writeheader();writer.writerows(training_rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),dpi=160)
    for name,rows in curves:
        ax=axes[1] if name.startswith('g1') else axes[0]
        ax.plot([r['steps'] for r in rows],[r['mean_episode_length'] for r in rows],label=name.replace('-native','')+(' (interrupted)' if (ROOT/f'artifacts/{name}/interrupted.txt').exists() else ''))
    for ax,title in zip(axes,['Balance task | native MUSA physics + PPO','Unitree G1 | PPO experiment']):
        ax.set_title(title);ax.set_xlabel('Training transitions');ax.set_ylabel('Mean episode length');ax.grid(alpha=.2);ax.legend(fontsize=7)
    fig.suptitle('GPUFree / MTT S4000 / real training from random weights',fontsize=13)
    fig.tight_layout();fig.savefig(FIG/'native-training-curves.png');plt.close(fig)

def avg(values):return f'{statistics.mean(values):.1f}' if values else '尚无最终评估'
table=[]
for name,result in runs.items():
    if not result:
        interrupted=(ROOT/f'artifacts/{name}/interrupted.txt').exists()
        status='中断，保留原始曲线' if interrupted else '正在运行'
        table.append(f'| {name} | {status} | — | — | — |')
    else:
        table.append(f"| {name} | {result['timesteps']:,} | {avg(result['baseline_lengths'])} | {avg(result['trained_lengths'])} | {result['optimization_epochs']} / {result['adam_step_counters']} |")
benchmark=read('artifacts/g1-throughput-recorded/result.json')
bench_rows=benchmark.get('rows',[])
bench_table='\n'.join(f"| {r['backend']} | {r['worlds']} | {r.get('cpu_threads','—')} | {r['median_physics_steps_per_second']:,.0f} |" for r in bench_rows) or '| 等待无并发训练时测量 | — | — | — |'
if bench_rows:
    with (FIG/'physics-throughput.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['backend','worlds','cpu_threads','median_physics_steps_per_second'])
        for r in bench_rows:writer.writerow([r['backend'],r['worlds'],r.get('cpu_threads'),r['median_physics_steps_per_second']])

article=f'''# 在 GPUFree 浏览器里训练机器人：MTT S4000、宇树 G1 与 MUSA 实机复现

GPUFree 的浏览器入口已经可以承载国产 GPU 机器人实验：在同一个 S4000 Pod 中，宇树 G1 的接触物理、状态张量和 PPO 策略运行在 MUSA 上，CPU Mesa 负责把轨迹渲染成浏览器画面。我们从随机权重开始训练，保留代码、优化器、曲线与评估；其中 G1 的训练通路已打通，稳定行走仍未验收。

这篇记录对应 2026-11-28 的真实 GPUFree Pod。它也纠正了第一阶段的判断：原仓库入口为空，不能推出没有 MUSA 源码。继续搜索官方组织后，找到了可编译的原生实现，并完成 SDK 5.2.0 上的实际运行。

## 1. 先确认 Pod，而不是假设 CUDA 兼容

| 项目 | 本次实测 |
|---|---|
| GPU | MTT S4000，48 GiB，mp_22 |
| 驱动 / SDK / 固件 | 5.2.0-server / 5.2.0 / MTBios 3.4.8 |
| 系统 | Ubuntu 22.04 x86_64；Python 3.10.12；GCC 11.4 |
| Torch | 2.11.0.post1；torch_musa 运行时 2.11.0.post1+b431668 |
| 新增依赖 | MuJoCo 3.4.0、NumPy 1.26.4、SB3 2.7.0、Gymnasium 1.2.1、CMake 3.31.6 |
| 容器配额 | 30 CPU、100 GiB 内存；可访问分配的 MUSA/DRM 设备 |
| 图形 | CPU Mesa llvmpipe；未验证 S4000 图形渲染 |

复用了 GPUFree 现有镜像里的 Torch/MUSA SDK、SSH、Jupyter 和文件访问入口。实验写入独立数据盘目录，不更换驱动，不修改生产集群，不覆盖第一阶段数据。原镜像的 EGL 库存在零字节文件，因此将固定 Ubuntu Mesa 包解到私有目录，通过局部库路径启用 OSMesa。`sysdeps/debs` 和依赖锁随包保存。

设备、权限、固件和依赖证据见 `artifacts/preflight-native.json`、`artifacts/python-packages.json`。Python 调度、NumPy 接口与视频编码仍在 CPU 上；“GPU 物理与 GPU 策略”不表示整个流程没有 CPU 工作。

## 2. 找到真正可用的官方源码

| 官方仓库 | 本次锁定的提交 | 用途 |
|---|---|---|
| [mujoco_warp_musa_c](https://github.com/MooreThreads/mujoco_warp_musa_c) | ff587abf71f3f93adfd293003a9d42268ca2a40c | Python 接口与 MuJoCo 适配 |
| [mujoco_musa](https://github.com/MooreThreads/mujoco_musa) | dcf16eb7bd0783af070e09168ed2b0f6c5deb009 | C++ / MUSA 物理内核 |
| [axInfrastructure](https://github.com/MooreThreads/axInfrastructure) | 9f838fe4e894335068f5883ed00f2fac4bfff046 | 设备数组、流、图与 DLPack |

子模块按父仓库引用的提交下载，所有归档 SHA256 位于 `artifacts/source-download.json`。上游 README 声明 S4000/S5000 与 SDK 4.3.4；包元数据约束 Python 3.10、MuJoCo 3.4.0、axinfra 0.0.4。本次 SDK 是 5.2.0，因此通过真实编译与测试确认这一组合，而不是将文档支持范围直接外推。

G1 来自 [MuJoCo Menagerie 官方模型](https://github.com/google-deepmind/mujoco_menagerie/tree/79a68d43c43bf2a2b281495be4c0fe7759506db2/unitree_g1)，固定提交 `79a68d43c43bf2a2b281495be4c0fe7759506db2`。使用 `scene_mjx.xml`，nq=36、nv=35、29 个控制量。64 个模型与许可证文件逐一校验，详见 `packaging/model.lock.json`。

## 3. 从源码构建，到真实 G1 接触仿真

`scripts/build_vendor.sh` 建立继承厂商 Torch 的独立环境，编译 axInfrastructure 和 MuJoCo MUSA 共享库。构建并行度限制为 12；axInfra 目标 mp_22，原生物理库按上游配置编译 mp_22/mp_31。

```bash
bash scripts/build_vendor.sh
source scripts/env.sh
python scripts/verify_model.py
python scripts/native_smoke.py --scene g1 --worlds 8 --steps 128 --out artifacts/my-g1-check
```

本次 1 世界、256 步 G1 实验覆盖 1.024 秒模拟时间，产生真实接触，状态均为有限值。第一步相对 CPU MuJoCo 的 qpos 最大绝对误差约 `8.27e-8`，qvel 约 `2.13e-5`；256 步后 qpos 最大差约 `6.97e-5`。8 世界、128 步检查也通过。容差明确保存在结果中，不能把某个轨迹的吻合当成所有碰撞场景都正确。

`d.qpos`、`d.qvel`、`d.ctrl` 是原生 MUSA 数组。通过 DLPack 建立 Torch 视图，并验证设备为 `musa:0`、底层指针相等。浏览器视频使用 GPU 积分产生的 qpos；CPU 调用 `mj_forward` 准备渲染状态，其中也会进行前向计算；训练轨迹的积分没有交给 CPU `mj_step`。

厂商 MUSA 测试集（all_tests）的原始、缓存修复、可选提前结束版本均运行 779 项：776 项通过、2 项盒体边碰撞失败、1 项跳过。候选对与几何传输正确，两项失败发生在完整窄相路径，尚未修好。诊断代码与原日志全部保留，见 [失败记录](failures.md)。本次没有通过放宽容差或屏蔽失败来宣布兼容。

## 4. 原生物理和策略一起训练：实际学到了什么

采用原生 MUSA VecEnv 接入 SB3 PPO。物理在 MUSA 内核中推进；控制、观测、奖励使用 Torch 张量，SB3 NumPy 接口仍有设备传输。新运行另外审计 CPU `mj_step` 调用数，保存参数与梯度设备、优化器步数、训练前后权重哈希和代码快照。

| 实验目录 | 真实采样 | 训练前平均回合长度 | 训练后平均回合长度 | 优化轮次 / Adam 步数 |
|---|---:|---:|---:|---|
{chr(10).join(table)}

固定评估种子为 20261128，10 个回合、上限各 1000 步。视频另用种子 777，画面标签标明训练前后。倒立摆是验证“物理—采样—优化—评估—可视化”的最小任务；它不是 G1 行走能力的替代证明。

![GPUFree 原生 MUSA 训练曲线](../artifacts/figures/native-training-curves.png)

G1 是简化的速度跟踪任务：home 姿态加位置动作，加入前向速度、直立、动作与关节速度代价，跌倒终止。它没有成熟步态训练配方、课程或域随机化。本次 G1 的评估回合长度从 61.8 增至约 70.1 步，但平均回报反而从约 50.2 降至约 29.5，仍然跌倒，没有学会有效行走。

另做了扰动姿态与非零控制对照：64 步 G1 轨迹相对 CPU 的 qpos 最大偏差约 0.00407，说明短程第一步数值对照不能作为长时间轨迹一致性的保证。所有差异序列与原始状态随包保留。

直接调用版本在 86016 次采样后中断，保留为失败现场，没有最终评估。构建重跑原地覆盖实验共享库是操作失误，已改为原子替换；受影响运行不计作成功实验。新的完整参考实验重新从随机权重开始。旧直接调用版本使用补丁前已加载的缓存代码，环境随机数顺序由评估与视频重置延续；后续可选收敛检查版本明确重设训练环境种子。因此两者不是仅改变执行方式的公平速度或学习效果对比。早期 G1 与未完成对照运行期间有验证任务并发，其墙钟仅作过程记录；新的倒立摆参考运行按串行流程执行，学习阶段约 218.01 秒，不含前后评估和视频。以上均不能作为硬件加速倍率。

## 5. 图执行与并行吞吐：测量范围要说清楚

三处补丁均未修改原生物理内核：流析构增加所属上下文保护；临时数组缓存统一标量数据类型，避免每次调用重新分配。第二处补丁使单步图捕获可用。G1 与倒立摆都从相同初始状态对照直接调用和图执行，结果在约定容差内一致。Torch 外部流捕获在本环境报错，因此使用 axInfra 自有流，跨框架显式同步。

倒立摆默认求解器有 100 次迭代，图执行长训练观测到过高开销，因此保留日志后中断。另提供可选的 CPU 收敛检查调度：仅在所有原生 done 标记为真后结束迭代，不改物理方程、求解容差或最大迭代数。带非零控制和关节限位的倒立摆 64 步对照中，两种调度 qpos 完全相同；相对 CPU 的最终 qpos 最大误差约 2.79e-7。完整回归仍为相同的两项失败。G1 的这项严格对照差异约 5.01e-4，未达 5e-5 标准，因此训练接口对 G1 禁用该选项。该检查的失败现场和原始数组也保留。

下表为 G1 固定 home 控制下的**纯物理步**，不包含策略、奖励、观测复制、训练重置或渲染。每组 16 步预热、256 步测量、5 次重复测量，取中位数。机器人可以倒下，不能把它宣传成正常行走环境的端到端训练吞吐。CPU 与 GPU 采用同一 MuJoCo 3.4.0 模型配置（CPU 为 float64，MUSA 为 float32）；测量时不并发训练。

| 后端 | 并行世界 | CPU 线程 | 中位物理步 / 秒 |
|---|---:|---:|---:|
{bench_table}

CPU 与直接 MUSA 的全部六档测量已完成；图模式只完成 1 与 8 世界，32 世界及以上的压力路径未通过，多次复测出现运行时、固件和释放错误。它们没有填入吞吐数字。新的进程基础计算和 8 步直接 G1 数值复核均通过，但不能据此宣布图压力路径已修好。默认复现基准只执行已通过的直接模式，诊断脚本和所有失败版本保留。

本次覆盖批量内，原生 MUSA 吞吐未超过 CPU 线程基准。这个软件栈尚不能用于宣称 G1 物理加速优势，也不能从本次结果推断硬件上限。

原始试验时长、图准备耗时、最终状态与接触数位于 `artifacts/g1-throughput-recorded/`。CSV 位于 `artifacts/figures/`，可自行重新画图。

## 6. 在 GPUFree 浏览器里复现

将交付包解到 Pod 的独立数据盘目录，执行构建脚本，然后在 JupyterLab 打开 `Browser_Lab.ipynb`，选择“运行所有单元格”。默认 quick 模式执行短训练以验证路径；将 MODE 改为 full 可重新跑 131072 次采样。新的目录名包含时间戳，不覆盖参考权重或旧实验。

```bash
source scripts/env.sh
python scripts/native_train.py --task g1 --worlds 32 --steps 131072 --seed 42 --out artifacts/my-g1-training
python scripts/native_train.py --task pendulum --worlds 16 --steps 131072 --seed 43 --host-early-stop --out artifacts/my-balance-training
python scripts/dashboard.py
```

浏览器看板是 `web/index.html`，由现有 Jupyter `/files/` 路由提供，无需增加外部端口。视频嵌入页面，适配 Jupyter HTML 的安全隔离；不关闭认证或放宽安全策略。看板展示真实曲线与视频，TensorBoard 原始事件也保留。

`packaging/Dockerfile.experimental` 给出复用 GPUFree 现有镜像的封装方式：构建时编译依赖，运行时将实验输出放在数据卷，保留原来的 Jupyter/SSH 启动逻辑。目前尚未拿到并锁定基础镜像 registry digest，也没有完成镜像构建及新建 Pod 冷启动验收。因此当前交付是已在现有 Pod 验证的完整实验包；“用户创建 Pod 即可体验”仍需要最后的镜像验收。

## 证据与再次运行

- 官方源码与固定模型：`packaging/*lock*`、`artifacts/source-download.json`、`artifacts/model-manifest.json`。
- 构建与补丁：`artifacts/build-vendor.log`、`artifacts/built-libraries.sha256`、`packaging/patches/`。
- CPU 数值对照：`artifacts/g1-native-smoke/`、`artifacts/g1-native-worlds8/` 与相应原始日志；具体目录见证据索引。
- 训练：每轮目录包含权重、metrics.jsonl、baseline/result JSON、TensorBoard、视频和 NPZ 轨迹；新运行还含代码与参数快照。
- 测试与失败：`artifacts/vendor-tests*.log`、`docs/failures.md`。图验证与碰撞诊断也可独立运行。
- 包校验：交付归档的 SHA256 与逐文件清单随包提供。第一阶段归档保持不变，本文结论以第二阶段的真实原生 MUSA 实验为准。
'''
(DOC/'article.md').write_text(article)
print('Generated GPUFree native MUSA article and measured CSV/figure outputs')
