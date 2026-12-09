# GPUFree 新版 Warp-MUSA G1 实验操作

这是研究中的训练包，尚未通过稳定向前行走验收。不要将随包实验权重当成已训练好的行走模型。

## 1. 先确认 GPUFree Pod

在 GPUFree 创建 MTT S4000 实例，选择已匹配的 vLLM MUSA / 261118 镜像，打开现有 Web OS / JupyterLab 终端。当前实测 Pod 是双卡、30 核CPU、200GB内存；单卡只能顺序运行分支。价格和可用库存以创建时控制台为准。

不要直接升级系统Torch、驱动或固件。先检查：

```bash
mthreads-gmi
/usr/local/musa/bin/musaInfo
/usr/local/musa/bin/mcc --version
python3 --version
```

匹配版本、模型及依赖安装详见本目录 `BACKEND-REPRODUCE.txt`，本目录 `ROUNDS.md` 列出实际组合。官方 Warp 安装故障及临时打包修复也必须记录，不能隐藏在“一键成功”叙述中。

## 2. 指定隔离的后端环境

完成新后端安装后设置实际目录。该目录应已包含 `.venv`、固定提交源码和核验过的G1模型：

```bash
export GPUFREE_BACKEND_ROOT=/root/gpufree-data/mujoco-warp-s4000-20261208T102100Z
export PATH=/usr/local/musa/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/musa/lib:${LD_LIBRARY_PATH:-}
export WARP_CACHE_PATH=$GPUFREE_BACKEND_ROOT/cache/warp
export MUSA_VISIBLE_DEVICES=0
export MODEL=$GPUFREE_BACKEND_ROOT/models/unitree_g1/scene_mjx.xml
```

这里的日期目录是本次实测位置，换Pod应改成自己的安装目录。源码工作目录和每轮输出应放在 `/root/gpufree-data` 的独立目录。不要覆盖已有实验。

## 3. 从随机权重验证最小任务

在本目录运行。输出目录已存在时脚本会拒绝覆盖：

```bash
python3 launch.py --gpu 0 \
  --out "$PWD/r00-own-check" --model "$MODEL" \
  --worlds 128 --seed 225 --recipe legged12-v7 --reset-graph \
  --check --note 'own Pod minimum check, random initialization'
```

读取相邻 `.log`、`-exit.json` 和输出目录 `result.json`。第一次JIT明显较慢；检查通过只说明真实状态、设备与步进可用，不能说明机器人学会行走。

## 4. 真正执行 PPO

这条命令不传 `--resume`，因此从随机网络开始。它是研究任务入口，不保证在所选训练步数内收敛：

```bash
python3 launch.py --gpu 0 \
  --out "$PWD/r01-own-random-ppo" --model "$MODEL" \
  --worlds 1024 --steps 8388608 --rollout 32 --batch 1024 \
  --epochs 5 --lr .0003 --entropy .001 --logstd -1.8 \
  --seed 225 --recipe legged12-v7 --reset-graph \
  --note 'random-weight PPO, no pretrained policy; convergence not guaranteed'
```

实际已执行的课程链见 `ROUNDS.md` 的逐轮表。要逐轮重现，应使用对应奖励版本、父权重和参数，而不是把所有轮次改成最终奖励。`launch.py` 启动独立进程组，并每30秒记录 `mthreads-gmi`。关闭浏览器不会停止训练；不要因此关机或释放Pod。

每轮 `progress.json` 和 `metrics.jsonl` 包含交互次数、优化器更新次数、梯度设备、参数相关记录和CPU物理审计。训练日志的平均脚步数包含随机探索，不能代替保存权重的确定性评估。

## 5. 保存权重后独立验收

新进程必须使用训练时的相同奖励/观测版本。v7使用朝向反馈，其50维输入中有两个通道语义与v1～v6不同：

```bash
python3 launch.py --gpu 0 \
  --out "$PWD/r02-own-independent-eval" --model "$MODEL" \
  --worlds 10 --seed 225 --recipe legged12-v7 --reset-graph \
  --resume "$PWD/r01-own-random-ppo/policy.pt" \
  --eval-only --eval-seed 20261212 \
  --note 'independent saved-policy evaluation, fresh seed'
```

检查 `reloaded-evaluation.json` 的10个回合，以及原始 `reloaded-trajectories.npz`。任一回合未满足10秒、前进1米、至少6次脚步交替或发生跌倒，即不满足10/10稳定行走验收。

## 6. 参数和设备证据

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  "$GPUFREE_BACKEND_ROOT/.venv/bin/python" audit_weights.py --root "$PWD"
```

该脚本独立核对actor和critic是否变化、每轮初始网络是否匹配父检查点、父文件SHA256是否匹配、随机种子的初始网络是否一致。它会明确断言失败，不把单纯critic更新或logstd改变当成actor学会步态。

`verify_results.py` 依据实际轨迹复查时钟、姿态、位移和交替关系。技术检查和eval-only目录不应混入正式训练样本计数。

## 7. 生成真实结果视频

```bash
"$GPUFREE_BACKEND_ROOT/.venv/bin/python" render_video_musa.py \
  --run "$PWD/r02-own-independent-eval" --model "$MODEL" --label reloaded
```

视频取环境0的完整首回合，原速；GPU仅渲染已记录状态，ffmpeg在CPU编码。不进行第二次动力学积分，不挑选最佳环境，不给跌倒短回合补足10秒。缺少GPU渲染条件时可使用 `render_video.py` 的CPU渲染路径，但需要清楚标注实际渲染设备及MuJoCo版本。

## 8. 浏览器与镜像

沿用GPUFree的Jupyter文件入口展示训练曲线、视频和结果。Jupyter沙箱HTML中的相对子资源可能因认证失败而无法加载；当前Pod的离线预览HTML内嵌了自己的视频并已实际播放核验。没有公开新的网络端口，也没有改生产集群。

镜像封装应在已锁定的GPUFree基础镜像上添加隔离依赖与本包，继承原Web OS入口；厂商驱动仍由宿主机提供，不在容器中升级。registry digest、完整镜像构建和新Pod冷启动验收尚未完成。应先通过训练与独立验收，再将通过的配置和镜像标记为可体验版本。
