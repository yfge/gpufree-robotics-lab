# G1 续训版 R20

使用同一套 MuJoCo Warp-MUSA 后端和 G1 模型。R20 包含 R17 训练得到的网络和一个 56 参数的反馈控制器。两者要配套加载。桌面可在训练中查看随机探索采样，训练结束后切到确定性评估。

## 已部署的 S4000 桌面

- **G1 步态训练** 显示三组 PPO 的累计曲线。按 B 切回原版，按 N 看优选版，空格暂停显示。
- **G1 续训版行走** 可以回放各阶段轨迹，也能点「启动现场仿真」重新计算。仿真 10 秒实际计算约需 28 至 33 秒，另加加载时间。
- **G1 步态对比** 循环播放同起点、同镜头、同一时刻的 10 秒原速视频。
- **G1 再训练一轮** 双击即使用 GPU 从交付策略开始 262,144 步独立训练。训练数据保存在 `gait/retrains/` 的新目录，关闭看板不会停止训练。完成后用新进程复测，保留全部失败回合，交付权重不变。

## 安装或升级

在 [v0.3.0 发布页](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.3.0) 下载 `G1-R20.tar.gz` 和 `SHA256SUMS`。先比对校验值，再解压。源码已包含在包内。若已按后端包的说明在当前终端设置 `CHECK_ROOT`，可在解压目录按下列方式试用。

```bash
sha256sum --check --ignore-missing SHA256SUMS
tar -xzf G1-R20.tar.gz
cd g1-r20
ln -s "${CHECK_ROOT:?请先准备 Warp-MUSA 后端}" runtime
G1_SKIP_SHORTCUTS=1 python3 gpufree-robotics-lab/experiments/warp-musa-g1/gait/install.py "$PWD"
bash demo/train-view.sh
```

要求已有 [Warp-MUSA 后端](../README.md)、G1 模型和带图形桌面的 Linux 环境。实测使用 Python 3.10、厂商 Torch 2.11.0.post1、torch_musa、MuJoCo 3.5、Warp 1.12、PyQt5、PyOpenGL、MTT GLX、ffmpeg/ffplay、flock 和 wmctrl。使用镜像原有驱动。

从仓库根目录运行。实验目录需要有 `env.sh`、`runtime/.venv`、`runtime/models/unitree_g1`、`records/` 和 `gait/` 实验数据。权重、录像和轨迹在单独的 R20 桌面包中，未放入 Git。使用新解压目录时，将 `runtime` 链接到本机已配置的后端，保留虚拟环境的实际安装路径。

```bash
lab=/root/gpufree-data/g1-lab
python3 experiments/warp-musa-g1/gait/install.py "$lab"
cd "$lab"
bash demo/train-view.sh
```

安装器校验 R20 文件摘要，保留原始实验，更新可识别的旧程序前会备份。设 `G1_SKIP_SHORTCUTS=1` 可跳过快捷方式安装。安装不启动训练。命令行操作如下。

```bash
# 默认复测 10 个环境，改变种子会改变起始关节角。
bash gait/delivery/repeat.sh 20261213
# 另一进程、100 个环境，失败回合也保存在 gait/retests/。
AUDIT_WORLDS=100 bash gait/delivery/repeat.sh 20261229
# 需要继续训练时单独执行。有桌面时会自动打开新看板。
bash gait/continue.sh
```

直接使用上级目录的 `train.py` 时，需指定 `--recipe legged12-v7 --resume 路径/policy.pt --gait-adapter 路径/adapter.json`，其他参数参见 [续训命令](continue.sh)。`--separate-eval` 将验收留给单独的 `audit.py` 进程。未启用反馈控制器的历史策略仍走原控制路径。

## 本次代码检查

在已装好后端的 S4000 实例上，以下命令用 32 个并行环境检查从 R20 继续 PPO 更新。请在实验源码目录运行并将输出指向新目录。

```bash
source /root/gpufree-data/g1-lab/env.sh
python train.py --model "$MODEL" --recipe legged12-v7 --worlds 32 --steps 256 \
  --rollout 8 --batch 128 --epochs 1 --lr .000003 --seed 812 --reset-graph \
  --reset-logstd -3 --resume "$G1_ROOT/gait/delivery/policy.pt" \
  --gait-adapter "$G1_ROOT/gait/delivery/adapter.json" --separate-eval \
  --out "$G1_ROOT/gait/check-$(date +%s)" --note 'R20 isolated short update'
```

2026-12-22 实测退出码 0，2 次优化器更新，参数发生变化。两批独立复测使用保留的 R20 权重，种子 20261213、20261214 分别通过 10/10，均退出 0。小规模训练产生的临时权重未用于演示。

## 实测记录

平地仿真采用自由基座、50 Hz 控制，每步 5 个 4 ms 子步。每个环境只统计第一次复位后的首回合。通过要求包括 10 秒不摔倒、前进至少 1 米和双脚交替至少 6 次。后仰取躯干前轴仰角的正值，前倾帧按零计。R20 平均前倾分量 3.20°，平均绝对俯仰 3.40°。

| 版本 | 样本 | 通过 | 平均前进 |
| --- | --- | ---: | ---: |
| 原版 R14 | 20261213、20261214 | 20/20 | 1.37 m |
| 续训 R20 | 同上 | 20/20 | 2.10 m |
| R20 候选比较 | 20261226 | 98/100 | 2.02 m |
| R20 独立复测 | 20261229 | 95/100 | 2.04 m |

R15、R16 是从 R14 分出的实验。R17 从 R16 的第 262,144 步检查点继续训练 524,288 步。三组实验合计 3,145,728 次采样，训练进程记录 CPU 积分调用为零。另在 CPU MuJoCo 中用 CMA-ES 拟合反馈参数，R20 的搜索包含前向速度扰动。R18 至 R21 为控制器候选编号。增加侧向反馈的 R21 在候选比较中通过 97/100。另一次桌面续训只通过 8/10，均未替换 R20。

[数据摘要](evidence/summary.json) 保留批次、失败回合、权重校验值及参数更新记录。可用 `python3 evidence/summarize.py /路径/G1-gait-code.tar.gz --check` 复核历史实验归档。原始记录与本次整理后的代码分开保存。没有进行真机、复杂地形或长时间连续行走验证。
