# GPUFree S4000 实验：失败与修复

以下失败均保留原始日志，不以跳过测试或放宽容差表示通过。

| 观察 | 处理与边界 | 证据 |
|---|---|---|
| 原入口 `MooreThreads/mujoco_warp_musa` 为空 | 扩大官方组织仓库搜索，找到 `mujoco_warp_musa_c` 与两个原生子模块。此前“没有可用源码”的判断已更正 | `packaging/source-lock.json`、`artifacts/source-download.json` |
| 原镜像 EGL/GL 库含零字节文件 | 私有目录解包固定 Ubuntu Mesa 依赖，使用 CPU llvmpipe；不修改宿主驱动与系统库 | 第一阶段原始记录及本包 `sysdeps/debs`、`packaging/mesa-packages.lock` |
| 进程退出时 axInfra 报 invalid device context | 为 Stream 析构补上与 Graph 析构相同的所属上下文保护 | `packaging/patches/axinfra-stream-context.patch`；`pendulum-native-cleanup-fixed.log` |
| 第一次训练在原生数组转 Torch 时上下文无效 | 先建立 Torch MUSA 上下文，在 ScopedDevice 内包装 DLPack 视图 | `artifacts/pendulum-native-seed42.log` |
| 第二次训练保存评估结果时 np.int64 无法 JSON 序列化 | 显式转换 Python int/float，保留失败目录 | `artifacts/pendulum-native-seed42-r2.log` |
| 图捕获期间反复分配临时数组，错误 900 | 缓存比较前统一 builtin float/int 与 ax.float32/int32；完整 779 项测试结果未新增失败 | `packaging/patches/scratch-cache-dtype.patch`；`native-graph-check.log`、`vendor-tests-cache-fixed.log` |
| 五步 RK4 图验证耗时过长 | 中断此实验并保留堆栈；G1 改为捕获单物理步。倒立摆主训练采用直接调用 | `native-graph-check-r3.log` |
| 图对照成功后，报告保存发生变量重名错误 | 将命令行参数与 NumPy 数组变量分开；重新执行保存结果 | `native-graph-check-g1.log`、`native-graph-check-g1-r2.log` |
| 在 Torch 外部流上图捕获报 unknown stream | 使用 axInfra 自有流捕获与执行；跨框架显式同步，不宣称消除了同步或传输 | `g1-native-seed42.log`、后续 r2 运行 |
| 倒立摆完整图执行试验耗时过高 | 2048 次采样用时约 117.85 秒后停止额外长训练；笔记本第一轮同类验证也中断并保留。该运行没有最终评估，不能算作已完成训练 | `pendulum-native-seed43-graph.log`、该目录 `interrupted.txt`、`notebook-execution.log` |
| G1 的可选提前结束严格对照未通过 | 64 步与完整迭代的 qpos 最大差约 5.01e-4，超过 5e-5 标准。训练接口对 G1 禁用此选项。倒立摆非零控制与限位场景差异为 0，且完整回归未新增失败 | `nonzero-control-check.log`、`nonzero-control-summary.json`、`vendor-tests-host-exit.log` |
| 构建重跑直接覆盖了正在使用的实验共享库 | 构建脚本原来使用原地 cp；覆盖后，旧直接调用对照在 86016 次采样后停止、倒立摆 host 运行以 139 退出、第二次笔记本报告 SIGSEGV。修正为复制到新文件后原子 rename，并在无活动训练时构建、做 G1 数值复核，再从随机权重重跑参考训练 | `final-bootstrap-check.log`、`pendulum-native-seed43-host.exit`、`notebook-execution-r2.log`、对应目录 `interrupted.txt`、`final-bootstrap-atomic.log`、`g1-atomic-rebuild-check/` |
| 上游两项盒体边碰撞没有产生接触 | 仍未解决，不能宣布整个后端完全兼容。G1 平面接触与 CPU 数值对照另行验证 | `vendor-tests.log`、`vendor-tests-cache-fixed.log` |
| 多批量图压力基准失败 | 原始基准完成 CPU 四档、直接 MUSA 六档、图模式 1/8 世界共 12 组有效五次测量；随后出现 H2D 错误 999。独立进程、固定对象及不同预热顺序的复测仍出现错误 1、782（GPU firmware hangs）、999 和释放异常，因此 32 世界及以上图压力未验收。默认笔记本和基准已切回直接步进 | `g1-throughput.log`、`g1-throughput-r2` 至 `r5` 的日志、代码快照及退出状态；`g1-throughput-recorded/result.json` |
| G1 原生 MUSA 从零训练 1048576 次仍跌倒 | 平均存活约 1.41 秒，最长 1.46 秒，0/10 行走通过；保留权重，不用官方 actor 的成功代替 | `g1-walking-scratch-seed124-r1/` |
| `legged12-v1` 存活与前进达标，却没有抬脚 | CPU 采样 / MUSA 更新累计 4227072 次；原生 MUSA 独立复测前移 3.14–3.25 米，但交替次数全为零，判为滑步、0/10 通过 | `g1-cpu-legged12-seed125-4m/`、`g1-scratch-candidate-a-native/` |
| `legged12-v2` 加强滑移惩罚后退回站立 | 累计 8421376 次；最终前移约 0.05 米、双脚交替为零。中途原生 MUSA 重载也未通过；继续课程试验，保留本轮失败 | `g1-cpu-legged12-v2-seed126/`、`g1-scratch-candidate-b-native/` |
| 普通 Torch Adam 的 `fused=True` 不支持 MUSA | plain / foreach 首步相对 CPU 最大误差约 1.49e-8；训练采用已验证的 Adam，不将未测试的厂商融合优化器当作可用路径 | `musa-optimizer-check/` |

## 两项碰撞失败的诊断范围

`CollisionTest.test_collision3('box_box_ee')`、`test_collision4('box_box_ee_deep')` 的 CPU 参考均有 1 个接触；完整 MUSA 窄相路径为 0。候选碰撞对正确产生，几何位置与旋转误差约为 float32 舍入量级。独立运行同一 C++ 几何函数，在 CPU 与 S4000 的小型诊断程序均能得到正确负接触距离，因此目前还不能把根因归给某个具体内核或编译器优化。

详见 `artifacts/collision-stage-diagnosis.json`、`box-edge-diagnosis.json`、`box-host.log`、`box-device-runtime.log` 及 `artifacts/box-host/` 源码。发现的 `int(box_dist) < 0` 转换差异不解释本次两个正距离投影的失败，未据此盲改物理内核。


从零训练后续的 `v3` 课程及原生 MUSA 继续训练已通过最终 10/10 十秒行走验收；上述滑步、站立和后端测试失败保持原结果。独立 `v4` CPU 课程为 5/10 通过，未进入最终权重链。

## 尚未验收

- G1 复杂地形、抗扰与长时间稳定性：当前从随机权重的指定平面任务已完成十秒验收，不能扩展为这些能力。
- 通用 MUSA 兼容性：只验证本次 S4000、SDK/驱动 5.2.0 组合及列出的模型。
- GPU 图形渲染：实际使用 CPU Mesa，不能宣传为 S4000 图形加速。
- 新镜像与新建 Pod：提供封装模板，尚未完成镜像构建与冷启动验收。

SSH 会话曾被远端关闭；Pod 与训练进程仍继续运行，已通过新连接核实。后续长任务采用脱离 SSH 会话的方式启动，结果以数据盘日志、退出状态与评估文件为准。

动态库覆盖是本次执行中的操作失误，不归咎于模型或 S4000 兼容性。此前已完成的 G1 主训练结果仍保留；未完成的倒立摆不计作成功实验。已保存的本轮检查点保留供恢复研究，新的完整参考运行重新从随机权重开始。

图压力的底层根因未确定，不能仅根据单次 G1 训练成功就宣布长期图生命周期兼容。压力测试后，新进程 Torch 运算得到预期 64.0；新的直接 G1 8 步检查保持有限并通过 CPU 数值对照（末步 qpos 差约 1.43e-7）。未重置物理 GPU、修改驱动或重启生产服务。失败图路径的吞吐不作推算。
