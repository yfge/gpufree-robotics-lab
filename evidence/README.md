# GPUFree S4000 实验留底

主结果是从随机权重的 `g1-scratch-musa-final-seed129`：新进程原生 MUSA 物理中 10/10 回合行走十秒，无预训练 actor，完整来源与时钟审计通过。

这里保留体积较小的原始 JSON、训练曲线和测试日志。完整轨迹、代码快照、权重、视频、构建记录、厂商测试及失败现场在 [v0.1.0 Release](https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.0) 的完整实验包中。

新的十秒行走结果位于 `g1-walking-finetune-seed123-r1`：官方基策略冻结，PPO 残差真实更新，10/10 回合通过。`g1-reference-*` 为明确标注无训练的官方策略对照；`g1-walking-reloaded-*` 为重载保存权重的独立评估。基策略在训练前已有行走能力；新结果不能归因为从零学会步态。

`delivery-verification.json` 记录保存权重与报告哈希一致、64 个模型文件、6 个已执行笔记本单元及已知测试失败。它是当次运行的证据，不是本地 CPU 或新 Pod 的兼容性证明。

- `g1-native-seed42-r2`：真实 PPO，G1 没有学会稳定行走；该参考运行使用图执行，当前默认复现入口已改回直接模式。
- `pendulum-native-seed43-host-r2`：真实 PPO，倒立摆 10 个固定种子评估均到 1000 步。
- `g1-native-smoke` / `g1-native-worlds8`：接触物理和 CPU 对照。
- `g1-throughput-recorded`：12 组已完成的被动物理基准，未通过的图压力配置不填吞吐。
- `vendor-tests-final.log`：779 项测试、2 项失败、1 项跳过，退出码 1。

文章中的 `artifacts/...` 路径均相对于完整实验包根目录；Git 仓库中的精选副本位于本目录。诊断/历史汇总脚本需要完整包里的对应输入。

从随机权重的新实验单独留存：`g1-cpu-legged12-seed125-pilot` → `g1-cpu-legged12-seed125-4m` 的初始网络可由种子重建，逐级检查点哈希已核验。v1 原生复测虽前进十秒但未抬脚；v2 退回站立，均为失败。完整 500 × 10 条状态、控制和脚部轨迹及各轮源码在 Release 包中，不以汇总曲线取代步态验收。

当前主结果为 `g1-scratch-musa-final-seed129` 与 `g1-scratch-musa-final-reloaded`：随机初始化来源逐级核验，全程 MUSA 策略更新、最后原生 MUSA 物理继续训练与独立重载均为真实实验。最终 10/10 行走十秒，原始轨迹核算和仿真时钟通过。详见 `scratch-lineage-verification.json` 与 `independent-verification.json`。
