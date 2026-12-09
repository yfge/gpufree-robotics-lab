# 新版Warp-MUSA训练证据

最终验收见final-acceptance.json：两个新进程独立20/20回合通过10秒行走。r14-device/progress/lineage/result记录设备、梯度、更新与血缘；两个independent-seed文件为完整回合结果。weight-audit.json独立核对全部14轮actor/critic更新、父检查点与随机根。

rounds01-14-summary.json由原始arguments/progress/result/evaluation和视频元数据导出；r01及r11/r12采用故障或中断最终检查点重评，不能用其早期中途结果替代。through-r10文件和archive-verification.json保留早期失败快照。完整原始轨迹、权重、代码和GPU日志在v0.2.0实验包；逐项校验见final-artifact-verification.json。

CPU mj_step计数是Python接口调用审计，结合MUSA状态指针、设备、kernel编译和GPU日志判断；不是仅凭利用率得出的结论。物理/策略更新在MUSA，CPU调度与部分主机传输仍存在。
