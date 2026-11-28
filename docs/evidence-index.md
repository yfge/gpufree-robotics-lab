# GPUFree S4000 证据索引

## 环境与源码

- `artifacts/preflight-native.json`、`python-packages.json`：实际容器、配额、驱动、固件、编译器与依赖。
- CPU 实测型号：Intel Xeon Gold 6430；Pod 配额 30 CPU，物理基准最多使用 16 个线程。
- `artifacts/egl-probe.json`：MuJoCo 3.4.0 的实际渲染器为 Mesa llvmpipe，CPU 软件渲染。
- `source-archives/manifest.json`：三份官方原始归档、固定提交和 SHA256；`packaging/source-lock.json` 是依赖锁。
- `artifacts/build-vendor.log`、`final-bootstrap-atomic.log`、`built-libraries.sha256`、`patches.json`：构建、原子部署和局部补丁。

## G1 物理、真实训练与数值对照

- `artifacts/g1-native-smoke/result.json`：1 世界、256 物理步，含 CPU 对照与接触轨迹。
- `artifacts/g1-native-worlds8/result.json`：8 世界、128 步。
- `artifacts/g1-atomic-rebuild-check/result.json`：原子替换后的 8 世界复核。
- `artifacts/g1-final-device-check/result.json`：压力失败后，直接 G1 8 步复核仍通过。
- `artifacts/g1-native-seed42-r2/`：131072 次真实采样、32 环境、5120 Adam 步；参数、梯度和状态在 MUSA，CPU mj_step 审计为 0。仍会跌倒，没有学会行走。
- `artifacts/nonzero-control-summary.json` 与同名 NPZ：带扰动控制的数值差异，包含未通过的 G1 可选提前结束对照。

## 完整平衡训练与重复性

- `artifacts/pendulum-native-seed43-host-r2/`：从随机权重开始，131072 次采样，学习阶段 218.01 秒；10 个评估回合均达到 1000 步。
- 每轮目录保存参数、代码快照、TensorBoard、metrics.jsonl、policy.zip、视频及 NPZ 轨迹。
- `artifacts/delivery-verification.json`：保存权重与报告哈希匹配、6 个笔记本计算单元通过、64 个模型文件校验通过；61 个重叠训练记录的选定数值字段差异为 0。
- `Browser_Lab.executed.ipynb`、`artifacts/notebook-execution-final.log`：当前默认直接模式的整本笔记本执行证据。

## 基准与失败

- `artifacts/g1-throughput-recorded/result.json`：12 组已完成的五次测量，含数据来源，明确标记图压力未验收。
- `artifacts/g1-throughput/`、`g1-throughput.log`：原始 CPU、直接 MUSA、小规模图基准及最终状态文件。
- `artifacts/g1-throughput-r2` 至 `r5` 及同名日志：未通过的压力复测，包含代码快照与退出状态；没有给失败配置填入吞吐数字。
- `artifacts/vendor-tests-final.log`：779 项厂商 MUSA 测试，776 通过、2 项盒体边碰撞失败、1 项跳过；进程退出码 1。
- `docs/failures.md`：软件接口、构建操作失误、碰撞与图压力失败的完整说明。较早中断实验均有 interrupted.txt 或原始堆栈，不计为成功运行。

## 浏览器与交付边界

- `web/index.html`：GPUFree 参考看板，`python scripts/dashboard.py --reference` 重建主参考结果；默认命令展示最新训练。
- `artifacts/gpufree-musa-robotics-demo.mp4`、同名 `.srt`：25 秒真实实验演示及中文字幕。
- 同一看板与视频解码已通过 Chrome 验证；最终数据更新后的追加可视复核因电脑锁屏未完成。
- 独立 Web OS 实时三维交互、新镜像构建及新 Pod 冷启动尚未验收。当前已验证的是现有 GPUFree Pod 上的 Jupyter 训练、看板和评估视频。
