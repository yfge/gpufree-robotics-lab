# GPUFree Web OS 镜像封装与未验收项

当前已验收：现有GPUFree S4000 Pod的新后端安装、真实PPO训练、保存权重独立验收、浏览器视频播放。未验收：完整镜像构建、全新Pod从零重跑、重启恢复及一键创建体验。

1. 基础环境沿用GPUFree `vLLM MUSA / 261118`，发布镜像前记录实际registry引用和sha256 digest。控制台名称不等于不可变digest。不要安装CUDA版Torch覆盖厂商Torch/MUSA；驱动、固件由宿主机维护。
2. 继承原Web OS/Jupyter入口、用户与监听方式，只向`/opt/gpufree-robotics-lab`添加源码与隔离虚拟环境。不要替换基础镜像CMD/ENTRYPOINT，不把SSH密码、token、Notebook cookie、训练数据盘或本机凭据复制进镜像。
3. 按`BACKEND-REPRODUCE.txt`构建固定提交；保留LLVM、optimizer及模型哈希。安装依赖清单是版本证据，包含本地wheel路径的`requirements-resolved.txt`不是通用pip输入。
4. 编辑安装包包含绝对路径，现有数据盘`.venv`不能直接拷贝到另一路径当成可迁移镜像。应在最终镜像路径重新安装并运行kernel、contact、G1 graph、Torch共享状态/梯度检查。
5. 训练输出写到数据盘新目录；启动页提供“设备检查”“随机权重最小训练”“完整课程”“独立评估”“结果回放”五个清楚命名的入口。回放Release权重必须显示来源，不计为用户自己的训练。
6. 先在隔离测试Pod验证Jupyter入口、128世界短训练、1024世界吞吐、最终权重20回合独立评估及每段视频播放；再完整从随机权重重跑课程。任一步失败保留日志，不标记镜像为开箱即用。
7. 最后再验证停止/重启后数据保留与复用、按量费用和镜像拉取时间。当前没有为此新购或关闭Pod，也没有改生产集群。

这是一份封装方案，不是已经构建并验收的镜像交付。本文不提供虚构的镜像地址。
