# 离线发布素材生成

这些脚本记录本次发布的逐轮摘要、实际原片合集、Matplotlib证据图、教程Markdown与内联样式HTML。视频没有生成式补帧、轨迹重积分或跌倒补时。

解压完整实验包到一个新的 `full/` 目录，设置显式输出根（避免覆盖已有素材）：

```bash
export GPUFREE_EXPORT_ROOT=/你的新目录
export GPUFREE_REPOSITORY_ROOT=/你的源码仓库
export GPUFREE_FONT_PATH=/本机可用的中文字体文件
python build_final_media.py
python build_final_figures.py
python build_final_article.py
python render_final_article.py
```

输出根应包含 `full/`，脚本向相邻 `final-release-assets/` 写入。视频依赖ffmpeg/ffprobe；图表使用Matplotlib3.10.0及Pillow，字体必须真实可用；HTML使用Mistune3。生成文章会更新指定仓库中的教程和两张图，原始实验 `full/` 保持不变。

训练入口与依赖见上级README.md；离线发布脚本不属于GPU训练吞吐。新路径参数经过语法检查；原始固定路径版本已实际生成并逐项验证本次素材，源码也保留在实验工作记录中。
