# 公众号短稿和离线预览

[短稿](../../../docs/wechat-warp-g1.md) 是正文来源。修改 Markdown 后在本目录运行下列命令。需要 Python 3.10 以上和 Mistune 3。

```bash
export GPUFREE_EXPORT_ROOT="$(mktemp -d)"
# 本地有 R20 对比视频时可设置此项，缺省只显示实测图片。
export GPUFREE_GAIT_VIDEO=/root/gpufree-data/g1-lab/gait/delivery/G1-compare.mp4
python render_final_article.py
```

输出在 `$GPUFREE_EXPORT_ROOT/final-release-assets/`。四节短稿依次介绍选卡、环境和试训、步态对比、源码和工具。编辑用 HTML 不含标题，可见正文连同命令最多 1400 个非空白字符。写入公众号前要把两张图的相对路径换成微信正文素材链接。离线 HTML 内嵌选卡截图，有视频时用第 7 秒对比图作为视频封面。单独执行 `build_final_article.py` 只导出 Markdown 和配图。

导出不会回写原稿、附加旧后端播放器或修改公众号。原版 14 轮的媒体和图表脚本仍可用于历史实验数据，详见 [训练记录](../ROUNDS.md)。
