# GPUFree G1 公众号发布素材说明

推荐标题：在 GPUFree，用国产 GPU 让宇树 G1 从零学会行走

摘要：从租用 S4000、选择 MUSA 镜像开始，在 GPUFree 浏览器中完成 G1 仿真、从随机权重训练和十秒行走验收。18 轮调整思路、结果视频及完整源码全部公开。

## 文件怎么用

- `gpufree-g1-wechat-editor.html`：公众号排版稿，正文使用行内样式，不附长篇源码全文。
- `gpufree-g1-wechat-preview.html`：离线参考版，内置 18 段逐轮视频、最终演示、18 轮合集、全部截图与 62 个项目源码文件；断网也可阅读和播放。
- `gpufree-g1-wechat.md`：可编辑正文。
- `gpufree-wechat-assets/`：实际控制台截图、逐轮视频封面及曲线。
- `videos/`：发布素材包中的 18 个原片、最终演示与逐轮合集。
- `gpufree-g1-all-18-rounds.json`：逐轮合集时间点、后端与来源哈希。

## 公众号后台操作

1. 在浏览器打开排版稿，复制正文到公众号编辑器；检查代码换行和表格宽度。
2. 按文中位置上传本素材包图片；本地 HTML 或 GitHub 图片链接不会自动证明图片已进入微信素材库。
3. 开头插入 `gpufree-g1-from-scratch-10s-demo.mp4`；步骤 05 的复盘开头插入 `gpufree-g1-all-18-rounds.mp4`。合集包含全部 18 轮，正文每轮标有对应时间点。
4. 两处绿色“编辑时替换”标记需删除并替换为公众号原生视频；普通 HTML 视频标签不能直接当作微信已上传的视频素材。
5. 如当前账号后台支持相应排版，也可按正文编号用 `videos/g1-round-*.mp4` 分别插入各轮；单条原片和合集都来自同一份已核对轨迹，不替换轮次。
6. 在“阅读原文”设置项目地址 `https://github.com/yfge/gpufree-robotics-lab`，确保读者可找到完整源码与 Releases；正文下载入口也予以保留。
7. 手机预览，逐一检查 7 张流程截图、曲线、最终十秒视频与 18 轮合集；确认发布时已删除全部编辑标记。

素材没有写入微信草稿箱，也没有群发。本文没有承诺任意镜像、随机种子或地形都能复现同一成功率。

素材中的截图已裁切掉账号、实例标识和访问地址，未放入登录密码或 SSH 路由。

## 参考源码

完整源码下载：https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.1.1/gpufree-robotics-lab-v0.1.1-source.tar.gz
逐文件完整源码：https://github.com/yfge/gpufree-robotics-lab/blob/v0.1.1/docs/full-source.md
权重及原始结果：https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.1.0
