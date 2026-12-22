"""同一篇短稿生成可编辑正文和能离线播放的 HTML 预览。"""

import base64
import hashlib
import json
import os
import re
from html import escape, unescape
from pathlib import Path

import mistune
from build_final_article import build, IMAGE, IMAGES, SETUP, OUTPUT


class Renderer(mistune.HTMLRenderer):
    def paragraph(self, text):
        return f'<p style="margin:16px 0;line-height:2;font-size:16px;color:#333">{text}</p>\n'

    def heading(self, text, level, **attrs):
        if level != 2:
            raise ValueError("短稿只支持二级小标题")
        return f'<h2 style="font-size:20px;color:#133b46;margin:28px 0 14px">{text}</h2>\n'

    def image(self, text, url, title=None):
        if url not in IMAGES:
            raise ValueError("未知的教程图片")
        return (f'<img src="{url}" alt="{escape(text, quote=True)}" '
                'style="display:block;width:100%;height:auto;margin:18px 0">')

    def link(self, text, url, title=None):
        if url not in {
            "https://www.gpufree.cn/market/mthreads",
            "https://github.com/yfge/gpufree-robotics-lab/tree/v0.3.0/experiments/warp-musa-g1",
            "https://github.com/yfge/gpufree-robotics-lab/tree/v0.3.0/experiments/warp-musa-g1/gait",
            "https://github.com/yfge/gpufree-robotics-lab/releases/tag/v0.3.0",
            "https://github.com/yfge/gpufree-robotics-lab/releases/download/v0.3.0/mujoco-warp-musa-s4000-runtime-20261208.zip",
        }:
            raise ValueError("未知的外部链接")
        return f'<a style="color:#127c73;overflow-wrap:anywhere" href="{escape(url)}">{text}</a>'

    def codespan(self, text):
        return f'<code style="overflow-wrap:anywhere;color:#145b67;font-size:14px">{escape(text, quote=False)}</code>'

    def block_code(self, code, info=None):
        if info != "bash":
            raise ValueError("只支持终端示例")
        return ('<pre style="padding:14px;background:#eef5f6;color:#143b46;font-size:13px;'
                'line-height:1.65;white-space:pre;overflow-x:auto;border-radius:6px">'
                f'<code>{escape(code.rstrip(), quote=False)}</code></pre>\n')

    def block_html(self, html):
        raise ValueError("正文不支持原始 HTML")


def data_url(path, mime):
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


def main():
    source = build()
    heading, prose = source.split("\n", 1)
    title = escape(heading.removeprefix("# ").strip())
    body = mistune.create_markdown(renderer=Renderer(escape=True))(prose.strip())
    if body.count("<img ") != 2 or body.count("<pre ") != 1 or "<iframe" in body:
        raise ValueError("正文图片或训练命令缺失")
    count = len(re.sub(r"\s", "", unescape(re.sub("<[^>]*>", "", body))))
    if count > 1400:
        raise ValueError("请将可见正文（含命令）精简至 1400 个非空白字符以内")
    (OUTPUT / "gpufree-g1-warp-wechat-body.html").write_text(body, encoding="utf-8")
    poster = data_url(OUTPUT / IMAGE, "image/png")
    preview = body.replace(SETUP, data_url(OUTPUT / SETUP, "image/jpeg"))
    video = os.environ.get("GPUFREE_GAIT_VIDEO")
    report = {
        "characters": count,
        "article_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "offline_video": bool(video),
    }
    if video:
        path = Path(video)
        report["video_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        media = (f'<video controls playsinline preload="none" poster="{poster}" '
                 f'style="display:block;width:100%;height:auto" src="{data_url(path,"video/mp4")}"></video>')
        preview = re.sub(r'<p[^>]*><img src="' + re.escape(IMAGE) + r'" [^>]*></p>', lambda _: media, preview)
        if preview.count("<video ") != 1:
            raise ValueError("视频没有正确嵌入")
    else:
        preview = preview.replace(IMAGE, poster)
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>
<body style="margin:0;background:#edf3f4;font-family:system-ui,sans-serif">
<main style="max-width:700px;padding:28px 20px;margin:auto;background:white;box-sizing:border-box">
<h1 style="font-size:25px;line-height:1.45;color:#102b3d">{title}</h1>{preview}</main></body></html>"""
    (OUTPUT / "gpufree-g1-warp-tutorial-offline.html").write_text(page, encoding="utf-8")
    (OUTPUT / "article-validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
