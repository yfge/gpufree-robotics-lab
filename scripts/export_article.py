#!/usr/bin/env python3
"""Export the article with embedded local figures for offline reading."""
import base64
import argparse
import mimetypes
from pathlib import Path
import re
import mistune

root = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--input',default='docs/article.md');p.add_argument('--output');args=p.parse_args()
source=(root/args.input).resolve();destination=(root/args.output).resolve() if args.output else source.with_suffix('.html')
assert source.is_relative_to(root) and destination.is_relative_to(root)
markdown = source.read_text()
def embed(match):
    caption, relative = match.groups()
    path = (source.parent / relative).resolve()
    assert path.is_relative_to(root)
    encoded = base64.b64encode(path.read_bytes()).decode()
    return f"![{caption}](data:{mimetypes.guess_type(path.name)[0] or 'image/png'};base64,{encoded})"
markdown = re.sub(r"!\[([^]]*)\]\(([^)]+)\)", embed, markdown)
render = mistune.create_markdown(plugins=["table"])
body = render(markdown)
page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GPUFree 浏览器机器人实验</title><style>body{margin:0;background:#f4f7fa;color:#172a3b;font:17px/1.85 system-ui,sans-serif}main{max-width:940px;margin:auto;background:white;padding:36px 42px}header{color:#087f8c;font-weight:800;font-size:26px}h1{line-height:1.35;font-size:35px}h2{font-size:25px;margin-top:42px;color:#0f5362}a{color:#076b99}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:15px;display:block;overflow:auto}td,th{padding:10px 12px;border:1px solid #dce4ec;text-align:left}th{background:#edf4f7}pre{overflow:auto;padding:18px;background:#0e2031;color:#deedf9;border-radius:8px;font-size:14px;line-height:1.55}code{font-family:ui-monospace,monospace;font-size:.88em}@media(max-width:650px){main{padding:22px 16px}h1{font-size:28px}}</style></head><body><main><header>GPUFree 算力自由 · Robotics Lab</header>'''+body+'''</main></body></html>'''
destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(page)
print("Exported self-contained article HTML:",destination.name)
