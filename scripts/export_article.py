#!/usr/bin/env python3
"""Export the article with embedded local figures for offline reading."""
import base64
import argparse
import mimetypes
import hashlib
import html
import json
from pathlib import Path
import re
import mistune

root = Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--input',default='docs/article.md');p.add_argument('--output')
p.add_argument('--videos-manifest',help='Turn all linked round posters into video players using this manifest')
p.add_argument('--embed-videos',action='store_true',help='Embed checked local MP4 bytes instead of streaming the release URLs')
p.add_argument('--include-source',action='store_true',help='Append every checksummed project source file in expandable sections')
args=p.parse_args()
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
if args.videos_manifest:
    manifest=json.loads((root/args.videos_manifest).read_text())
    for item in manifest['videos']:
        path=(root/item['video_path']).resolve();poster=(root/item['poster_path']).resolve()
        assert path.is_relative_to(root) and poster.is_relative_to(root)
        video=item['download_url']
        if args.embed_videos:
            blob=path.read_bytes();assert hashlib.sha256(blob).hexdigest()==item['video_sha256']
            video='data:video/mp4;base64,'+base64.b64encode(blob).decode()
        thumb='data:image/jpeg;base64,'+base64.b64encode(poster.read_bytes()).decode()
        url=html.escape(item['download_url'],quote=True)
        pattern=r'<a href="'+re.escape(url)+r'"><img [^>]+></a>'
        widget=('<figure><video controls playsinline preload="metadata" poster="'+thumb+'" src="'+html.escape(video,quote=True)+'"></video>'
                '<figcaption>'+html.escape(item['caption'])+' · <a href="'+url+'">单独下载本轮视频</a></figcaption></figure>')
        body,count=re.subn(pattern,lambda match:widget,body)
        assert count==1,('Article must link every manifest video exactly once',item['id'],count)
if args.include_source:
    catalog=json.loads((root/'docs/source-catalog.json').read_text())
    body+='<h2 id="source-files">源码全文 · 按文件展开</h2><p>下列文件逐一核对 SHA256；固定第三方原生实现及模型见文末的完整源码下载包。</p>'
    for item in catalog['files']:
        path=(root/item['path']).resolve();assert path.is_relative_to(root)
        blob=path.read_bytes();assert hashlib.sha256(blob).hexdigest()==item['sha256'],('Source differs from catalog',item['path'])
        body+='<details><summary>'+html.escape(item['path'])+'</summary><p>SHA256：<code>'+item['sha256']+'</code></p><pre><code>'+html.escape(blob.decode())+'</code></pre></details>'
page = '''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GPUFree 浏览器机器人实验</title><style>body{margin:0;background:#f4f7fa;color:#172a3b;font:17px/1.85 system-ui,sans-serif}main{max-width:940px;margin:auto;background:white;padding:36px 42px}header{color:#087f8c;font-weight:800;font-size:26px}h1{line-height:1.35;font-size:35px}h2{font-size:25px;margin-top:42px;color:#0f5362}a{color:#076b99}img{max-width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:15px;display:block;overflow:auto}td,th{padding:10px 12px;border:1px solid #dce4ec;text-align:left}th{background:#edf4f7}pre{overflow:auto;padding:18px;background:#0e2031;color:#deedf9;border-radius:8px;font-size:14px;line-height:1.55}code{font-family:ui-monospace,monospace;font-size:.88em}@media(max-width:650px){main{padding:22px 16px}h1{font-size:28px}}</style></head><body><main><header>GPUFree 算力自由 · Robotics Lab</header>'''+body+'''</main></body></html>'''
page=page.replace('</style>','video{width:100%;height:auto;background:#08141e}figure{margin:24px 0}figcaption{font-size:14px;color:#536878}figcaption,p{overflow-wrap:anywhere}details{margin:14px 0;border:1px solid #dce4ec;padding:12px;border-radius:8px}summary{cursor:pointer;font-weight:650;overflow-wrap:anywhere}</style>')
destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(page)
print("Exported self-contained article HTML:",destination.name)
