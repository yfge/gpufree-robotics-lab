from pathlib import Path
from html import escape, unescape
from html.parser import HTMLParser
import ast, base64, hashlib, json, re, subprocess
import mistune
from paths import workspace as base, export_root, repository
repo=repository
assets=export_root/'final-release-assets'
source=(repo/'docs/wechat-warp-g1.md').read_text()
codes=[]
P='margin:14px 0;font-size:16px;line-height:1.85;color:#263b44;letter-spacing:.2px;overflow-wrap:break-word;'
def data(p,mime):return 'data:'+mime+';base64,'+base64.b64encode(p.read_bytes()).decode()
class Renderer(mistune.HTMLRenderer):
    def paragraph(self,text):
        if re.fullmatch(r'https?://[^\s<>]+',text):
            return '<p style="margin:5px 0 15px;font-size:12px;line-height:1.6;word-break:break-all;color:#526d72;">'+text+'</p>\n'
        result='<p style="'+P+'">'+text+'</p>\n'
        if text.startswith('<strong') and '先看视频 A：' in unescape(re.sub('<[^>]+>','',text)):
            result+='<!--VIDEO_A-->\n'
        if text.startswith('<strong') and '视频 B：初始随机策略' in unescape(re.sub('<[^>]+>','',text)):
            result+='<!--VIDEO_B-->\n'
        return result
    def heading(self,text,level,**attrs):
        return f'<h{level} style="font-size:{26 if level==1 else 21 if level==2 else 18}px;line-height:1.5;color:#087f72;margin:30px 0 16px;">'+text+f'</h{level}>\n'
    def block_code(self,code,info=None):
        code=code.rstrip('\n');codes.append({'language':info or 'text','text':code})
        body='<br/>'.join(escape(line,quote=False) for line in code.split('\n'))
        return '<section style="margin:16px 0;"><p style="margin:0;padding:5px 10px;font-size:12px;background:#e6eff0;color:#49606c;">'+escape(info or '代码')+'</p><pre style="margin:0;padding:12px;box-sizing:border-box;max-width:100%;background:#f3f7f8;white-space:pre-wrap;word-break:break-all;overflow-wrap:anywhere;"><code style="font:12px/1.8 Menlo,Consolas,monospace;white-space:pre-wrap;word-break:break-all;overflow-wrap:anywhere;">'+body+'</code></pre></section>\n'
    def codespan(self,text):return '<code style="font: .86em Menlo,Consolas,monospace;color:#176b5b;word-break:break-all;">'+escape(text)+'</code>'
    def image(self,text,url,title=None):
        assert url.startswith('assets/') and '..' not in url
        p=repo/'docs'/url;assert p.is_file(),p
        return '<img alt="'+escape(text,quote=True)+'" src="'+url+'" style="display:block;max-width:100%;width:100%;height:auto;margin:18px 0;">'
    def link(self,text,url,title=None):return '<a style="color:#087f72;word-break:break-all;" href="'+escape(url,quote=True)+'">'+text+'</a>'
    def strong(self,text):return '<strong style="font-weight:700;color:#123e43;">'+text+'</strong>'
    def block_html(self,html):raise AssertionError('Unexpected raw HTML')
body='<section style="max-width:100%;box-sizing:border-box;font-family:-apple-system,BlinkMacSystemFont,Arial,sans-serif;">'+mistune.create_markdown(renderer=Renderer(escape=False))(source)+'</section>'
assert body.count('<!--VIDEO_A-->')==body.count('<!--VIDEO_B-->')==1
assert len(re.findall('视频 \\d{2}：',source))==14
assert len(body)<100000
for c in codes:
    if c['language']=='bash':
        result=subprocess.run(['bash','-n'],input=c['text'],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        for script in re.findall("<<'PYCODE'\n(.*?)\nPYCODE",c['text'],re.S):ast.parse(script)
    if c['language']=='json':json.loads(c['text'])
class Parser(HTMLParser):
    def __init__(self):super().__init__();self.stack=[]
    def handle_starttag(self,t,a):
        assert not(t=='p' and 'p' in self.stack),'nested p'
        if t not in ['img','br','hr','meta']:self.stack.append(t)
    def handle_endtag(self,t):
        if t in ['br','img','hr','meta']:return
        assert self.stack and self.stack.pop()==t,t
parser=Parser();parser.feed(body);assert not parser.stack

# Existing native player identifiers are preserved as an explicitly historical appendix.
old=(Path(__file__).resolve().parent/'historical-players.html').read_text()
players=re.findall(r'<iframe\b.*?</iframe>',old,re.S);assert len(players)==2
draft=body.replace('<!--VIDEO_A-->','<!--待上传并插入新视频A：gpufree-g1-warp-independent-10s.mp4-->').replace('<!--VIDEO_B-->','<!--待上传并插入新视频B：gpufree-g1-warp-all-14-rounds.mp4-->')
draft+='<h2 style="font-size:21px;color:#087f72;">旧后端历史视频存档</h2><p style="'+P+'">下列两段保留原草稿播放器，均属于旧后端及其CPU课程，不是本篇新版全GPU物理训练的结果。</p>'+''.join(players)
(assets/'gpufree-g1-warp-wechat-body.html').write_text(draft)

preview=body
for label,name in [('A','gpufree-g1-warp-independent-10s.mp4'),('B','gpufree-g1-warp-all-14-rounds.mp4')]:
    preview=preview.replace('<!--VIDEO_'+label+'-->','<video controls playsinline preload="metadata" style="display:block;width:100%;height:auto;" src="'+data(assets/name,'video/mp4')+'"></video>')
for url in set(re.findall(r'<img\b[^>]*src="([^"]+)"',preview)):
    p=repo/'docs'/url
    preview=preview.replace('src="'+url+'"','src="'+data(p,'image/png' if p.suffix=='.png' else 'image/jpeg')+'"')
preview='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GPUFree S4000 · G1十四轮训练教程</title><body style="margin:0;background:#f2f5f5;"><main style="max-width:740px;padding:24px 16px;margin:auto;background:white;box-sizing:border-box;">'+preview+'</main></body></html>'
(assets/'gpufree-g1-warp-tutorial-offline.html').write_text(preview)
report=dict(rounds=14,images=len(re.findall(r'<img\b',body)),code_blocks=len(codes),html_characters=len(body),
            readable_characters=len(unescape(re.sub('<[^>]+>','',body))),
            bash_syntax='passed',embedded_python_syntax='passed',html_nesting='passed',
            explicit_code_breaks=True,soft_wrapping=True,new_videos_pending_upload=2,
            historical_native_players_preserved=2,submitted_to_wechat=False,
            wechat_blocker='Latest local-direct API response40164; original draft not modified',
            body_sha256=hashlib.sha256(draft.encode()).hexdigest())
(assets/'article-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False))
