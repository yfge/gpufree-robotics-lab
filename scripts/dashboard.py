"""Serve a self-contained GPUFree lab through the existing Jupyter files route."""
import argparse
import base64
import html
import json
import os
from urllib.parse import quote
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]

def read(path,default=None):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return default

def video(path):
    if not path.exists():return '<div class="pending">评估视频将在本轮训练完成后出现</div>'
    src='data:video/mp4;base64,'+base64.b64encode(path.read_bytes()).decode()
    return f'<video controls muted loop playsinline preload="metadata" src="{src}"></video>'

def chart(rows):
    pts=[(r['steps'],r['mean_episode_length']) for r in rows if r.get('mean_episode_length') is not None]
    if not pts:return '<div class="pending">正在采样，等待第一批训练指标</div>'
    xmax=max(x for x,y in pts);ymax=max(1000,max(y for x,y in pts))
    points=' '.join(f'{55+x/xmax*760:.2f},{215-y/ymax*180:.2f}' for x,y in pts)
    return f'<svg viewBox="0 0 850 250" aria-label="真实训练的回合长度曲线"><path d="M55 30V215H820" fill="none" stroke="#456075"/><text x="4" y="38">{ymax:.0f}</text><text x="25" y="220">0</text><text x="55" y="243">0</text><text x="660" y="243">{xmax:,} 次采样</text><polyline points="{points}" fill="none" stroke="#66edbb" stroke-width="3"/></svg>'

def panel(task,title,description,selection=None):
    paths=sorted(ROOT.glob(f'artifacts/{task}-native-*/progress.json'),key=lambda p:p.stat().st_mtime)
    if not paths:return f'<section><h2>{title}</h2><p>等待实验启动</p></section>'
    chosen=(selection or {}).get(task)
    run=ROOT/chosen if chosen else paths[-1].parent
    result=read(run/'result.json',{})
    progress=read(run/'progress.json',{})
    baseline=read(run/'baseline.json',{})
    rows=[]
    for line in (run/'metrics.jsonl').read_text().splitlines():
        try:rows.append(json.loads(line))
        except ValueError:pass
    def mean(values):return f'{sum(values)/len(values):.1f}' if values else '待评估'
    initial=mean(result.get('baseline_lengths',baseline.get('lengths',[])))
    trained=mean(result.get('trained_lengths',[]))
    status='已完成本轮训练' if result else '正在训练 · 15 秒更新'
    note='G1 训练路径已通；稳定行走尚未达标。' if task=='g1' else '固定种子评估，单回合上限 1,000 步。'
    return f'''<section><div class="section-head"><h2>{title}</h2><span class="badge">{status}</span></div><p>{description}</p><div class="stats"><div><label>真实训练采样</label><strong>{result.get('timesteps',progress.get('steps',0)):,}</strong></div><div><label>训练前平均回合长度</label><strong>{initial}</strong></div><div><label>训练后平均回合长度</label><strong>{trained}</strong></div></div>{chart(rows)}<p class="small">曲线为训练中最近回合的平均长度；评估卡片来自相同评估种子的 10 个回合。</p><div class="videos"><div><h3>训练前 · 随机权重</h3>{video(run/'before.mp4')}</div><div><h3>训练后 · 本次策略</h3>{video(run/'after.mp4')}</div></div><p class="notice">{note}</p><p class="small">记录：{html.escape(run.name)} · <a href="../{run.relative_to(ROOT)}/result.json" target="_blank">核对原始评估</a></p></section>'''

def build(selection=None):
    g1=panel('g1','宇树 G1 · 在国产 GPU 上开始学习','29 关节 G1 模型；原生 MUSA 接触物理、状态、控制与 PPO 策略均在 S4000 上运行。',selection)
    pendulum=panel('pendulum','先学会平衡 · 最小任务跑通完整训练','倒立摆从随机权重开始。视频从本次 GPU 物理轨迹渲染，训练权重和曲线均留存。',selection)
    page='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="15"><title>GPUFree · 国产 GPU 机器人实验室</title><style>
*{box-sizing:border-box}body{margin:0;background:#08121b;color:#e7f5f5;font:16px/1.65 system-ui,-apple-system,sans-serif}main{max-width:1230px;margin:auto;padding:30px 28px 50px}nav{display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid #203742;padding-bottom:20px}.brand{font-size:29px;letter-spacing:-.04em;font-weight:850;color:#68edbb}.brand span{font-size:14px;letter-spacing:.1em;margin-left:16px;color:#adc9ce}.status{font-size:13px;color:#9ebcc4}.hero{padding:38px 0 20px}.eyebrow{font-size:12px;letter-spacing:.2em;color:#68edbb}h1{font-size:44px;line-height:1.24;letter-spacing:-.025em;margin:15px 0 18px;max-width:930px}h1 em{color:#68edbb;font-style:normal}p{color:#a9c2cc;margin:10px 0 18px}.hero p{font-size:18px;max-width:900px}.hardware,.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:22px 0}.hardware>div{border:1px solid #23404c;border-radius:12px;background:#11232d;padding:19px 22px}.hardware strong{font-size:26px;color:#e5f7f4}.hardware label,.stats label{display:block;font-size:13px;color:#9ab9c5}.hardware small{display:block;color:#91acb8}.hardware .green{color:#68edbb}section{background:#10212d;border:1px solid #223f4b;border-radius:16px;padding:24px;margin:24px 0}.section-head{display:flex;justify-content:space-between;align-items:center;gap:16px}h2{font-size:24px;line-height:1.3;margin:0}.badge{font-size:12px;color:#86e9cb;background:#183e3e;border-radius:20px;padding:6px 13px;white-space:nowrap}.stats{border-top:1px solid #24404b;border-bottom:1px solid #24404b;padding:18px 0}.stats strong{display:block;font-size:30px;font-weight:750;color:#68edbb}.videos{display:grid;grid-template-columns:1fr 1fr;gap:20px}h3{font-size:14px;color:#b7d0d6}video{display:block;width:100%;border-radius:9px;background:#030b10;max-height:360px}.pending{padding:38px 20px;background:#0b1a23;color:#7f9fae;border-radius:8px;text-align:center}.notice{border-left:3px solid #edc578;padding:7px 14px;background:#262d2a;color:#e1d4b1;font-size:14px}.small{font-size:12px;color:#93acba}a{color:#87d7ec}svg{width:100%;max-height:290px}svg text{fill:#94b3be;font-size:12px}.action{display:inline-block;background:#68edbb;color:#08271f;text-decoration:none;padding:10px 20px;border-radius:7px;font-weight:750;margin-right:10px}footer{font-size:12px;color:#718f9c;margin-top:26px}@media(max-width:760px){main{padding:20px 14px}.hardware,.stats,.videos{grid-template-columns:1fr}h1{font-size:31px}.section-head{align-items:start;flex-direction:column}.brand span{display:none}section{padding:18px}}
</style></head><body><main><nav><div class="brand">GPUFree<span>算力自由 · ROBOTICS LAB</span></div><div class="status">MTT S4000 · 实机实验</div></nav><div class="hero"><div class="eyebrow">CREATE A POD. OPEN YOUR BROWSER. START LEARNING.</div><h1>在 <em>GPUFree</em> 浏览器里，<br>用国产 GPU 训练机器人。</h1><p>从随机权重到真实训练曲线。宇树 G1 原生 MUSA 接触仿真已跑通，最小平衡任务验证完整学习流程。</p><a class="action" target="_blank" href="__NOTEBOOK_URL__">打开训练笔记本</a><a target="_blank" href="../docs/article.html">阅读实机复现文章 →</a></div><div class="hardware"><div><label>物理仿真</label><strong class="green">S4000 / MUSA</strong><small>MuJoCo 3.4.0 原生接触物理</small></div><div><label>策略与反向传播</label><strong class="green">S4000 / MUSA</strong><small>PPO · torch_musa · 从零训练</small></div><div><label>浏览器画面</label><strong>CPU / Mesa</strong><small>复用 GPUFree 现有 Jupyter 入口</small></div></div>'''+g1+pendulum+'''<section><h2>每一次实验都有据可查</h2><p>源码锁定提交，保留构建日志、真实训练权重、物理状态轨迹、评估结果和失败记录。当前上游 779 项测试中 776 项通过、2 项盒体边碰撞失败、1 项跳过；G1 稳定行走仍需继续验证。</p><p><a href="../README.md" target="_blank">复现说明</a> · <a href="../docs/failures.md" target="_blank">失败与修复记录</a> · <a href="../packaging/source-lock.json" target="_blank">官方源码版本</a></p><p class="small">此页面展示真实实验记录。CPU 承担 Python 调度、NumPy 接口传输及画面渲染；GPU 承担原生物理、策略网络与反向传播。</p></section><footer>GPUFree / 算力自由 · 实验日期 2026-11-28 · 当前镜像封装与新 Pod 开箱验证尚未完成。</footer></main></body></html>'''
    notebook_url=os.getenv('GPUFREE_NOTEBOOK_URL')
    if not notebook_url:
        public=os.getenv('GPUFREE_BROWSER_PATH')
        if not public and ROOT.is_relative_to(Path('/root')):
            public=str(ROOT.relative_to('/root'))
        notebook_url='/lab/tree/'+quote(public+'/Browser_Lab.ipynb',safe='/') if public else '../Browser_Lab.ipynb'
    page=page.replace('__NOTEBOOK_URL__',html.escape(notebook_url,quote=True))
    dest=ROOT/'web/index.html';dest.parent.mkdir(exist_ok=True)
    temporary=dest.with_suffix('.tmp');temporary.write_text(page);temporary.replace(dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',type=int,default=0,help='Watch this many seconds; 0 builds once')
    p.add_argument('--reference',action='store_true',help='Show the completed reference runs')
    args=p.parse_args();end=time.monotonic()+args.watch
    selection=read(ROOT/'web/reference-runs.json',{}) if args.reference else None
    while True:
        build(selection)
        if time.monotonic()>=end:break
        time.sleep(15)
