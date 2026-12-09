"""GPUFree report: actual learning curves, immutable evaluations and inline videos."""
from pathlib import Path
import argparse
import base64
import html
import json
import os
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
parser.add_argument('--watch', action='store_true')
args = parser.parse_args()
root = args.root.resolve()


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def chart(rows, key, low, high, title, color, threshold=None):
    points = [(x['steps_this_round'], x[key]) for x in rows if x.get(key) is not None]
    if len(points) < 2:
        return ''
    low = min(low, min(y for _, y in points))
    high = max(high, max(y for _, y in points))
    first, last = points[0][0], points[-1][0]
    def yaxis(y):
        return 140 - (y-low)/(high-low)*120
    poly = ' '.join(f'{50+(x-first)/(last-first)*540:.1f},{yaxis(y):.1f}' for x, y in points)
    guide = ''
    if threshold is not None:
        guide = f'<path d="M50 {yaxis(threshold):.1f}H590" stroke="#8b9ca6" stroke-dasharray="5 5"/>'
    return (f'<figure><figcaption>{title} · Y轴 {low:.1f}～{high:.1f}</figcaption>'
            f'<svg viewBox="0 0 620 165" role="img" aria-label="{title}">'
            f'{guide}<polyline fill="none" stroke="{color}" stroke-width="3" points="{poly}"/>'
            f'<text x="50" y="160">{first:,}</text><text x="440" y="160">{last:,} 次交互</text></svg></figure>')


cards = []
for run in sorted(root.glob('r*'), reverse=True):
    if not run.is_dir() or not (run/'arguments.json').exists():
        continue
    config = read(run/'arguments.json')
    progress = read(run/'progress.json')
    result = read(run/'result.json')
    device = read(run/'device.json')
    launch = read(root/(run.name+'-launch.json'))
    exitcode = read(root/(run.name+'-exit.json')).get('exit_code')
    if result.get('check'):
        status = '功能检查完成'
    elif result.get('evaluation_only'):
        status = '独立评估完成'
    elif result.get('complete'):
        status = '训练完成'
    elif (run/'interruption.json').exists() or exitcode is not None:
        status = '已中断，检查点和日志保留'
    else:
        status = '执行中'
    values = []
    if (run/'metrics.jsonl').exists():
        for line in (run/'metrics.jsonl').read_text().splitlines():
            try:
                values.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    plots = chart(values, 'episode_length_mean', 0, 500, '采样回合长度（步）', '#45d7b0', 500)
    plots += chart(values, 'episode_distance_mean', -1, 1.5, '采样回合前进距离（米）', '#f8c66b', 1)
    plots += chart(values, 'episode_alternations_mean', 0, 20, '采样回合脚步交替次数', '#91afff', 6)
    videos = ''
    for label in ['before', 'after', 'reloaded']:
        gpu = run/f'{label}-musa.mp4'
        video = gpu if gpu.exists() else run/f'{label}.mp4'
        if not video.exists():
            continue
        rendering = 'Warp-MUSA GPU渲染，CPU视频编码' if video == gpu else 'CPU渲染已记录的GPU物理状态'
        encoded = base64.b64encode(video.read_bytes()).decode('ascii')
        videos += (f'<details><summary>{label} · 固定环境0完整首回合 · 原速</summary>'
                   f'<p class="muted">{rendering}；没有重新进行动力学积分。</p>'
                   f'<video controls preload="metadata" src="data:video/mp4;base64,{encoded}"></video></details>')
    state_device = html.escape(str(device.get('state_device', '—')))
    gradients = html.escape(', '.join(progress.get('gradient_devices', result.get('gradient_devices', []))) or '—')
    metrics = [
        ('本轮环境交互', progress.get('steps_this_round', result.get('steps_this_round', '—'))),
        ('本轮Adam更新', progress.get('optimizer_updates', result.get('optimizer_updates_this_round', '—'))),
        ('确定性行走验收', f'{result.get("walking_10s_episodes_passed", "—")} / 10'),
        ('CPU mj_step调用', progress.get('cpu_mj_step_calls', result.get('cpu_mj_step_calls', '—'))),
        ('物理GPU编号', launch.get('physical_gpu', '—')),
        ('物理状态设备', state_device), ('梯度设备', gradients),
        ('采样存活均值', f'{(progress.get("episode_length_mean") or 0)*.02:.2f} s'),
    ]
    stats = ''.join(f'<div><dt>{k}</dt><dd>{v}</dd></div>' for k, v in metrics)
    evidence = html.escape(json.dumps({'arguments': config, 'device': device, 'progress': progress,
                                       'result': result}, indent=2, ensure_ascii=False))
    cards.append(f'<article><header><h2>{html.escape(run.name)}</h2><span>{status}</span></header>'
                 f'<p>{html.escape(config.get("note", ""))}</p><dl>{stats}</dl>{plots}'
                 '<p class="muted">采样曲线包含随机探索。站满10秒、平均回报或交替次数都不能单独证明确定性策略学会行走。</p>'
                 f'{videos}<details><summary>完整参数、设备、进度和评估JSON</summary><pre>{evidence}</pre></details></article>')

body = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><meta http-equiv="refresh" content="60"><title>GPUFree · G1 Warp-MUSA训练实验</title>
<style>body{margin:0;background:#09191f;color:#e8f4f4;font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}main{max-width:1040px;margin:auto;padding:36px 24px}.brand{color:#45d7b0;font-weight:800;letter-spacing:2px}h1{font-size:36px;line-height:1.25}article{margin:24px 0;padding:24px;border:1px solid #284650;border-radius:18px;background:#10262d}header{display:flex;justify-content:space-between;align-items:center;gap:16px}h2{font-size:21px;overflow-wrap:anywhere}header span{color:#45d7b0}dl{display:grid;grid-template-columns:repeat(4,1fr);gap:16px}dt,.muted,figcaption{color:#9db5bd;font-size:13px}dd{margin:4px 0;font-size:21px;overflow-wrap:anywhere}figure{margin:14px 0}svg{display:block;width:100%;height:160px}svg text{fill:#9db5bd;font-size:11px}video{width:100%;max-height:540px;border-radius:10px}a,summary{color:#45d7b0}details{margin:14px 0}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.6 monospace}@media(max-width:650px){dl{grid-template-columns:1fr 1fr}header{display:block}h1{font-size:28px}}</style><main><div class="brand">GPUFree ROBOTICS LAB</div><h1>让G1从随机权重学习行走</h1><p>MTT S4000 · 新版Warp-MUSA物理 · MUSA策略推理、反传与Adam更新</p><p>验收：独立加载权重，10个回合均连续10秒不倒、前进至少1米且脚步交替至少6次。当前研究进度和失败结果如实保留。</p><p class="muted">CPU负责初始化、调度、日志和视频编码；S4000负责训练物理和策略更新。视频来自记录状态，具体渲染设备逐片标注。页面每分钟刷新。</p>''' + ''.join(cards) + '</main></html>'
tmp = root/f'.index-{os.getpid()}.tmp'
tmp.write_text(body)
tmp.replace(root/'index.html')
print(json.dumps({'runs': len(cards), 'dashboard': str(root/'index.html'), 'bytes': len(body.encode())}))
if args.watch:
    while not (root/'stop-dashboard.txt').exists():
        time.sleep(30)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), '--root', str(root)], check=True)
