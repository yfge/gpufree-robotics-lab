"""Build a GPUFree browser view from actual walking training/evaluation files."""
import argparse
import base64
import html
import json
from pathlib import Path
from urllib.parse import quote
import os
import tempfile

ROOT=Path(__file__).resolve().parents[1]

def build(run=None,reference=False,evaluation_run=None,initial_run=None):
    if reference and run is None:run=ROOT/'artifacts/g1-walking-finetune-seed123-r1'
    if run is None:
        paths=sorted(ROOT.glob('artifacts/g1-walking-*/arguments.json'),key=lambda p:p.stat().st_mtime)
        if not paths:return
        run=paths[-1].parent
    else:run=ROOT/run
    def read(name,default):
        try:return json.loads((run/name).read_text())
        except (OSError,ValueError):return default
    result=read('result.json',{});arguments=read('arguments.json',{})
    assessment=ROOT/evaluation_run if evaluation_run else run
    initial=ROOT/initial_run if initial_run else run
    if evaluation_run:
        assessed=json.loads((assessment/'result.json').read_text())
        assert assessed['saved_policy_state_sha256']==result['after_sha256']
        evaluation=json.loads((assessment/'reloaded-evaluation.json').read_text())
    else:evaluation=read('after-evaluation.json',[])
    rows=[]
    lineage=read('scratch-lineage-verification.json',{})
    training_runs=[ROOT/s['run'] for s in lineage.get('root_to_final',[])] or [run]
    for stage in training_runs:
      if (stage/'metrics.jsonl').exists():
        for line in (stage/'metrics.jsonl').read_text().splitlines():
            try:rows.append(json.loads(line))
            except ValueError:pass
    last=rows[-1] if rows else {}
    observed=[row for row in rows if row.get('mean_episode_length') is not None]
    points=' '.join(f'{40+row["steps"]/max(1,last.get("steps",1))*840:.1f},{220-row["mean_episode_length"]/500*190:.1f}' for row in observed)
    def video(label,directory):
        file=directory/f'{label}.mp4'
        if not file.exists():return '<p>评估轨迹渲染完成后显示视频。</p>'
        return '<video controls muted playsinline preload="metadata" src="data:video/mp4;base64,'+base64.b64encode(file.read_bytes()).decode()+'"></video>'
    cells=''.join(f'<tr><td>{r["environment"]}</td><td>{r["seconds"]:.2f}</td><td>{r["forward_distance_m"]:.2f}</td><td>{r["foot_alternations"]}</td><td>{"通过" if r["walking_10s_passed"] else "未通过"}</td></tr>' for r in evaluation)
    public=os.getenv('GPUFREE_BROWSER_PATH')
    if not public and ROOT.is_relative_to(Path('/root')):public=str(ROOT.relative_to('/root'))
    completed='训练与评估已完成' if result else '正在运行 · 15 秒更新'
    scratch=arguments.get('mode')=='scratch'
    notebook_file='G1_From_Scratch.ipynb' if scratch else 'G1_Walking.ipynb'
    notebook='/lab/tree/'+quote(public+'/'+notebook_file,safe='/') if public else '../'+notebook_file
    article='from-scratch.html' if scratch else 'g1-walking-10s.html'
    cpu_physics=arguments.get('physics','musa')=='cpu'
    mode='PPO 残差微调 · 官方预训练基策略冻结' if not scratch else '随机初始化 PPO · 未加载官方 actor'
    note='微调结果不计入从随机权重学会步态的最终验收。' if not scratch else '从随机权重开始，按本轮独立评估判断是否学会步态。'
    before_label='训练前 · 随机权重' if scratch else '微调前'
    if scratch and arguments.get('resume'):before_label='本轮训练前 · 自有检查点'
    after_label='训练后 · 本次策略' if scratch else '本次微调后'
    if initial_run:before_label='最初随机策略 · CPU 物理'
    if evaluation_run:after_label='保存权重重载 · 原生 MUSA 独立复测'
    gpu_work='原生物理、12 个腿部动作的策略网络与反向传播；其他关节保持固定目标。' if scratch else '原生物理、官方基策略推理与残差策略训练。'
    physics_card='CPU / MUSA / MUSA' if cpu_physics else 'MUSA / MUSA / MUSA'
    render_note='CPU MuJoCo 采样轨迹由 CPU Mesa 渲染。' if cpu_physics else 'GPU 物理轨迹由 CPU Mesa 渲染；视频不新增动力学积分。'
    if cpu_physics:gpu_work='策略网络推理与反向传播。CPU 承担 MuJoCo 物理采样，原生 MUSA 验收需单独运行。'
    if evaluation_run:render_note='右侧为独立原生 MUSA 物理的实际轨迹，CPU Mesa 仅负责成像。前置 CPU 物理课程与本轮原生 MUSA 训练分别留存，全部策略更新均在 S4000 / MUSA。'
    text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="15"><title>GPUFree · G1 十秒行走实验</title><style>
body{{margin:0;background:#08141e;color:#ecf7f5;font:16px/1.7 system-ui,sans-serif}}main{{max-width:1120px;margin:auto;padding:28px}}.brand{{font-size:34px;font-weight:850;color:#67edb7}}h1{{font-size:38px;margin:20px 0}}h2{{font-size:24px}}p{{color:#adc7d0}}section{{background:#102530;padding:24px;margin:22px 0;border:1px solid #28424b;border-radius:12px}}.stats{{display:flex;gap:35px;flex-wrap:wrap}}strong{{color:#67edb7;font-size:28px}}a{{color:#78dcc6}}.videos{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}video{{width:100%;background:#02080b}}svg{{width:100%;max-height:260px}}table{{width:100%;border-collapse:collapse}}td,th{{border-bottom:1px solid #34515d;text-align:left;padding:8px}}.notice{{border-left:3px solid #e8c176;padding-left:15px;color:#e8d7b5}}@media(max-width:700px){{.videos{{grid-template-columns:1fr}}h1{{font-size:29px}}main{{padding:16px}}}}</style><main>
<div class="brand">GPUFree <span style="font-size:15px;color:#a8c5ce">算力自由 · ROBOTICS LAB</span></div>
<h1>G1 × MTT S4000：连续十秒行走实验</h1><p>{html.escape(completed)} · {html.escape(run.name)}</p>
<p class="notice">{html.escape(mode)}。{note}训练前后分别独立评估，完整代码、权重与轨迹均保留。</p>
<p><a target="_blank" href="{html.escape(notebook)}">打开 GPUFree 行走训练笔记本</a> · <a href="../docs/{article}">技术记录</a> · <a href="{'walking.html' if reference else 'walking-reference.html'}">{'本轮实时训练' if reference else '已验收十秒微调'}</a></p>
<section class="stats"><div>真实训练采样<br><strong>{result.get('timesteps',last.get('steps',0)):,}</strong></div><div>{'原生 MUSA 独立验收' if evaluation_run else ('CPU 训练内评估' if cpu_physics else '十秒行走评估通过')}<br><strong>{sum(r['walking_10s_passed'] for r in evaluation)} / {len(evaluation) if evaluation else '待评估'}</strong></div><div>本轮物理 / 策略 / 梯度<br><strong>{physics_card}</strong></div></section>
<section><h2>真实训练曲线</h2><p>纵轴：最近回合平均步数，500 步为 10 秒；横轴：训练采样。尚无完整回合的批次不画为零。</p><svg viewBox="0 0 920 250"><path d="M40 25V220H900" stroke="#7499a7" fill="none"/><polyline points="{points}" stroke="#67edb7" stroke-width="3" fill="none"/><text x="3" y="28" fill="#a8c5ce">500</text><text x="40" y="245" fill="#a8c5ce">0</text><text x="750" y="245" fill="#a8c5ce">{last.get('steps',0):,}</text></svg></section>
<section><h2>真实评估轨迹 · 25 fps / 1 倍速</h2><div class="videos"><div><h3>{before_label}</h3>{video('before',initial)}</div><div><h3>{after_label}</h3>{video('reloaded' if evaluation_run else 'after',assessment)}</div></div><p>{render_note}</p></section>
<section><h2>逐回合验收</h2><p>10 秒未跌倒、前进至少 1 米、双脚至少 6 次交替抬升。仅验证固定平面和指定命令范围。</p><table><tr><th>环境</th><th>秒</th><th>前进 / 米</th><th>双脚交替</th><th>结果</th></tr>{cells}</table></section>
<p>CPU：调度、NumPy 接口、视频渲染。MUSA：{gpu_work}上游后端仍有已记录的碰撞测试失败，镜像冷启动尚未验收。</p></main></html>'''
    if reference or evaluation_run or (run/'render-complete.txt').exists():text=text.replace('<meta http-equiv="refresh" content="15">','')
    dest=ROOT/('web/walking-reference.html' if reference else 'web/walking.html');dest.parent.mkdir(parents=True,exist_ok=True)
    for target in (dest,ROOT/'web'/f'{run.name}.html'):
        with tempfile.NamedTemporaryFile(mode='w',dir=target.parent,prefix=target.name+'.',suffix='.tmp',delete=False) as f:
            f.write(text);temporary=Path(f.name)
        temporary.replace(target)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run');p.add_argument('--reference',action='store_true')
    p.add_argument('--evaluation');p.add_argument('--initial');args=p.parse_args()
    build(args.run,args.reference,args.evaluation,args.initial)
