"""Plot verified scratch learning history and independently integrated states."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--training',required=True);p.add_argument('--evaluation',required=True)
    p.add_argument('--out',required=True);a=p.parse_args()
    training=ROOT/a.training;evaluation=ROOT/a.evaluation;out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    proof=json.loads((evaluation/'independent-verification.json').read_text())
    assert proof['from_random_weights_walking_achieved'] and proof['episodes_passed']==10
    lineage=json.loads((training/'scratch-lineage-verification.json').read_text())
    trace=np.load(evaluation/'reloaded-all-trajectories.npz');q=trace['qpos'];feet=trace['foot_positions']
    time=(np.arange(len(q))+1)*float(trace['control_dt'])
    plt.style.use('dark_background');fig,axes=plt.subplots(2,2,figsize=(12,8),dpi=160)
    colors=['#67edb7','#e8c176','#87bfff','#ec9eae','#bdb1ed']
    table=[];metrics_csv=[]
    for i,stage in enumerate(lineage['root_to_final']):
        run=ROOT/stage['run'];args=json.loads((run/'arguments.json').read_text());result=json.loads((run/'result.json').read_text())
        rows=[json.loads(x) for x in (run/'metrics.jsonl').read_text().splitlines()]
        observed=[r for r in rows if r['mean_episode_length'] is not None]
        axes[0,0].plot([r['steps']/1e6 for r in observed],[r['mean_episode_length'] for r in observed],
                       label=f"Stage {i+1}: {args['physics']} physics",color=colors[i%len(colors)],lw=1.4)
        table.append({'run':stage['run'],'recipe':args['recipe'],'seed':args['seed'],'physics':args['physics'],
                      'transitions':result['training_transitions_this_run'],'learning_wall_seconds':result['wall_seconds_training'],
                      'cumulative_transitions':result['timesteps'],'adam_cumulative_steps':result['adam_step_counters']})
        for r in rows:metrics_csv.append([stage['run'],r['steps'],r['mean_episode_length'],r['mean_episode_return']])
    axes[0,0].set(title='Actual PPO rollout lengths, with each curriculum stage',xlabel='Cumulative transitions (millions)',ylabel='Mean episode steps',ylim=(0,510))
    axes[0,0].axhline(500,color='#acbbc8',ls='--',lw=.7);axes[0,0].legend(fontsize=7)
    for i in range(10):axes[0,1].plot(time,q[:,i,0],lw=1,alpha=.65,color=colors[i%len(colors)])
    axes[0,1].set(title='New native MUSA process: 10 forward trajectories',ylabel='Forward position (m)')
    for side,color,label in [(0,colors[0],'Left foot'),(1,colors[1],'Right foot')]:
        axes[1,0].plot(time,feet[:,0,side,2],color=color,label=label,lw=1)
    axes[1,0].set(title='Recorded foot lifts: one complete episode',ylabel='Foot site height (m)');axes[1,0].legend(fontsize=8)
    axes[1,1].fill_between(time,q[:,:,2].min(1),q[:,:,2].max(1),color=colors[0],alpha=.7,label='Range across all 10 episodes')
    axes[1,1].axhline(.45,color=colors[1],ls='--',label='Fall threshold')
    axes[1,1].set(title='Root height from independent native evaluation',ylabel='Root height (m)',ylim=(.4,max(.85,float(q[:,:,2].max())+.02)))
    axes[1,1].legend(fontsize=8)
    for ax in [axes[0,1],axes[1,0],axes[1,1]]:ax.set_xlabel('Simulated seconds')
    for ax in axes.flat:ax.grid(alpha=.18)
    fig.suptitle('GPUFree | MTT S4000 | G1 learned from random weights',fontsize=15)
    fig.text(.5,.012,'No pretrained actor. CPU/GPU physics stages are identified separately; all policy updates run on MUSA.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,.95))
    fig.savefig(out/'g1-from-scratch-validation.png');fig.savefig(out/'g1-from-scratch-validation.svg');plt.close(fig)
    svg=out/'g1-from-scratch-validation.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    with (out/'g1-from-scratch-rollout-metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['run','cumulative_transitions','mean_episode_steps','mean_episode_return']);writer.writerows(metrics_csv)
    (out/'g1-from-scratch-summary.json').write_text(json.dumps({'stages':table,'independent_acceptance':proof},indent=2))
    print(json.dumps(table,indent=2))

if __name__=='__main__':main()
