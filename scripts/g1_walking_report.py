"""Plot the recorded states and actual rollout metrics for the article."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--training',required=True);p.add_argument('--out',default='artifacts/figures');a=p.parse_args()
run=ROOT/a.run;training=ROOT/a.training;out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
trace=np.load(run/'reloaded-all-trajectories.npz');q=trace['qpos'];feet=trace['foot_positions'];t=(np.arange(len(q))+1)*float(trace['control_dt'])
metrics=[json.loads(line) for line in (training/'metrics.jsonl').read_text().splitlines()]
with (out/'g1-walking-rollout-metrics.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['steps','mean_episode_length','mean_episode_return'])
    for row in metrics:writer.writerow([row['steps'],row['mean_episode_length'],row['mean_episode_return']])
plt.style.use('dark_background');fig,axes=plt.subplots(2,2,figsize=(12,8),dpi=160)
for i in range(q.shape[1]):axes[0,0].plot(t,q[:,i,0],alpha=.65,lw=1.2)
axes[0,0].set(title='Reloaded policy: 10 recorded forward trajectories',ylabel='Forward position (m)')
axes[0,1].fill_between(t,q[:,:,2].min(axis=1),q[:,:,2].max(axis=1),color='#67edb7',alpha=.7,label='Range across 10 episodes')
axes[0,1].axhline(.45,color='#edc578',ls='--',label='Fall threshold');axes[0,1].set(title='Root height remains above threshold',ylabel='Height (m)',ylim=(.4,.85));axes[0,1].legend(fontsize=8)
for side,color,name in [(0,'#67edb7','Left foot'),(1,'#edc578','Right foot')]:axes[1,0].plot(t,feet[:,0,side,2],color=color,label=name,lw=1)
axes[1,0].set(title='One episode: alternating foot lifts',ylabel='Foot site height (m)');axes[1,0].legend(fontsize=8)
observed=[r for r in metrics if r['mean_episode_return'] is not None]
axes[1,1].plot([r['steps'] for r in observed],[r['mean_episode_return'] for r in observed],marker='o',color='#67edb7')
axes[1,1].set(title='Actual PPO training rollout returns',ylabel='Mean episode return',xlabel='Training transitions',ylim=(0,1600),xlim=(0,max(r['steps'] for r in metrics)))
for ax in axes.flat:ax.grid(alpha=.18)
for ax in [axes[0,0],axes[0,1],axes[1,0]]:ax.set_xlabel('Simulated seconds')
fig.suptitle('GPUFree | MTT S4000 | G1 native MUSA physics + PPO residual fine-tuning',fontsize=14)
fig.text(.5,.01,'Frozen official base actor already walked before fine-tuning. These results do not establish learning a gait from scratch.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.03,1,.95));fig.savefig(out/'g1-walking-validation.png');plt.close(fig)
print('Exported recorded-state figure and raw training CSV')
