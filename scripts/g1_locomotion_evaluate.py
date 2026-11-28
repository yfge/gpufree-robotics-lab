"""Reload the saved residual policy and independently evaluate actual MUSA physics."""
import argparse
import json
from pathlib import Path
import shutil
import mujoco
import numpy as np
import torch
import torch_musa
from stable_baselines3 import PPO
from g1_locomotion_env import G1WalkEnv
from g1_locomotion_train import digest,evaluate,render_trajectory

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',required=True);p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=20261129);p.add_argument('--mode',choices=['fine-tune','scratch'])
    p.add_argument('--recipe',choices=['legacy','legged12-v1','legged12-v2','legged12-v3','legged12-v4'])
    a=p.parse_args();out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False);(out/'code').mkdir()
    for name in ('g1_locomotion_evaluate.py','g1_locomotion_train.py','g1_locomotion_env.py','g1_reference_check.py','g1_scratch_recipe.py','native_smoke.py','native_vecenv.py'):
        shutil.copy2(ROOT/'scripts'/name,out/'code'/name)
    (out/'arguments.json').write_text(json.dumps(vars(a),indent=2))
    previous_file=(ROOT/a.policy).parent/'arguments.json'
    previous=json.loads(previous_file.read_text()) if previous_file.exists() else {}
    mode=a.mode or previous.get('mode','fine-tune');recipe=a.recipe or previous.get('recipe','legacy')
    torch.set_num_threads(1);scratch=mode=='scratch'
    env=G1WalkEnv(worlds=10,speed=previous.get('speed',.4),scratch=scratch,residual_scale=.25 if scratch else .05,recipe=recipe)
    model=PPO.load(ROOT/a.policy,env=env,device='musa')
    cpu_steps=0;original=mujoco.mj_step
    def audit(*args,**kwargs):
        nonlocal cpu_steps
        cpu_steps+=1;return original(*args,**kwargs)
    mujoco.mj_step=audit
    rows=evaluate(model,env,out,'reloaded',seed=a.seed)
    result={'evaluation_seed':a.seed,'episodes':rows,'walking_10s_episodes_passed':sum(r['walking_10s_passed'] for r in rows),
            'saved_policy_state_sha256':digest(model.policy),'reference_actor_sha256':digest(env.actor) if env.actor else None,
            'policy_devices':sorted({str(p.device) for p in model.policy.parameters()}),
            'cpu_mj_step_calls':cpu_steps,'pretrained_base_controller':not scratch,'evaluation_only':True,'mode':mode,'recipe':recipe,
            'gravity':env.model.opt.gravity.tolist(),'root_joint_type':int(env.model.jnt_type[0]),
            'external_force_max_abs':float(np.max(np.abs(env.d.xfrc_applied.numpy())))}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    render_trajectory(env,out,'reloaded');env.close()

if __name__=='__main__':main()
