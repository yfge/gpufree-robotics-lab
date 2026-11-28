"""Fast diagnostic rollout; explicitly CPU physics, never native acceptance."""
import argparse
import json
from pathlib import Path
import shutil
import torch
import torch_musa
from stable_baselines3 import PPO
from g1_cpu_env import G1CpuEnv
from g1_locomotion_train import evaluate, digest

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--policy',required=True);parser.add_argument('--out',required=True)
    parser.add_argument('--seed',type=int,default=20261201)
    a=parser.parse_args();checkpoint=ROOT/a.policy
    args=json.loads((checkpoint.parent/'arguments.json').read_text())
    assert args['mode']=='scratch'
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,out/'probe-code.py')
    torch.set_num_threads(1)
    env=G1CpuEnv(worlds=10,recipe=args['recipe'],speed=args.get('speed',.4))
    model=PPO.load(checkpoint,env=env,device='musa')
    episodes=evaluate(model,env,out,'probe',seed=a.seed)
    result={'physics':'CPU MuJoCo; diagnostic only','native_musa_acceptance':False,
            'episodes':episodes,'policy_state_sha256':digest(model.policy),
            'walking_10s_episodes_passed':sum(r['walking_10s_passed'] for r in episodes)}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True);env.close()

if __name__=='__main__':main()
