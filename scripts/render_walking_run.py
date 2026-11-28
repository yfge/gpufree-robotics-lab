"""Render retained physics states without integrating a new trajectory."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from g1_scratch_recipe import load_task_model
from g1_locomotion_train import render_trajectory

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    p.add_argument('--label',choices=['before','after','reloaded'],required=True)
    a=p.parse_args();run=ROOT/a.run
    assert not (run/f'{a.label}.mp4').exists(),'Preserve existing videos; select an unrendered trajectory'
    result=json.loads((run/'result.json').read_text())
    model,_=load_task_model(result['recipe'])
    render_trajectory(SimpleNamespace(model=model),run,a.label)
    print('Rendered retained states:',run.name,a.label,'physics source:',result.get('physics','native MUSA evaluation'))

if __name__=='__main__':main()
