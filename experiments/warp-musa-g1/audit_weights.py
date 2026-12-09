"""Audit actual actor/critic tensors and parent checkpoints on CPU."""
from pathlib import Path
import argparse,hashlib,json
import torch

p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args()
root=Path(a.root)
def read(p):return torch.load(p,map_location='cpu',weights_only=False)
def digest(state,prefix=''):
    return hashlib.sha256(b''.join(v.contiguous().numpy().tobytes() for k,v in state.items() if k.startswith(prefix))).hexdigest()
rows=[];random_roots=[]
for run in sorted(root.glob('r*')):
    if not run.is_dir() or not (run/'initial.pt').exists():continue
    args=json.loads((run/'arguments.json').read_text())
    if args.get('check') or args.get('eval_only'):continue
    initial=read(run/'initial.pt');finalpath=run/('policy.pt' if (run/'policy.pt').exists() else 'latest.pt')
    if not finalpath.exists():continue
    final=read(finalpath)
    row={'round':run.name,'steps':final['steps'],'actor_before_sha256':digest(initial['policy'],'actor.'),'actor_after_sha256':digest(final['policy'],'actor.'),
        'critic_before_sha256':digest(initial['policy'],'critic.'),'critic_after_sha256':digest(final['policy'],'critic.'),
        'all_parameters_before_sha256':digest(initial['policy']),'all_parameters_after_sha256':digest(final['policy']),
        'pretrained_actor_loaded':initial['lineage']['pretrained_actor_loaded']}
    assert not row['pretrained_actor_loaded']
    row['actor_changed']=row['actor_before_sha256']!=row['actor_after_sha256']
    row['critic_changed']=row['critic_before_sha256']!=row['critic_after_sha256']
    assert row['actor_changed'] and row['critic_changed']
    if args.get('resume'):
        parent=Path(args['resume']);parent=root/parent.parent.name/parent.name
        assert parent.exists()
        recorded=initial['lineage']['parent_file_sha256']
        actual=hashlib.sha256(parent.read_bytes()).hexdigest()
        row['parent_checkpoint_sha256_verified']=recorded==actual
        # Exploration may be reset explicitly; all other initial weights must match the parent.
        ps=read(parent)['policy']
        row['parent_network_tensors_match']=all(torch.equal(v,ps[k]) for k,v in initial['policy'].items() if k!='log_std')
        assert row['parent_checkpoint_sha256_verified'] and row['parent_network_tensors_match']
    else:
        random_roots.append({'round':run.name,'seed':args['seed'],'sha256':digest(initial['policy'])})
    rows.append(row)
assert rows, f'No eligible training checkpoints found in {root}; no audit was performed'
same_seed_roots_consistent=all(x['sha256']==y['sha256'] for x in random_roots for y in random_roots if x['seed']==y['seed'])
assert same_seed_roots_consistent
report={'verified':True,'random_roots':random_roots,'same_seed_random_roots_match':same_seed_roots_consistent,'rounds':rows}
(root/'weight-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
