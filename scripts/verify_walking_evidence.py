"""Recompute acceptance from all ten raw trajectories, independently of reward."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--training',required=True)
    a=p.parse_args();run=ROOT/a.run;training=ROOT/a.training
    result=json.loads((run/'result.json').read_text());learned=json.loads((training/'result.json').read_text())
    trace=np.load(run/'reloaded-all-trajectories.npz')
    q=trace['qpos'];v=trace['qvel'];feet=trace['foot_positions'];done=trace['done']
    assert q.shape==(500,10,36) and v.shape==(500,10,35)
    assert np.isfinite(q).all() and np.isfinite(v).all()
    np.testing.assert_allclose(np.linalg.norm(q[:,:,3:7],axis=2),1,rtol=0,atol=1e-4)
    assert (np.linalg.norm(np.diff(q[:,:,:3],axis=0),axis=2)<.15).all(),'Root position must be continuous'
    assert abs(float(trace['control_dt'])-.02)<1e-12
    assert not done[:-1].any() and done[-1].all()
    up=1-2*(q[:,:,4]**2+q[:,:,5]**2)
    assert (q[:,:,2]>.45).all() and (q[:,:,2]<1.3).all() and (up>.7).all()
    differences=feet[:,:,0,2]-feet[:,:,1,2];counts=[]
    for i in range(10):
        signs=np.where(differences[:,i]>.015,1,np.where(differences[:,i]<-.015,-1,0))
        nonzero=signs[signs!=0];count=int(np.count_nonzero(nonzero[1:]!=nonzero[:-1]));counts.append(count)
        assert count>=6
        assert abs(float(q[-1,i,0])-result['episodes'][i]['forward_distance_m'])<1e-5
        assert count==result['episodes'][i]['foot_alternations']
    assert (q[-1,:,0]>=1).all()
    assert result['cpu_mj_step_calls']==0
    if learned['state_device']=='cpu':assert learned['cpu_mj_step_calls']>0 and 'CPU' in learned['physics']
    else:assert learned['cpu_mj_step_calls']==0 and learned['state_device']=='musa:0'
    assert result['external_force_max_abs']==0 and result['root_joint_type']==0
    np.testing.assert_allclose(result['gravity'],[0,0,-9.81],rtol=0,atol=1e-12)
    import torch
    with zipfile.ZipFile(training/'policy.zip') as archive:
        raw=archive.read('policy.pth');state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    digest=hashlib.sha256(b''.join(v.contiguous().numpy().tobytes() for v in state.values())).hexdigest()
    assert digest==learned['after_sha256']==result['saved_policy_state_sha256']
    assert learned['before_sha256']!=learned['after_sha256'] and learned['parameters_changed']
    assert learned['gradient_devices']==['musa:0'] and learned['policy_devices']==['musa:0']
    scratch=not learned['pretrained_weights'] and learned['mode']=='scratch'
    if scratch:
        np.testing.assert_allclose(trace['physics_time'],np.broadcast_to((np.arange(500)+1)[:,None]*.02,(500,10)),rtol=0,atol=.0005)
        lineage=json.loads((training/'scratch-lineage-verification.json').read_text())
        assert lineage['from_random_weights_lineage_verified'] and not lineage['pretrained_actor_or_teacher_loaded']
        assert lineage['total_transitions']==learned['timesteps']
        assert lineage['root_to_final'][-1]['final_state_sha256']==digest
    report={'raw_trajectory_acceptance_recomputed':True,'episodes_passed':10,'continuous_seconds':10,
            'forward_distance_range_m':[float(q[-1,:,0].min()),float(q[-1,:,0].max())],
            'minimum_height_m':float(q[:,:,2].min()),'minimum_upright':float(up.min()),
            'foot_alternations':counts,'saved_weight_hash_matches_training_and_reloaded_policy':True,
            'policy_state_sha256':digest,'cpu_mj_step_calls':0,'external_force_max_abs':0,
            'training_type':learned['training_type'],'training_physics':learned['physics'],
            'training_cpu_mj_step_calls':learned['cpu_mj_step_calls'],
            'from_random_weights_walking_achieved':scratch,
            'training_transitions':learned['timesteps'],'adam_steps':learned['adam_step_counters'],
            'native_physics_time_checked':scratch,
            'files':{str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in [run/'reloaded-all-trajectories.npz',run/'result.json',training/'policy.zip',training/'result.json']}}
    (run/'independent-verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
