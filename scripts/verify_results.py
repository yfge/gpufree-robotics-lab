"""Verify saved runtime evidence without re-training or hiding known failures."""
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile
import torch
import torch_musa

root=Path(__file__).resolve().parents[1]
rows=[]
for name in ('g1-native-seed42-r2','pendulum-native-seed43-host-r2'):
    folder=root/'artifacts'/name
    result=json.loads((folder/'result.json').read_text())
    assert result['timesteps']==131072 and result['parameters_changed']
    assert result['parameter_devices']==['musa:0'] and result['gradient_devices']==['musa:0']
    assert result['audited_cpu_mj_step_calls']==0 and not result['pretrained_weights']
    assert result['adam_step_counters']==[5120]
    with zipfile.ZipFile(folder/'policy.zip') as package:
        blob=package.read('policy.pth')
        tensors=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=True)
    digest=hashlib.sha256(b''.join(value.contiguous().numpy().tobytes() for value in tensors.values())).hexdigest()
    assert digest==result['after_sha256'],name
    row={'run':name,'timesteps':result['timesteps'],'saved_weight_hash_matches_report':True,
         'policy_tensors':len(tensors),'tensor_elements':sum(t.numel() for t in tensors.values()),
         'saved_musa_location_tag_present':b'musa:0' in blob,
         'baseline_mean_length':sum(result['baseline_lengths'])/10,
         'trained_mean_length':sum(result['trained_lengths'])/10,
         'evaluation_episodes_reaching_limit':sum(length==1000 for length in result['trained_lengths']),
         'cpu_mj_step_calls':0,'g1_walking_learned':result.get('g1_walking_learned')}
    rows.append(row)
    for filename in ('before.mp4','after.mp4','before-trajectory.npz','after-trajectory.npz','metrics.jsonl'):
        assert (folder/filename).stat().st_size>0

notebook=json.loads((root/'Browser_Lab.executed.ipynb').read_text())
cells=[c for c in notebook['cells'] if c['cell_type']=='code']
assert all(c.get('execution_count') is not None for c in cells)
assert not any(o.get('output_type')=='error' for c in cells for o in c.get('outputs',[]))
model=json.loads((root/'packaging/model.lock.json').read_text())
for item in model['files']:
    file=root/'reference/sources/menagerie'/item['path']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==item['sha256']

tests=(root/'artifacts/vendor-tests-final.log').read_text()
count=int(re.search(r'Ran (\d+) tests',tests).group(1))
assert count==779 and 'FAILED (failures=2, skipped=1)' in tests
failures=re.findall(r'^FAIL: (.+)$',tests,re.M)
assert len(failures)==2 and 'box_box_ee' in failures[0] and 'box_box_ee_deep' in failures[1]
benchmark=json.loads((root/'artifacts/g1-throughput-recorded/result.json').read_text())
assert benchmark['trials']==5 and all(r['all_worlds_finite'] for r in benchmark['rows'])
libraries=[]
for line in (root/'artifacts/built-libraries.sha256').read_text().splitlines():
    digest,path=line.split(maxsplit=1);file=Path(path)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
    libraries.append({'file':str(file.relative_to(root)),'sha256':digest})

prefix=[]
for name in ('pendulum-native-seed43-host','pendulum-native-seed43-host-r2'):
    prefix.append({r['steps']:r for r in map(json.loads,(root/f'artifacts/{name}/metrics.jsonl').read_text().splitlines())})
common=sorted(set(prefix[0])&set(prefix[1]))
fields=('mean_episode_return','mean_episode_length','optimization_epochs','train/entropy_loss','train/value_loss')
difference=max(abs(float(prefix[0][step][field])-float(prefix[1][step][field])) for step in common for field in fields if field in prefix[0][step])
report={'delivery_status':'verified experiment with partial backend compatibility',
        'training':rows,'notebook_code_cells_passed':len(cells),'official_model_files_verified':len(model['files']),
        'upstream_tests':{'scope':'Vendor MUSA all_tests suite','ran':count,'failures':2,'skipped':1,'passed':776,'known_failure_names':failures,'test_process_exit_code':1},
        'benchmark_rows':len(benchmark['rows']),'graph_stress_accepted':benchmark['graph_stress_accepted'],'binary_libraries':libraries,
        'repeated_training_prefix':{'previous_run_interrupted':True,'compared_rollouts':len(common),'through_step':max(common),'fields':fields,'max_abs_difference':difference},
        'fresh_pod_image_accepted':False,'gpu_graphics_rendering_accepted':False}
(root/'artifacts/delivery-verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
