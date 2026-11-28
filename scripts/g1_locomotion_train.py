"""Real PPO on MUSA, with explicit physics backend and initialization provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
import torch_musa
import axinfra as ax
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from g1_locomotion_env import G1WalkEnv
from g1_reference_check import reference_obs

ROOT=Path(__file__).resolve().parents[1]

def digest(module):
    return hashlib.sha256(b''.join(v.detach().cpu().contiguous().numpy().tobytes() for v in module.state_dict().values())).hexdigest()

class Metrics(BaseCallback):
    def __init__(self,out):super().__init__();self.out=out;self.start=time.perf_counter()
    def _on_step(self):return True
    def _on_rollout_end(self):
        episodes=list(self.model.ep_info_buffer)
        row={'steps':self.num_timesteps,'elapsed_seconds':time.perf_counter()-self.start,
             'mean_episode_length':float(np.mean([e['l'] for e in episodes])) if episodes else None,
             'mean_episode_return':float(np.mean([e['r'] for e in episodes])) if episodes else None,
             'optimization_epochs':self.model._n_updates,
             **{k:float(v) for k,v in self.model.logger.name_to_value.items() if k.startswith('train/') and np.isscalar(v)}}
        with (self.out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        (self.out/'progress.json').write_text(json.dumps(row,indent=2));self.model.save(self.out/'latest-policy')
        from g1_walking_dashboard import build
        build(self.out)
        print(json.dumps(row),flush=True)

def evaluate(model,env,out,label,seed=20261128):
    env.seed(seed);obs=env.reset();rows=[];finished=set();poses=[];feet=[]
    all_poses=[];all_velocities=[];all_controls=[];all_feet=[];all_actions=[];all_done=[];all_times=[]
    for _ in range(500):
        action=np.zeros((env.num_envs,env.action_count),np.float32) if model is None else model.predict(obs,deterministic=True)[0]
        obs,_,done,infos=env.step(action)
        qp=env.qpos.cpu().numpy().copy();qv=env.qvel.cpu().numpy().copy();ctrl=env.ctrl.cpu().numpy().copy()
        fp=env.sites[:,env.feet,:].cpu().numpy().copy()
        clocks=env.simulation_times()
        for i in range(env.num_envs):
            if done[i]:
                qp[i]=infos[i]['terminal_qpos'];qv[i]=infos[i]['terminal_qvel']
                ctrl[i]=infos[i]['terminal_ctrl'];fp[i]=infos[i]['terminal_feet']
                clocks[i]=infos[i]['terminal_simulation_time']
        all_poses.append(qp);all_velocities.append(qv);all_controls.append(ctrl);all_feet.append(fp)
        all_actions.append(action.copy());all_done.append(done.copy())
        all_times.append(clocks)
        q=infos[0]['terminal_qpos'] if done[0] else env.qpos[0].cpu().numpy().copy()
        if 0 not in finished:
            poses.append(q);feet.append(fp[0].copy())
        for i in range(env.num_envs):
            if done[i] and i not in finished:
                info=infos[i];steps=info['episode']['l']
                row={'environment':i,'steps':steps,'seconds':steps*.02,'return':info['episode']['r'],
                     'fell':info['fell'],'forward_distance_m':info['forward_distance_m'],
                     'foot_alternations':info['foot_alternations']}
                row['walking_10s_passed']=bool(steps==500 and not row['fell'] and row['forward_distance_m']>=1 and row['foot_alternations']>=6)
                rows.append(row);finished.add(i)
        if len(finished)==env.num_envs:break
    assert len(rows)==env.num_envs,'Evaluation must retain all requested episodes'
    np.savez_compressed(out/f'{label}-trajectory.npz',qpos=poses,foot_positions=feet)
    np.savez_compressed(out/f'{label}-all-trajectories.npz',qpos=all_poses,qvel=all_velocities,
                        controls=all_controls,foot_positions=all_feet,policy_actions=all_actions,done=all_done,
                        physics_time=all_times,control_dt=.02,seed=seed)
    (out/f'{label}-evaluation.json').write_text(json.dumps(rows,indent=2));print(label,json.dumps(rows),flush=True)
    return rows

def render_trajectory(env,out,label):
    poses=np.load(out/f'{label}-trajectory.npz')['qpos'];m=env.model;d=mujoco.MjData(m)
    m.vis.global_.offwidth=960;m.vis.global_.offheight=540;m.vis.quality.shadowsize=1024
    renderer=mujoco.Renderer(m,height=540,width=960);camera=mujoco.MjvCamera()
    camera.distance=3.2;camera.azimuth=125;camera.elevation=-16
    with imageio.get_writer(out/f'{label}.mp4',fps=25,codec='libx264',macro_block_size=2) as writer:
        for q in poses[::2]:
            d.qpos[:]=q;mujoco.mj_forward(m,d);camera.lookat[:]=[q[0],q[1],.7]
            renderer.update_scene(d,camera=camera);writer.append_data(renderer.render())
    renderer.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=131072)
    p.add_argument('--worlds',type=int,default=128);p.add_argument('--seed',type=int,default=123)
    p.add_argument('--mode',choices=['fine-tune','scratch'],default='fine-tune');p.add_argument('--check',action='store_true')
    p.add_argument('--physics',choices=['musa','cpu'],default='musa')
    p.add_argument('--recipe',choices=['legacy','legged12-v1','legged12-v2','legged12-v3','legged12-v4'],default='legacy')
    p.add_argument('--resume',help='Resume only a recorded checkpoint from this project and the same task mode/recipe')
    p.add_argument('--rollout-steps',type=int,default=128);p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--epochs',type=int,default=10);p.add_argument('--optimizer',choices=['auto','plain','foreach'],default='auto')
    p.add_argument('--entropy-coef',type=float,default=0.)
    p.add_argument('--speed',type=float,default=.4)
    p.add_argument('--learning-rate',type=float)
    p.add_argument('--reset-log-std',type=float,help='Explicitly reset only exploration noise when resuming an own policy')
    p.add_argument('--defer-render',action='store_true',help='Retain all trajectories; render separately after learning')
    a=p.parse_args();out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False);(out/'code').mkdir()
    for name in ('g1_locomotion_train.py','g1_locomotion_env.py','g1_reference_check.py','native_vecenv.py','native_smoke.py','g1_cpu_env.py','g1_scratch_recipe.py','g1_walking_dashboard.py'):
        shutil.copy2(ROOT/'scripts'/name,out/'code'/name)
    (out/'arguments.json').write_text(json.dumps(vars(a),indent=2))
    lock_source=ROOT/('reference/playground-g1/reference.lock.json' if a.recipe=='legacy' else 'packaging/model.lock.json')
    shutil.copy2(lock_source,out/'upstream.lock.json')
    shutil.copy2(ROOT/'packaging/source-lock.json',out/'native-source.lock.json')
    torch.set_num_threads(1);is_scratch=a.mode=='scratch'
    if a.physics=='cpu' and not is_scratch:raise ValueError('CPU rollout is a separate from-scratch experiment')
    if a.physics=='cpu':
        from g1_cpu_env import G1CpuEnv
        Env=G1CpuEnv
    else:Env=G1WalkEnv
    from g1_scratch_recipe import recipe_rules,select_observation
    (out/'recipe.json').write_text(json.dumps(recipe_rules(a.recipe) if a.recipe.startswith('legged12-') else {'id':'legacy','settings':'See archived environment source'},indent=2))
    env=Env(worlds=a.worlds,speed=a.speed,residual_scale=.25 if is_scratch else .05,scratch=is_scratch,recipe=a.recipe)
    initial=env.reset();cpu=mujoco.MjData(env.model);cpu.qpos[:]=env.qpos[0].cpu().numpy();cpu.qvel[:]=env.qvel[0].cpu().numpy()
    mujoco.mj_forward(env.model,cpu)
    expected=reference_obs(env.model,cpu,np.zeros(29),np.array([0,np.pi]),np.array([a.speed,0,0]))
    expected[12:41]=cpu.qpos[7:]-env.initial_qpos[7:]
    if is_scratch:expected[3:6]*=.25;expected[41:70]*=.05
    if a.recipe.startswith('legged12-'):expected=select_observation(expected[None],np)[0]
    error=float(np.max(np.abs(initial[0]-expected)))
    assert error<1e-4,('Native observation mismatch',error)
    ownership={'observation_initial_cpu_max_error':error,'qpos_pointer_equal':env.qpos.data_ptr()==env.d.qpos.ptr if a.physics=='musa' else None,
               'state_device':str(env.qpos.device),'reference_actor_device':str(next(env.actor.parameters()).device) if env.actor else None}
    (out/'ownership.json').write_text(json.dumps(ownership,indent=2))
    cpu_steps=0;cpu_substeps=0;original=mujoco.mj_step
    def audit(*args,**kwargs):
        nonlocal cpu_steps,cpu_substeps
        cpu_steps+=1;cpu_substeps+=int(kwargs.get('nstep',1));return original(*args,**kwargs)
    mujoco.mj_step=audit
    if a.check:
        for _ in range(32):env.step(np.zeros((env.num_envs,env.action_count),np.float32))
        assert torch.isfinite(env.qpos).all()
        clocks=env.simulation_times();np.testing.assert_allclose(clocks,.64,rtol=0,atol=1e-4)
        (out/'result.json').write_text(json.dumps({'check_passed':True,**ownership,'cpu_mj_step_calls':cpu_steps,
                                                  'physical_time_range_seconds':[float(clocks.min()),float(clocks.max())]},indent=2))
        print('G1 walking environment check passed',a.physics,ownership,flush=True);env.close();return
    resume_sha=None;resume_loaded_hash=None
    if a.resume:
        checkpoint=ROOT/a.resume;previous=json.loads((checkpoint.parent/'arguments.json').read_text())
        parent_recipe=previous.get('recipe','legacy')
        compatible=parent_recipe==a.recipe or {parent_recipe,a.recipe}<=set(['legged12-v1','legged12-v2','legged12-v3','legged12-v4'])
        assert previous['mode']==a.mode and compatible
        resume_sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        model=PPO.load(checkpoint,env=env,device='musa',tensorboard_log=str(out/'tensorboard'))
        resume_loaded_hash=digest(model.policy)
        model.set_random_seed(a.seed)
        model.n_envs=env.num_envs;model.n_steps=a.rollout_steps;model.batch_size=a.batch_size;model.n_epochs=a.epochs;model.ent_coef=a.entropy_coef
        model.rollout_buffer=model.rollout_buffer_class(model.n_steps,model.observation_space,model.action_space,
                            device=model.device,gamma=model.gamma,gae_lambda=model.gae_lambda,n_envs=env.num_envs,**model.rollout_buffer_kwargs)
        if a.optimizer!='auto':
            for group in model.policy.optimizer.param_groups:group['foreach']=a.optimizer=='foreach'
        if a.reset_log_std is not None:
            with torch.no_grad():model.policy.log_std.fill_(a.reset_log_std)
    else:
        opt_kwargs={'eps':1e-5}
        if a.optimizer!='auto':opt_kwargs['foreach']=a.optimizer=='foreach'
        model=PPO('MlpPolicy',env,device='musa',n_steps=a.rollout_steps,batch_size=a.batch_size,n_epochs=a.epochs,seed=a.seed,
                  learning_rate=a.learning_rate or (1e-4 if not is_scratch else 3e-4),ent_coef=a.entropy_coef,target_kl=.02 if a.recipe.startswith('legged12-') else .01,
                  policy_kwargs={'net_arch':dict(pi=[128,128],vf=[128,128]),'log_std_init':-2 if not is_scratch else -1,'optimizer_kwargs':opt_kwargs},
                  tensorboard_log=str(out/'tensorboard'),verbose=0)
    if a.learning_rate is not None:
        from stable_baselines3.common.utils import FloatSchedule
        model.learning_rate=a.learning_rate;model.lr_schedule=FloatSchedule(a.learning_rate)
    assert all(p.device.type=='musa' for p in model.policy.parameters())
    assert (env.num_envs*model.n_steps)%model.batch_size==0
    (out/'algorithm.json').write_text(json.dumps({'rollout_steps':model.n_steps,'batch_size':model.batch_size,'epochs':model.n_epochs,
                                                'optimizer':type(model.policy.optimizer).__module__+'.'+type(model.policy.optimizer).__name__,
                                                'foreach':model.policy.optimizer.param_groups[0].get('foreach'),
                                                'adam_eps':model.policy.optimizer.param_groups[0]['eps'],'entropy_coef':model.ent_coef},indent=2))
    if is_scratch:assert env.actor is None
    evalenv=Env(worlds=10,speed=a.speed,residual_scale=env.scale,scratch=is_scratch,recipe=a.recipe)
    before_hash=digest(model.policy);reference_hash=digest(env.actor) if env.actor else None
    before=evaluate(model,evalenv,out,'before')
    if not a.defer_render:render_trajectory(evalenv,out,'before')
    env.seed(a.seed);env.clear_profile();start_step=model.num_timesteps;start=time.perf_counter()
    model.learn(a.steps,callback=Metrics(out),reset_num_timesteps=not bool(a.resume))
    torch.musa.synchronize()
    if a.physics=='musa':ax.synchronize()
    elapsed=time.perf_counter()-start
    after_hash=digest(model.policy);model.save(out/'policy')
    trained=evaluate(model,evalenv,out,'after')
    kind=('Continued PPO from this project random-init lineage' if a.resume else 'PPO from random weights') if is_scratch else 'PPO residual fine-tuning of a frozen official actor'
    result={'mode':a.mode,'pretrained_weights':not is_scratch,'training_type':kind,
            'timesteps':model.num_timesteps,'training_transitions_this_run':model.num_timesteps-start_step,
            'worlds':a.worlds,'seed':a.seed,'wall_seconds_training':elapsed,'recipe':a.recipe,
            'resumed_own_checkpoint':a.resume,'resume_checkpoint_file_sha256':resume_sha,
            'resume_loaded_state_sha256':resume_loaded_hash,'exploration_log_std_reset':a.reset_log_std,
            'parent_recipe':previous.get('recipe','legacy') if a.resume else None,
            'control_dt':.02,'physics_timestep':env.model.opt.timestep,
            'physics':'native MUSA MuJoCo; direct dispatch' if a.physics=='musa' else 'CPU MuJoCo persistent threaded rollout; PPO on MUSA',
            'state_device':str(env.qpos.device),'policy_devices':sorted({str(p.device) for p in model.policy.parameters()}),
            'gradient_devices':sorted({str(p.grad.device) for p in model.policy.parameters() if p.grad is not None}),
            'cpu_mj_step_calls':cpu_steps,'cpu_integration_substeps':cpu_substeps,'before_sha256':before_hash,'after_sha256':after_hash,
            'gravity':env.model.opt.gravity.tolist(),'root_joint_type':int(env.model.jnt_type[0]),
            'pretrained_actor_loaded':env.actor is not None,
            'parameters_changed':before_hash!=after_hash,'reference_actor_sha256':reference_hash,
            'reference_actor_unchanged':reference_hash==digest(env.actor) if env.actor else None,'optimization_epochs':model._n_updates,
            'adam_step_counters':sorted({int(s['step'].item()) for s in model.policy.optimizer.state.values()}),
            'baseline_evaluation':before,'trained_evaluation':trained,
            'walking_10s_episodes_passed':sum(row['walking_10s_passed'] for row in trained),
            'evaluation_episodes':len(trained),'environment_wall_profile':env.profile,**ownership}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
    assert result['parameters_changed'] and ((cpu_steps==0) if a.physics=='musa' else (cpu_steps>0))
    if not a.defer_render:
        render_trajectory(evalenv,out,'after')
        (out/'render-complete.txt').write_text('CPU Mesa rendered recorded '+a.physics+' physics trajectories; no integration replay.\n')
    else:(out/'render-deferred.txt').write_text('Raw evaluation trajectories retained; no video rendered by this run.\n')
    from g1_walking_dashboard import build
    build(out)
    evalenv.close();env.close()

if __name__=='__main__':main()
