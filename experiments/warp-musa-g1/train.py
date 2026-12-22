"""Random-initialized PPO, native Warp-MUSA physics, auditable per-round results."""
from pathlib import Path
import argparse, collections, hashlib, json, math, os, shutil, subprocess, sys, time
import numpy as np
import torch
import torch_musa
import mujoco
import warp as wp
from torch import nn
from g1_warp_env import G1WarpEnv
from g1_scratch_recipe import recipe_rules

def dump(path,obj):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)

def digest(module):
    return hashlib.sha256(b''.join(x.detach().cpu().contiguous().numpy().tobytes() for x in module.state_dict().values())).hexdigest()

class ActorCritic(nn.Module):
    def __init__(self,logstd=-1.):
        super().__init__()
        def network(out):
            seq=nn.Sequential(nn.Linear(50,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,out))
            for x in seq:
                if isinstance(x,nn.Linear):nn.init.orthogonal_(x.weight,math.sqrt(2));nn.init.zeros_(x.bias)
            nn.init.orthogonal_(seq[-1].weight,.01 if out==12 else 1.)
            return seq
        self.actor=network(12);self.critic=network(1);self.log_std=nn.Parameter(torch.full((12,),logstd))
    def value(self,obs):return self.critic(obs).squeeze(-1)
    def distribution(self,obs,action=None):
        mean=self.actor(obs);std=self.log_std.exp()
        if action is None:action=mean+torch.randn_like(mean)*std
        logp=-.5*(((action-mean)/std).square()+2*self.log_std+math.log(2*math.pi)).sum(-1)
        entropy=(self.log_std+.5*math.log(2*math.pi*math.e)).sum()
        return action,logp,entropy,self.value(obs)

@torch.no_grad()
def evaluate(policy,env,out,label,seed=20261208):
    old_rng=env.rng
    env.rng=np.random.default_rng(seed);env.reset(torch.ones(env.worlds,device='musa',dtype=torch.bool))
    wanted=env.worlds if getattr(env,'adapter',None) is not None else min(10,env.worlds)
    finished=set();rows=[];records=[]
    for _ in range(500):
        action=policy.actor(env.observe())
        _,_,_,info=env.step(action,record=True)
        records.append({**{k:v[:wanted].copy() for k,v in info['state'].items()},'actions':action[:wanted].cpu().numpy().copy()})
        for e in info['episodes']:
            i=e['environment']
            if i<wanted and i not in finished:
                e=dict(e);e['seconds']=e['steps']*.02
                e['walking_10s_passed']=e['steps']==500 and not e['fell'] and e['forward_distance_m']>=1 and e['foot_alternations']>=6
                rows.append(e);finished.add(i)
        if len(finished)==wanted:break
    assert len(finished)==wanted
    rows.sort(key=lambda e:e['environment'])
    np.savez_compressed(out/f'{label}-trajectories.npz',**{k:np.stack([r[k] for r in records]) for k in records[0]},control_dt=.02,seed=seed)
    dump(out/f'{label}-evaluation.json',rows)
    env.rng=old_rng
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True);p.add_argument('--model',required=True)
    p.add_argument('--worlds',type=int,default=256);p.add_argument('--steps',type=int,default=1048576)
    p.add_argument('--seed',type=int,default=225);p.add_argument('--recipe',default='legged12-v3',choices=['legged12-v1','legged12-v2','legged12-v3','legged12-v4','legged12-v5','legged12-v6','legged12-v7'])
    p.add_argument('--speed',type=float,default=.4);p.add_argument('--rollout',type=int,default=64)
    p.add_argument('--batch',type=int,default=1024);p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--lr',type=float,default=.0003);p.add_argument('--entropy',type=float,default=.01)
    p.add_argument('--logstd',type=float,default=-1.);p.add_argument('--resume')
    p.add_argument('--reset-logstd',type=float);p.add_argument('--note',required=True)
    p.add_argument('--check',action='store_true');p.add_argument('--no-graph',action='store_true')
    p.add_argument('--reset-graph',action='store_true')
    p.add_argument('--eval-only',action='store_true');p.add_argument('--eval-seed',type=int,default=20261208)
    p.add_argument('--eval-worlds',type=int,default=10)
    p.add_argument('--gait-adapter',help='使用匹配的步态反馈参数，开启实时采样')
    p.add_argument('--separate-eval',action='store_true',help='训练结束后由独立进程复测')
    a=p.parse_args()
    if a.gait_adapter and a.recipe!='legged12-v7':
        p.error('步态控制器需要 legged12-v7 观测')
    if a.separate_eval and (a.eval_only or a.check):
        p.error('--separate-eval 仅适用于训练')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    (out/'code').mkdir()
    for f in Path(__file__).parent.glob('*.py'):shutil.copy2(f,out/'code'/f.name)
    dump(out/'arguments.json',vars(a));dump(out/'recipe.json',recipe_rules(a.recipe))
    torch.set_num_threads(1);torch.manual_seed(a.seed);torch.musa.manual_seed_all(a.seed)
    env=G1WarpEnv(a.model,a.worlds,a.seed,a.recipe,a.speed,not a.no_graph,a.reset_graph)
    evalenv=None if a.separate_eval else G1WarpEnv(a.model,a.eval_worlds,a.seed,a.recipe,a.speed,not a.no_graph,a.reset_graph)
    params=None
    if a.gait_adapter:
        from adapt import GaitAdapter
        adapter_path=out/'code'/'adapter.json'
        shutil.copyfile(a.gait_adapter,adapter_path)
        params=json.loads(adapter_path.read_text())['p']
        env.adapter=GaitAdapter(env,adapter_path)
        if evalenv is not None:evalenv.adapter=GaitAdapter(evalenv,adapter_path)
    assert 'g1_reference_check' not in sys.modules
    cpu_calls=0;original=mujoco.mj_step
    def audit(*args,**kwargs):
        nonlocal cpu_calls
        cpu_calls+=1;return original(*args,**kwargs)
    mujoco.mj_step=audit
    policy=ActorCritic(a.logstd).to('musa')
    optimizer=torch.optim.Adam(policy.parameters(),lr=a.lr,eps=1e-5,foreach=True)
    parent=None;lineage={'origin':'random initialization','seed':a.seed,'pretrained_actor_loaded':False,'old_backend_checkpoint_loaded':False}
    prior_steps=0
    if a.resume:
        parent=torch.load(a.resume,map_location='musa',weights_only=True)
        if parent.get('gait_adapter') is not None and parent['gait_adapter']!=params:
            raise ValueError('续训版权重必须显式提供匹配的 --gait-adapter')
        assert parent['backend']=='MooreThreads/mujoco_warp_musa' and not parent['lineage']['pretrained_actor_loaded']
        policy.load_state_dict(parent['policy']);optimizer.load_state_dict(parent['optimizer'])
        for group in optimizer.param_groups:group['lr']=a.lr
        prior_steps=parent['steps'];lineage=parent['lineage']
        lineage={**lineage,'parent_file_sha256':hashlib.sha256(Path(a.resume).read_bytes()).hexdigest()}
        if a.reset_logstd is not None:
            with torch.no_grad():policy.log_std.fill_(a.reset_logstd)
    initial=digest(policy)
    lineage={**lineage,'round_start_sha256':initial}
    dump(out/'lineage.json',lineage)
    def save(name,steps):
        file=out/name;tmp=out/(name+'.tmp')
        state={} if params is None else {'gait_adapter':params}
        torch.save({**state,'policy':policy.state_dict(),'optimizer':optimizer.state_dict(),'steps':steps,'lineage':lineage,'backend':'MooreThreads/mujoco_warp_musa','args':vars(a)},tmp);tmp.replace(file)
    save('initial.pt',prior_steps)
    dump(out/'device.json',{'gpu_name':wp.get_device().name,'architecture':wp.get_device().arch,
        'state_device':str(env.qpos.device),'policy_devices':sorted({str(x.device) for x in policy.parameters()}),
        'shared_qpos_pointer':env.qpos.data_ptr()==env.d.qpos.ptr,'graph':bool(env.graph),'reset_graph':bool(env.reset_graph),
        'versions':{'warp':wp.__version__,'mujoco':mujoco.__version__,'torch':torch.__version__},
        'physics_substeps':env.substeps,'physics_timestep':env.cpu_model.opt.timestep,'gravity':env.cpu_model.opt.gravity.tolist(),
        'root_joint_type':int(env.cpu_model.jnt_type[0])})
    if a.eval_only:
        assert a.resume
        rows=evaluate(policy,evalenv,out,'reloaded',a.eval_seed)
        dump(out/'result.json',{'evaluation_only':True,'checkpoint':a.resume,'checkpoint_sha256':hashlib.sha256(Path(a.resume).read_bytes()).hexdigest(),
            'policy_sha256':initial,'steps_total':prior_steps,'lineage':lineage,'cpu_mj_step_calls':cpu_calls,
            'walking_10s_episodes_passed':sum(e['walking_10s_passed'] for e in rows),'episodes':rows})
        return
    before=evaluate(policy,evalenv,out,'before',a.eval_seed) if evalenv else []
    if a.check:
        env.reset(torch.ones(env.worlds,device='musa',dtype=torch.bool))
        start=time.perf_counter()
        for _ in range(64):env.step(torch.zeros((env.worlds,12),device='musa'))
        wp.synchronize();elapsed=time.perf_counter()-start
        dump(out/'result.json',{'check':True,'cpu_mj_step_calls':cpu_calls,'worlds':env.worlds,'control_steps':64,'seconds':elapsed,'transitions_per_second':env.worlds*64/elapsed,'profile':env.profile,'before':before})
        return
    assert (a.worlds*a.rollout)%a.batch==0
    env.reset(torch.ones(env.worlds,device='musa',dtype=torch.bool));obs=env.observe()
    shape=(a.rollout,a.worlds)
    obsbuf=torch.zeros((*shape,50),device='musa');actbuf=torch.zeros((*shape,12),device='musa')
    logbuf=torch.zeros(shape,device='musa');rewbuf=torch.zeros(shape,device='musa')
    donebuf=torch.zeros(shape,device='musa');valbuf=torch.zeros(shape,device='musa');advbuf=torch.zeros(shape,device='musa')
    episodes=collections.deque(maxlen=100);start=time.perf_counter();total=0;updates=0
    if params is not None:
        from adapt import SamplingLog
        sampling=SamplingLog(out)
    while total<a.steps:
        rollout_start=time.perf_counter()
        for t in range(a.rollout):
            obsbuf[t].copy_(obs)
            with torch.no_grad():action,logp,_,value=policy.distribution(obs)
            actbuf[t].copy_(action);logbuf[t].copy_(logp);valbuf[t].copy_(value)
            obs,reward,done,info=env.step(action)
            rewbuf[t].copy_(reward);donebuf[t].copy_(done.float());episodes.extend(info['episodes'])
            if params is not None:
                sampling.record(env,info,total+(t+1)*a.worlds)
        with torch.no_grad():
            last=policy.value(obs);gae=torch.zeros(a.worlds,device='musa')
            for t in reversed(range(a.rollout)):
                nxt=last if t==a.rollout-1 else valbuf[t+1]
                alive=1-donebuf[t]
                delta=rewbuf[t]+.99*nxt*alive-valbuf[t]
                gae=delta+.99*.95*alive*gae;advbuf[t].copy_(gae)
            retbuf=advbuf+valbuf
        bobs=obsbuf.flatten(0,1);bacts=actbuf.flatten(0,1);blogp=logbuf.flatten();badv=advbuf.flatten();bret=retbuf.flatten();bval=valbuf.flatten()
        rollout_seconds=time.perf_counter()-rollout_start
        kls=[];losses=[];stop=False;gradnorm=0.
        for epoch in range(a.epochs):
            order=torch.randperm(len(bobs),device='musa')
            for j in range(0,len(bobs),a.batch):
                idx=order[j:j+a.batch]
                _,logp,entropy,val=policy.distribution(bobs[idx],bacts[idx])
                advantages=badv[idx];advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
                ratio=(logp-blogp[idx]).exp()
                pg=-torch.minimum(advantages*ratio,advantages*ratio.clamp(.8,1.2)).mean()
                vf=(val-bret[idx]).square().mean()
                loss=pg+.5*vf-a.entropy*entropy
                if params is not None:
                    # 对裁剪前的大动作加惩罚，减轻髋关节饱和。
                    penalty=(policy.actor(bobs[idx]).abs()-.90).relu().square().sum(1).mean()
                    loss=loss+.006*penalty
                with torch.no_grad():kl=((ratio-1)-(logp-blogp[idx])).mean()
                klfloat=float(kl.item());kls.append(klfloat)
                if klfloat>.03:stop=True;break
                optimizer.zero_grad(set_to_none=True);loss.backward()
                gradnorm=float(nn.utils.clip_grad_norm_(policy.parameters(),.5).item())
                assert math.isfinite(gradnorm) and torch.isfinite(loss).item()
                optimizer.step();updates+=1;losses.append(float(loss.item()))
            if stop:break
        total+=a.worlds*a.rollout
        elapsed=time.perf_counter()-start
        row={'steps_this_round':total,'steps_total':total+prior_steps,'elapsed_seconds':elapsed,
            'transitions_per_second':total/elapsed,'rollout_seconds':rollout_seconds,
            'episode_length_mean':float(np.mean([e['steps'] for e in episodes])) if episodes else None,
            'episode_return_mean':float(np.mean([e['return'] for e in episodes])) if episodes else None,
            'episode_distance_mean':float(np.mean([e['forward_distance_m'] for e in episodes])) if episodes else None,
            'episode_alternations_mean':float(np.mean([e['foot_alternations'] for e in episodes])) if episodes else None,
            'loss':float(np.mean(losses)) if losses else None,'approx_kl':float(np.mean(kls)),
            'log_std_mean':float(policy.log_std.mean().item()),'gradient_norm_before_clip':gradnorm,'optimizer_updates':updates,
            'gradient_devices':sorted({str(x.grad.device) for x in policy.parameters() if x.grad is not None}),
            'cpu_mj_step_calls':cpu_calls}
        if params is not None:
            row.update(sampling.metrics(),saturation=float(penalty.item()),actor_sha=digest(policy.actor))
        row['torch_memory_allocated_bytes']=torch.musa.memory_allocated()
        row['torch_memory_reserved_bytes']=torch.musa.memory_reserved()
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        dump(out/'progress.json',row);print(json.dumps(row),flush=True)
        save('latest.pt',total+prior_steps)
        if params is not None and (total%131072==0 or total>=a.steps):
            save('step-%08d.pt'%total,total+prior_steps)
    torch.musa.synchronize();training_seconds=time.perf_counter()-start
    save('policy.pt',total+prior_steps)
    after=evaluate(policy,evalenv,out,'after') if evalenv else [];final=digest(policy)
    result={'complete':True,'backend':'MooreThreads/mujoco_warp_musa','random_init_lineage':lineage,
        'steps_this_round':total,'steps_total':total+prior_steps,'optimizer_updates_this_round':updates,
        'training_seconds':training_seconds,'transitions_per_second':total/training_seconds,
        'before_sha256':initial,'after_sha256':final,'parameters_changed':initial!=final,
        'pretrained_reference_module_loaded':False,'evaluation_worlds':a.eval_worlds,
        'cpu_mj_step_calls':cpu_calls,'gradient_devices':row['gradient_devices'],
        'adam_step_counters':sorted({int(s['step'].item()) for s in optimizer.state.values()}),
        'walking_10s_episodes_passed':sum(e['walking_10s_passed'] for e in after),
        'before_evaluation':before,'after_evaluation':after,'environment_profile':env.profile}
    if a.separate_eval:
        result.update(evaluation_worlds=0,evaluation_note='separate process, see results/',walking_10s_episodes_passed=None)
    dump(out/'result.json',result);print(json.dumps(result),flush=True)
    assert initial!=final and cpu_calls==0

if __name__=='__main__':main()
