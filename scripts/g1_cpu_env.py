"""Persistent CPU MuJoCo rollout states; PPO inference/backprop remain on MUSA.

This backend never labels CPU integration as GPU physics. Each worker advances
its own MjData via the C nstep loop while sharing a read-only MjModel.
"""
from concurrent.futures import ThreadPoolExecutor
import time
from gymnasium import spaces
import mujoco
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv
from g1_scratch_recipe import load_task_model,select_observation,task_reward,recipe_rules

class G1CpuEnv(VecEnv):
    def __init__(self,worlds=128,speed=.4,residual_scale=.5,random_init=.005,scratch=True,recipe='legged12-v1'):
        if not scratch:raise ValueError('CPU rollout experiment is restricted to random-initialized policies')
        self.task='g1';self.render_mode=None;self.recipe=recipe;self.speed=speed;self.scratch=True;self.actor=None
        self.scale=.5 if recipe.startswith('legged12-') else residual_scale
        self.random_init=random_init;self.rng=np.random.default_rng(42)
        self.model,initial=load_task_model(recipe);m=self.model
        self.initial_qpos=initial.qpos.copy();self.initial_ctrl=initial.ctrl.copy();self.frame_skip=round(.02/m.opt.timestep)
        self.datas=[mujoco.MjData(m) for _ in range(worlds)]
        self.workers=min(worlds,16);self.pool=ThreadPoolExecutor(max_workers=self.workers)
        self.home=torch.tensor(self.initial_qpos,dtype=torch.float32);self.home_ctrl=torch.tensor(self.initial_ctrl,dtype=torch.float32)
        self.imu=m.site('imu_in_pelvis').id;self.feet=[m.site('left_foot').id,m.site('right_foot').id]
        self.linadr=int(m.sensor_adr[m.sensor('local_linvel_pelvis').id]);self.gyroadr=int(m.sensor_adr[m.sensor('gyro_pelvis').id])
        self._qp=np.empty((worlds,m.nq),np.float32);self._qv=np.empty((worlds,m.nv),np.float32)
        self._sites=np.empty((worlds,m.nsite,3),np.float32);self._rot=np.empty((worlds,3,3),np.float32)
        self._sensor=np.empty((worlds,m.nsensordata),np.float32);self._ctrl=np.empty((worlds,m.nu),np.float32)
        self.qpos=torch.from_numpy(self._qp);self.qvel=torch.from_numpy(self._qv);self.sites=torch.from_numpy(self._sites);self.ctrl=torch.from_numpy(self._ctrl)
        self.last_actions=np.zeros((worlds,29),np.float32);self.last_residual=np.zeros((worlds,12),np.float32)
        self.phase=np.tile(np.array([0,np.pi],np.float32),(worlds,1));self.commands=np.tile(np.array([speed,0,0],np.float32),(worlds,1))
        self.lengths=np.zeros(worlds,np.int64);self.returns=np.zeros(worlds,np.float64);self.support=np.zeros(worlds,np.int32);self.alternations=np.zeros(worlds,np.int32)
        self.previous_feet=np.zeros((worlds,2,3),np.float32)
        self.air_time=np.zeros((worlds,2),np.float32);self.rules=recipe_rules(recipe)
        self.action_count=12;self.observation_count=50 if recipe.startswith('legged12-') else 103
        self.actions=np.zeros((worlds,12),np.float32);self.clear_profile()
        super().__init__(worlds,spaces.Box(-np.inf,np.inf,(self.observation_count,),np.float32),spaces.Box(-1,1,(12,),np.float32))

    def clear_profile(self):
        self.profile={'vector_steps':0,'cpu_physics_dispatch_s':0.,'observation_reward_reset_s':0.,'total_vecenv_step_s':0.,'cpu_workers':self.workers}

    def refresh(self):
        for i,d in enumerate(self.datas):
            self._qp[i]=d.qpos;self._qv[i]=d.qvel;self._sites[i]=d.site_xpos
            self._rot[i]=d.site_xmat[self.imu].reshape(3,3);self._sensor[i]=d.sensordata;self._ctrl[i]=d.ctrl

    def observation_numpy(self):
        obs=np.concatenate([self._sensor[:,self.linadr:self.linadr+3],self._sensor[:,self.gyroadr:self.gyroadr+3],
                            -self._rot[:,2,:],self.commands,self._qp[:,7:]-self.initial_qpos[7:],self._qv[:,6:],
                            self.last_actions,np.cos(self.phase),np.sin(self.phase)],axis=1).astype(np.float32)
        obs[:,3:6]*=.25;obs[:,41:70]*=.05
        return select_observation(obs,np) if self.recipe.startswith('legged12-') else obs

    def simulation_times(self):return np.array([d.time for d in self.datas])

    def reset_selected(self,selected):
        selected=np.asarray(selected,dtype=bool);indices=np.flatnonzero(selected)
        if not len(indices):return
        noise=self.rng.uniform(-self.random_init,self.random_init,(len(indices),self.model.nq));noise[:,:7]=0
        for j,i in enumerate(indices):
            d=self.datas[i];mujoco.mj_resetData(self.model,d);d.qpos[:]=self.initial_qpos+noise[j];d.qvel[:]=0;d.ctrl[:]=self.initial_ctrl
            mujoco.mj_forward(self.model,d)
        self.last_actions[selected]=0;self.last_residual[selected]=0;self.phase[selected]=[0,np.pi]
        self.lengths[selected]=0;self.returns[selected]=0;self.support[selected]=0;self.alternations[selected]=0
        self.refresh()
        self.previous_feet[selected]=self._sites[selected][:,self.feet,:]
        self.air_time[selected]=0

    def reset(self):
        if self._seeds[0] is not None:self.rng=np.random.default_rng(self._seeds[0])
        self.reset_selected(np.ones(self.num_envs,dtype=bool));self._reset_seeds();self._reset_options()
        return self.observation_numpy()

    def step_async(self,actions):self.actions=np.asarray(actions,np.float32)

    def step_wait(self):
        started=time.perf_counter();residual=np.clip(self.actions,-1,1)
        action=np.zeros((self.num_envs,29),np.float32);action[:,:12]=(self.scale/.5)*residual
        controls=np.clip(self.initial_ctrl+.5*action,self.model.actuator_ctrlrange[:,0],self.model.actuator_ctrlrange[:,1])
        previous_time=np.array([d.time for d in self.datas])
        def advance(i):
            self.datas[i].ctrl[:]=controls[i]
            mujoco.mj_step(self.model,self.datas[i],nstep=self.frame_skip)
        physics_started=time.perf_counter();list(self.pool.map(advance,range(self.num_envs)));physics_finished=time.perf_counter()
        self.refresh();q=self._qp;v=self._qv;up=1-2*(q[:,4]**2+q[:,5]**2)
        healthy=np.isfinite(q).all(1)&np.isfinite(v).all(1)&(q[:,2]>.45)&(q[:,2]<1.3)&(up>.7)
        time_valid=np.abs(np.array([d.time for d in self.datas])-previous_time-.02)<1e-9
        healthy&=time_valid
        foot=self._sites[:,self.feet,:];diff=foot[:,0,2]-foot[:,1,2];support=np.where(diff>.015,1,np.where(diff<-.015,-1,0))
        self.alternations+=((support!=0)&(self.support!=0)&(support!=self.support));self.support=np.where(support!=0,support,self.support)
        velocity=self._sensor[:,self.linadr:self.linadr+3];gyro=self._sensor[:,self.gyroadr:self.gyroadr+3]
        if self.recipe.startswith('legged12-'):
            self.air_time+=.02;contact=foot[:,:,2]<.01
            landing=np.clip(self.air_time-.1,0,.4)*contact
            rewards=task_reward(q,v,velocity,gyro,foot,self.phase,self.initial_qpos,self.speed,healthy,np,self.recipe,(foot-self.previous_feet)/.02,landing)
            self.air_time[contact]=0
            self.previous_feet[:]=foot
        else:
            rewards=(1+2*np.exp(-(velocity[:,0]-self.speed)**2/.04)+.5*np.exp(-gyro[:,2]**2/.25)-2*(1-up)
                     -.5*(velocity[:,1:]**2).sum(1)-.1*(gyro[:,:2]**2).sum(1)-.02*(residual**2).sum(1)
                     -.02*((residual-self.last_residual)**2).sum(1)-5*(~healthy))
            desired=.035+.07*np.maximum(np.sin(self.phase),0)
            rewards+=.75*np.exp(-((foot[:,:,2]-desired)**2).sum(1)/.005)*(self.speed>.05)
            rewards-=.5*((q[:,[8,9,14,15]]-self.initial_qpos[[8,9,14,15]])**2).sum(1)+5*(q[:,2]-.75)**2
        self.last_actions[:]=action;self.last_residual[:]=residual;self.phase[:]=(self.phase+2*np.pi*self.rules['phase_hz']*.02+np.pi)%(2*np.pi)-np.pi
        self.lengths+=1;self.returns+=rewards;terminated=~healthy;truncated=self.lengths>=500;done=terminated|truncated
        obs=self.observation_numpy();infos=[]
        for i in range(self.num_envs):
            info={'TimeLimit.truncated':bool(truncated[i] and not terminated[i]),'physics':'CPU MuJoCo'}
            if done[i]:info.update(terminal_observation=obs[i].copy(),terminal_qpos=q[i].copy(),terminal_qvel=v[i].copy(),
                                   terminal_ctrl=self._ctrl[i].copy(),terminal_feet=foot[i].copy(),
                                   terminal_simulation_time=float(self.datas[i].time),
                                   episode={'r':float(self.returns[i]),'l':int(self.lengths[i])},forward_distance_m=float(q[i,0]),
                                   fell=bool(terminated[i]),foot_alternations=int(self.alternations[i]))
            infos.append(info)
        if done.any():self.reset_selected(done);obs=self.observation_numpy()
        finished=time.perf_counter();self.profile['vector_steps']+=1
        self.profile['cpu_physics_dispatch_s']+=physics_finished-physics_started
        self.profile['observation_reward_reset_s']+=finished-physics_finished
        self.profile['total_vecenv_step_s']+=finished-started
        return obs,rewards.astype(np.float32),done,infos

    def get_attr(self,name,indices=None):return [getattr(self,name) for _ in self._get_indices(indices)]
    def set_attr(self,name,value,indices=None):setattr(self,name,value)
    def env_method(self,method_name,*args,indices=None,**kwargs):return [getattr(self,method_name)(*args,**kwargs) for _ in self._get_indices(indices)]
    def env_is_wrapped(self,wrapper_class,indices=None):return [False for _ in self._get_indices(indices)]
    def close(self):self.pool.shutdown(wait=True)
