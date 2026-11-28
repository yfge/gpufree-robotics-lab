"""Native MUSA locomotion with separate random-policy and frozen-actor modes.

Scratch mode does not instantiate or load ReferenceActor. Fine-tune mode keeps
the official actor and learns a residual; that mode cannot meet the scratch goal.
"""
import time
import axinfra as ax
from gymnasium import spaces
import mujoco_warp.musa_api as mjw
import numpy as np
import torch
import torch_musa
from stable_baselines3.common.vec_env import VecEnv
from g1_reference_check import load_reference_model,ReferenceActor
from native_vecenv import NativeMusaVecEnv
from g1_scratch_recipe import load_task_model,select_observation,task_reward,recipe_rules


class G1WalkEnv(NativeMusaVecEnv):
    def __init__(self,worlds=128,speed=.4,residual_scale=.05,random_init=.005,scratch=False,recipe='legacy'):
        self.task='g1';self.render_mode=None;self.speed=speed;self.scale=residual_scale
        self.random_init=random_init;self.scratch=scratch;self.recipe=recipe;self.rng=np.random.default_rng(42)
        if recipe!='legacy' and not scratch:raise ValueError('Scratch recipes never load a pretrained actor')
        if recipe.startswith('legged12-'):self.scale=.5
        torch.zeros(1,device='musa');torch.musa.synchronize();mjw.init()
        self.model,initial=load_task_model(recipe);self.frame_skip=round(.02/self.model.opt.timestep)
        self.initial_qpos=initial.qpos.copy();self.initial_ctrl=initial.ctrl.copy()
        self.actor=None if scratch else ReferenceActor().to('musa')
        with ax.ScopedDevice('musa:0'):
            self.m=mjw.put_model(self.model);self.m.opt.gpufree_host_early_exit=False
            self.d=mjw.put_data(self.model,initial,nworld=worlds,nconmax=128,njmax=512)
            self.qpos=ax.to_torch(self.d.qpos);self.qvel=ax.to_torch(self.d.qvel);self.ctrl=ax.to_torch(self.d.ctrl)
            self.times=ax.to_torch(self.d.time)
            self.sensors=ax.to_torch(self.d.sensordata);self.sites=ax.to_torch(self.d.site_xpos)
            self.rotations=ax.to_torch(self.d.site_xmat)
        self.imu=self.model.site('imu_in_pelvis').id
        self.feet=[self.model.site('left_foot').id,self.model.site('right_foot').id]
        self.linadr=int(self.model.sensor_adr[self.model.sensor('local_linvel_pelvis').id])
        self.gyroadr=int(self.model.sensor_adr[self.model.sensor('gyro_pelvis').id])
        self.home=torch.tensor(initial.qpos,device='musa',dtype=torch.float32)
        self.home_ctrl=torch.tensor(initial.ctrl,device='musa',dtype=torch.float32)
        self.low=torch.tensor(self.model.actuator_ctrlrange[:,0],device='musa',dtype=torch.float32)
        self.high=torch.tensor(self.model.actuator_ctrlrange[:,1],device='musa',dtype=torch.float32)
        self.commands=torch.tensor([speed,0,0],device='musa',dtype=torch.float32).repeat(worlds,1)
        self.phase=torch.tensor([0,np.pi],device='musa',dtype=torch.float32).repeat(worlds,1)
        self.action_count=12 if scratch else 29
        self.last_actions=torch.zeros((worlds,29),device='musa')
        self.last_residual=torch.zeros((worlds,self.action_count),device='musa')
        self.support=torch.zeros(worlds,device='musa',dtype=torch.int32)
        self.alternations=torch.zeros(worlds,device='musa',dtype=torch.int32)
        self.previous_feet=torch.zeros((worlds,2,3),device='musa')
        self.air_time=torch.zeros((worlds,2),device='musa');self.rules=recipe_rules(recipe)
        self.lengths=np.zeros(worlds,np.int64);self.returns=np.zeros(worlds,np.float64)
        self.actions=np.zeros((worlds,self.action_count),np.float32)
        self.start_x=np.zeros(worlds,np.float64)
        self.graph=None;self.clear_profile()
        self.observation_count=50 if recipe.startswith('legged12-') else 103
        VecEnv.__init__(self,worlds,spaces.Box(-np.inf,np.inf,(self.observation_count,),np.float32),spaces.Box(-1,1,(self.action_count,),np.float32))

    def observation_tensor(self):
        gravity=-self.rotations[:,self.imu,2,:]
        obs=torch.cat([self.sensors[:,self.linadr:self.linadr+3],self.sensors[:,self.gyroadr:self.gyroadr+3],
                          gravity,self.commands,self.qpos[:,7:]-self.home[7:],self.qvel[:,6:],
                          self.last_actions,torch.cos(self.phase),torch.sin(self.phase)],dim=1)
        if self.scratch:
            obs=obs.clone();obs[:,3:6]*=.25;obs[:,41:70]*=.05
        if self.recipe.startswith('legged12-'):obs=select_observation(obs,torch)
        return obs

    def simulation_times(self):return self.times.detach().cpu().numpy().copy()

    def reset_selected(self,selected):
        selected=np.asarray(selected,dtype=bool)
        if not selected.any():return
        mask=torch.tensor(selected,device='musa');torch.musa.synchronize()
        with ax.ScopedDevice('musa:0'):mjw.reset_data(self.m,self.d,reset=ax.from_torch(mask))
        ax.synchronize()
        noise=self.rng.uniform(-self.random_init,self.random_init,(int(selected.sum()),self.model.nq)).astype(np.float32)
        noise[:,:7]=0
        self.qpos[mask]=self.home+torch.from_numpy(noise).to('musa');self.qvel[mask]=0
        self.ctrl[mask]=self.home_ctrl;self.phase[mask]=torch.tensor([0,np.pi],device='musa',dtype=torch.float32)
        self.last_actions[mask]=0;self.last_residual[mask]=0
        self.support[mask]=0;self.alternations[mask]=0
        self.lengths[selected]=0;self.returns[selected]=0;self.start_x[selected]=0
        torch.musa.synchronize()
        with ax.ScopedDevice('musa:0'):mjw.forward(self.m,self.d)
        ax.synchronize()
        self.previous_feet[mask]=self.sites[mask][:,self.feet,:]
        self.air_time[mask]=0

    def step_wait(self):
        started=time.perf_counter();residual=torch.tensor(self.actions,device='musa').clamp(-1,1)
        with torch.no_grad():
            base=torch.zeros((self.num_envs,29),device='musa') if self.scratch else self.actor(self.observation_tensor())
        action=base.clone()
        action[:,:self.action_count]+=(self.scale/.5)*residual
        self.ctrl.copy_((self.home_ctrl+.5*action).clamp(self.low,self.high))
        torch.musa.synchronize();physics_started=time.perf_counter()
        with ax.ScopedDevice('musa:0'):
            for _ in range(self.frame_skip):mjw.step(self.m,self.d)
        ax.synchronize();physics_finished=time.perf_counter()
        upright=1-2*(self.qpos[:,4].square()+self.qpos[:,5].square())
        healthy=torch.isfinite(self.qpos).all(dim=1)&torch.isfinite(self.qvel).all(dim=1)
        healthy=healthy&(self.qpos[:,2]>.45)&(self.qpos[:,2]<1.3)&(upright>.7)
        foot_difference=self.sites[:,self.feet[0],2]-self.sites[:,self.feet[1],2]
        support=torch.where(foot_difference>.015,1,torch.where(foot_difference<-.015,-1,0)).to(torch.int32)
        self.alternations+=((support!=0)&(self.support!=0)&(support!=self.support)).to(torch.int32)
        self.support.copy_(torch.where(support!=0,support,self.support))
        velocity=self.sensors[:,self.linadr:self.linadr+3];gyro=self.sensors[:,self.gyroadr:self.gyroadr+3]
        reward=(1+2*torch.exp(-(velocity[:,0]-self.speed).square()/.04)
                +.5*torch.exp(-gyro[:,2].square()/.25)-2*(1-upright)
                -.5*velocity[:,1:].square().sum(dim=1)-.1*gyro[:,:2].square().sum(dim=1)
                -.02*residual.square().sum(dim=1)-.02*(residual-self.last_residual).square().sum(dim=1)
                -5*(~healthy).float())
        if self.scratch:
            desired=.035+.07*torch.clamp(torch.sin(self.phase),min=0)
            foot_height=self.sites[:,self.feet,2]
            reward+=.75*torch.exp(-(foot_height-desired).square().sum(dim=1)/.005)*(self.speed>.05)
            reward-=.5*(self.qpos[:,[8,9,14,15]]-self.home[[8,9,14,15]]).square().sum(dim=1)
            reward-=5*(self.qpos[:,2]-.75).square()
        if self.recipe.startswith('legged12-'):
            current_feet=self.sites[:,self.feet,:]
            foot_velocity=(current_feet-self.previous_feet)/.02
            self.air_time+=.02;contact=current_feet[:,:,2]<.01
            landing=(self.air_time-.1).clamp(min=0,max=.4)*contact
            reward=task_reward(self.qpos,self.qvel,velocity,gyro,current_feet,self.phase,self.home,self.speed,healthy,torch,self.recipe,foot_velocity,landing)
            self.air_time[contact]=0
            self.previous_feet.copy_(current_feet)
        self.last_actions.copy_(action);self.last_residual.copy_(residual)
        self.phase.copy_((self.phase+2*np.pi*self.rules['phase_hz']*.02+np.pi)%(2*np.pi)-np.pi)
        obs=self.observation_tensor().cpu().numpy().astype(np.float32)
        rewards=reward.cpu().numpy().astype(np.float32);terminated=(~healthy).cpu().numpy()
        self.lengths+=1;self.returns+=rewards;truncated=self.lengths>=500;done=terminated|truncated
        infos=[]
        for i in range(self.num_envs):
            info={'TimeLimit.truncated':bool(truncated[i] and not terminated[i]),'physics':'native MUSA'}
            if done[i]:
                q=self.qpos[i].cpu().numpy().copy()
                info.update(terminal_observation=obs[i].copy(),terminal_qpos=q,
                            terminal_qvel=self.qvel[i].cpu().numpy().copy(),
                            terminal_ctrl=self.ctrl[i].cpu().numpy().copy(),
                            terminal_feet=self.sites[i,self.feet,:].cpu().numpy().copy(),
                            terminal_simulation_time=float(self.times[i].item()),
                            episode={'r':float(self.returns[i]),'l':int(self.lengths[i])},
                            forward_distance_m=float(q[0]-self.start_x[i]),fell=bool(terminated[i]),
                            foot_alternations=int(self.alternations[i].item()))
            infos.append(info)
        reset_started=time.perf_counter();self.reset_selected(done)
        if done.any():obs=self.observation_tensor().cpu().numpy().astype(np.float32)
        finished=time.perf_counter();self.profile['vector_steps']+=1
        self.profile['action_upload_and_control_s']+=physics_started-started
        self.profile['native_dispatch_and_sync_s']+=physics_finished-physics_started
        self.profile['reward_observation_and_download_s']+=reset_started-physics_finished
        self.profile['terminal_reset_s']+=finished-reset_started
        self.profile['total_vecenv_step_s']+=finished-started
        return obs,rewards,done,infos
