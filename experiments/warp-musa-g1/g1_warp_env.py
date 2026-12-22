"""G1 task with real Warp-MUSA physics and a GPU tensor interface."""
import time
from pathlib import Path
import numpy as np
import torch
import torch_musa
import mujoco
import mujoco_warp as mjw
import warp as wp
from g1_scratch_recipe import LEG_RULES, recipe_rules, task_reward

@wp.kernel
def set_keyframe(mask:wp.array(dtype=wp.bool), noise:wp.array2d(dtype=wp.float32),
                 home:wp.array(dtype=wp.float32), home_ctrl:wp.array(dtype=wp.float32),
                 qpos:wp.array2d(dtype=wp.float32), ctrl:wp.array2d(dtype=wp.float32)):
    world,j=wp.tid()
    if mask[world]:
        qpos[world,j]=home[j]+noise[world,j]
        if j<29:ctrl[world,j]=home_ctrl[j]


class G1WarpEnv:
    def __init__(self, model_path, worlds=256, seed=125, recipe='legged12-v3', speed=.4, graph=True,reset_graph=False):
        torch.zeros(1, device='musa:0'); torch.musa.synchronize()
        wp.init(); wp.set_device('musa:0')
        self.worlds=worlds; self.recipe=recipe; self.speed=speed; self.rules=recipe_rules(recipe)
        self.rng=np.random.default_rng(seed); self.dt=.02
        self.cpu_model=mujoco.MjModel.from_xml_path(str(model_path))
        cm=self.cpu_model; cd=mujoco.MjData(cm); mujoco.mj_resetDataKeyframe(cm,cd,0)
        assert (cm.nq,cm.nv,cm.nu)==(36,35,29)
        kp=np.asarray(LEG_RULES['leg_kp']); kd=np.asarray(LEG_RULES['leg_kd'])
        cm.actuator_gainprm[:12,0]=kp; cm.actuator_biasprm[:12,1]=-kp; cm.actuator_biasprm[:12,2]=-kd
        for i in range(12):cm.dof_damping[cm.jnt_dofadr[cm.actuator_trnid[i,0]]]=0
        mujoco.mj_forward(cm,cd); cd.qacc_warmstart[:]=cd.qacc
        self.substeps=round(self.dt/cm.opt.timestep)
        assert abs(self.substeps*cm.opt.timestep-self.dt)<1e-8
        self.m=mjw.put_model(cm); self.d=mjw.put_data(cm,cd,nworld=worlds,nconmax=128,njmax=512)
        for name in ['qpos','qvel','ctrl','time','sensordata','site_xpos','site_xmat']:
            setattr(self,name,wp.to_torch(getattr(self.d,name)))
        assert self.qpos.device.type=='musa' and self.qpos.data_ptr()==self.d.qpos.ptr
        self.home=torch.tensor(cd.qpos,device='musa',dtype=torch.float32)
        self.home_ctrl=torch.tensor(cd.ctrl,device='musa',dtype=torch.float32)
        self.low=torch.tensor(cm.actuator_ctrlrange[:,0],device='musa',dtype=torch.float32)
        self.high=torch.tensor(cm.actuator_ctrlrange[:,1],device='musa',dtype=torch.float32)
        self.imu=cm.site('imu_in_pelvis').id
        self.feet=[cm.site('left_foot').id,cm.site('right_foot').id]
        self.linadr=int(cm.sensor_adr[cm.sensor('local_linvel_pelvis').id])
        self.gyroadr=int(cm.sensor_adr[cm.sensor('gyro_pelvis').id])
        self.commands=torch.tensor([speed,0,0],device='musa').repeat(worlds,1)
        self.phase=torch.zeros((worlds,2),device='musa')
        self.last_action=torch.zeros((worlds,12),device='musa')
        self.lengths=torch.zeros(worlds,device='musa',dtype=torch.int32)
        self.returns=torch.zeros(worlds,device='musa')
        self.air_time=torch.zeros((worlds,2),device='musa')
        self.previous_feet=torch.zeros((worlds,2,3),device='musa')
        self.support=torch.zeros(worlds,device='musa',dtype=torch.int32)
        self.alternations=torch.zeros(worlds,device='musa',dtype=torch.int32)
        self.graph=None; self.reset_graph=None
        self._reset_mask=wp.zeros(worlds,dtype=wp.bool,device='musa:0')
        self._reset_mask_t=wp.to_torch(self._reset_mask)
        self._reset_noise=wp.zeros((worlds,36),dtype=wp.float32,device='musa:0')
        self._reset_noise_t=wp.to_torch(self._reset_noise)
        self._home_wp=wp.array(cd.qpos.astype(np.float32),device='musa:0')
        self._ctrl_wp=wp.array(cd.ctrl.astype(np.float32),device='musa:0')
        self.profile={'control_steps':0,'physics_seconds':0.,'reset_seconds':0.}
        self.cpu_mj_step_calls=0
        self.reset(torch.ones(worlds,device='musa',dtype=torch.bool))
        if graph:
            # Compile outside capture, then capture exactly one control interval.
            for _ in range(self.substeps):mjw.step(self.m,self.d)
            wp.synchronize()
            with wp.ScopedCapture(device='musa:0') as capture:
                for _ in range(self.substeps):mjw.step(self.m,self.d)
            self.graph=capture.graph
            self.reset(torch.ones(worlds,device='musa',dtype=torch.bool))
        if reset_graph:
            self._reset_mask_t.fill_(True);self._reset_noise_t.zero_();torch.musa.synchronize()
            def reset_launch():
                mjw.reset_data(self.m,self.d,reset=self._reset_mask)
                wp.launch(set_keyframe,dim=(self.worlds,36),inputs=[self._reset_mask,self._reset_noise,self._home_wp,self._ctrl_wp,self.d.qpos,self.d.ctrl],device='musa:0')
                mjw.forward(self.m,self.d)
            reset_launch();wp.synchronize()
            with wp.ScopedCapture(device='musa:0') as capture:reset_launch()
            self.reset_graph=capture.graph
            self.reset(torch.ones(worlds,device='musa',dtype=torch.bool))

    def observe(self):
        if self.rules.get('heading_weight'):
            w,x,y,z=self.qpos[:,3:7].unbind(1)
            hx=1-2*(y.square()+z.square());hy=2*(w*z+x*y)
            norm=torch.sqrt(hx.square()+hy.square()+1e-8)
            self.commands[:,1]=hy/norm
            self.commands[:,2]=hx/norm-1
        return torch.cat([
            self.sensordata[:,self.linadr:self.linadr+3],
            .25*self.sensordata[:,self.gyroadr:self.gyroadr+3],
            -self.site_xmat[:,self.imu,2,:],self.commands,
            self.qpos[:,7:19]-self.home[7:19],.05*self.qvel[:,6:18],
            self.last_action,torch.cos(self.phase[:,:1]),torch.sin(self.phase[:,:1]),
        ],dim=1).clamp(-100,100)

    def reset(self,mask):
        selected=mask.detach().cpu().numpy().astype(bool)
        if not selected.any():return
        start=time.perf_counter()
        noise=self.rng.uniform(-.005,.005,(int(selected.sum()),36)).astype(np.float32);noise[:,:7]=0
        if self.reset_graph:
            self._reset_mask_t.copy_(mask);self._reset_noise_t.zero_()
            self._reset_noise_t[mask]=torch.tensor(noise,device='musa')
            torch.musa.synchronize();wp.capture_launch(self.reset_graph);wp.synchronize()
        else:
            torch.musa.synchronize()
            mjw.reset_data(self.m,self.d,reset=wp.from_torch(mask)); wp.synchronize()
            self.qpos[mask]=self.home+torch.tensor(noise,device='musa')
            self.qvel[mask]=0;self.ctrl[mask]=self.home_ctrl
            torch.musa.synchronize();mjw.forward(self.m,self.d);wp.synchronize()
        self.phase[mask]=torch.tensor([0,np.pi],device='musa',dtype=torch.float32)
        self.last_action[mask]=0; self.lengths[mask]=0;self.returns[mask]=0
        self.air_time[mask]=0;self.support[mask]=0;self.alternations[mask]=0
        self.previous_feet[mask]=self.site_xpos[mask][:,self.feet,:]
        torch.musa.synchronize()
        self.profile['reset_seconds']+=time.perf_counter()-start

    @torch.no_grad()
    def step(self,action,auto_reset=True,record=False):
        action=action.clamp(-1,1)
        self.ctrl.copy_(self.home_ctrl.repeat(self.worlds,1))
        if getattr(self, 'adapter', None) is None:
            self.ctrl[:,:12].copy_(self.home_ctrl[:12]+.5*action)
        else:
            self.adapter.apply(self, action)
        self.ctrl.copy_(torch.maximum(torch.minimum(self.ctrl,self.high),self.low))
        torch.musa.synchronize();start=time.perf_counter()
        if self.graph:wp.capture_launch(self.graph)
        else:
            for _ in range(self.substeps):mjw.step(self.m,self.d)
        wp.synchronize();self.profile['physics_seconds']+=time.perf_counter()-start
        self.profile['control_steps']+=1
        upright=1-2*(self.qpos[:,4].square()+self.qpos[:,5].square())
        healthy=torch.isfinite(self.qpos).all(1)&torch.isfinite(self.qvel).all(1)
        healthy&=(self.qpos[:,2]>.45)&(self.qpos[:,2]<1.3)&(upright>.7)
        current=self.site_xpos[:,self.feet,:].clone()
        foot_velocity=(current-self.previous_feet)/self.dt
        self.air_time+=self.dt;contact=current[:,:,2]<.01
        landing=(self.air_time-.1).clamp(0,.4)*contact
        reward=task_reward(self.qpos,self.qvel,
            self.sensordata[:,self.linadr:self.linadr+3],self.sensordata[:,self.gyroadr:self.gyroadr+3],
            current,self.phase,self.home,self.speed,healthy,torch,self.recipe,foot_velocity,landing)
        if getattr(self, 'adapter', None) is not None:
            reward=self.adapter.adjust_reward(self, reward, action, current, foot_velocity)
        reward=torch.nan_to_num(reward,nan=-2.,posinf=-2.,neginf=-2.)
        self.air_time[contact]=0;self.previous_feet.copy_(current)
        difference=current[:,0,2]-current[:,1,2]
        support=torch.where(difference>.015,1,torch.where(difference<-.015,-1,0)).int()
        self.alternations+=((support!=0)&(self.support!=0)&(support!=self.support)).int()
        self.support.copy_(torch.where(support!=0,support,self.support))
        self.last_action.copy_(action)
        self.phase.copy_((self.phase+2*np.pi*self.rules['phase_hz']*self.dt+np.pi)%(2*np.pi)-np.pi)
        self.lengths+=1;self.returns+=reward
        terminated=~healthy;truncated=self.lengths>=500;done=terminated|truncated
        # Host episode summaries are collected only for logging; rollout tensors remain on GPU.
        ended=done.detach().cpu().numpy().astype(bool)
        episodes=[]
        if ended.any():
            stats=torch.stack([self.lengths.float(),self.returns,terminated.float(),self.qpos[:,0],self.alternations.float()],1).cpu().numpy()
            for i in np.flatnonzero(ended):
                episodes.append({'environment':int(i),'steps':int(stats[i,0]),
                    'return':float(stats[i,1]),'fell':bool(stats[i,2]),
                    'forward_distance_m':float(stats[i,3]),'foot_alternations':int(stats[i,4])})
        info={'episodes':episodes,'terminated':terminated,'truncated':truncated}
        if record:
            info['state']={name:getattr(self,name).detach().cpu().numpy().copy() for name in ['qpos','qvel','ctrl','time']}
            info['state']['feet']=current.cpu().numpy().copy()
        if auto_reset and ended.any():self.reset(done)
        return self.observe(),reward,done,info
