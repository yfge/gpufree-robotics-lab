"""Explicit, untrained locomotion task settings shared by CPU and MUSA physics."""
import numpy as np
from pathlib import Path

LEG_RULES={
    'id':'legged12-v1','source_model':'locked Menagerie unitree_g1/scene_mjx.xml',
    'actions':12,'observations':50,'action_scale_rad':.5,'control_dt':.02,
    'leg_kp':[100,100,100,150,40,40]*2,'leg_kd':[2,2,2,4,2,2]*2,
    'kd_location':'actuator velocity bias; passive leg damping zero',
    'reward_scale':.02,'tracking_sigma':.25,'termination_cost':100,
    'foot_swing_height':.10,'phase_hz':1.5,'pretrained_actor':False,
}

def recipe_rules(recipe):
    rule={**LEG_RULES,'id':recipe}
    if recipe=='legged12-v2':
        rule.update(foot_swing_height=.06,tracking_sigma=.06,foot_phase_weight=2.,foot_phase_sigma=.0016,
                    low_foot_slip_weight=3.,low_foot_height=.015,yaw_reward_zero_centered=True)
    if recipe in ('legged12-v3','legged12-v4','legged12-v5','legged12-v6','legged12-v7'):
        rule.update(foot_swing_height=.06,tracking_sigma=.16,phase_hz=1.,
                    foot_phase_form='linear swing clearance plus stance height',foot_phase_weight=2.,
                    low_foot_slip_weight=.5,low_foot_height=.01,feet_air_time_weight=4.,
                    air_time_threshold=.1,air_time_cap=.4)
    if recipe in ('legged12-v4','legged12-v6','legged12-v7'):
        rule.update(foot_swing_height=.05,phase_hz=.8,foot_phase_weight=10.,
                    pelvis_lateral_target_amplitude=.07,pelvis_lateral_weight=5.,
                    pelvis_lateral_sigma=.0036)
    if recipe=='legged12-v5':
        rule.update(tracking_weight=3.,foot_phase_velocity_gate_mps=.2,
                    yaw_reward_zero_centered=True,air_time_velocity_gate=True,
                    adjustment_reason='Standing earned stance-phase reward. Gate gait bonuses by real forward velocity and strengthen velocity tracking.')
    if recipe in ('legged12-v6','legged12-v7'):
        rule.update(tracking_weight=10.,forward_progress_weight=2.,yaw_reward_zero_centered=True,
                    adjustment_reason='r07 learned 15 foot alternations but only 0.05-0.15m forward in 10s. Preserve the learned v4 gait objective; increase forward speed tracking 10x and add bounded forward velocity reward. No action reference or override.')
    if recipe=='legged12-v7':
        rule.update(heading_weight=5.,velocity_frame='world',
                    observation_layout='50: command_y and command_yaw replaced by sin(yaw), cos(yaw)-1; fixed world +X target',
                    adjustment_reason='Independent r10m trajectory showed yaw -2.85rad by10s. Add heading feedback to formerly constant command channels and penalize heading error; velocity reward uses world frame. No action override.')
    return rule

def load_task_model(recipe):
    if recipe=='legacy':
        from g1_reference_check import load_reference_model
        return load_reference_model()
    if recipe not in ('legged12-v1','legged12-v2','legged12-v3','legged12-v4','legged12-v5','legged12-v6','legged12-v7'):raise ValueError(recipe)
    import mujoco
    path=Path(__file__).resolve().parents[1]/'reference/sources/menagerie/unitree_g1/scene_mjx.xml'
    model=mujoco.MjModel.from_xml_path(str(path));data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,0)
    assert (model.nq,model.nv,model.nu)==(36,35,29)
    assert all(model.jnt_dofadr[model.actuator_trnid[i,0]]==6+i for i in range(12))
    kp=np.asarray(LEG_RULES['leg_kp']);kd=np.asarray(LEG_RULES['leg_kd'])
    model.actuator_gainprm[:12,0]=kp;model.actuator_biasprm[:12,1]=-kp;model.actuator_biasprm[:12,2]=-kd
    for i in range(12):model.dof_damping[model.jnt_dofadr[model.actuator_trnid[i,0]]]=0
    mujoco.mj_forward(model,data);data.qacc_warmstart[:]=data.qacc
    return model,data

def select_observation(raw,xp):
    pieces=[raw[:,:12],raw[:,12:24],raw[:,41:53],raw[:,70:82],raw[:,[99,101]]]
    return xp.concatenate(pieces,axis=1) if xp is np else xp.cat(pieces,dim=1)

def task_reward(qpos,qvel,velocity,gyro,foot_positions,phase,home,speed,healthy,xp,variant='legged12-v1',foot_velocity=None,landing_air_time=None):
    up=1-2*(qpos[:,4]*qpos[:,4]+qpos[:,5]*qpos[:,5])
    rule=recipe_rules(variant)
    target_velocity=qvel[:,:3] if rule.get('velocity_frame')=='world' else velocity
    error_x=target_velocity[:,0]-speed
    swing=xp.sin(phase)
    swing=xp.maximum(swing,0) if xp is np else xp.clamp(swing,min=0)
    desired=rule['foot_swing_height']*swing
    foot_error=foot_positions[:,:,2]-desired
    delta=qpos[:,7:19]-home[7:19]
    hip_delta=qpos[:,[8,9,14,15]]-home[[8,9,14,15]]
    reward=(rule.get('tracking_weight',1.)*xp.exp(-(error_x*error_x+target_velocity[:,1]*target_velocity[:,1])/rule['tracking_sigma'])
            +.75*(xp.exp(-gyro[:,2]*gyro[:,2]/.25)-(1 if rule.get('yaw_reward_zero_centered') else 0))
            -.15*(gyro[:,:2]*gyro[:,:2]).sum(1)-2*(1-up)
            +rule.get('foot_phase_weight',1.)*xp.exp(-(foot_error*foot_error).sum(1)/rule.get('foot_phase_sigma',.01))
            -.1*(delta*delta).sum(1)-.25*xp.abs(hip_delta).sum(1)
            -.001*(qvel[:,6:18]*qvel[:,6:18]).sum(1)-100*(~healthy))
    if variant in ('legged12-v3','legged12-v4','legged12-v5','legged12-v6','legged12-v7'):
        z=foot_positions[:,:,2]
        clearance=xp.clip(z/rule['foot_swing_height'],0,1) if xp is np else xp.clamp(z/rule['foot_swing_height'],min=0,max=1)
        swing_mask=xp.sin(phase)>0
        phase_score=(clearance*swing_mask+xp.exp(-z*z/.0001)*(~swing_mask)).sum(1)
        reward-=rule['foot_phase_weight']*xp.exp(-(foot_error*foot_error).sum(1)/rule.get('foot_phase_sigma',.01))
        gate=1.
        if variant=='legged12-v5':
            gate=xp.clip(velocity[:,0]/rule['foot_phase_velocity_gate_mps'],0,1) if xp is np else xp.clamp(velocity[:,0]/rule['foot_phase_velocity_gate_mps'],0,1)
        reward+=rule['foot_phase_weight']*phase_score*gate
        assert landing_air_time is not None
        reward+=rule['feet_air_time_weight']*landing_air_time.sum(1)*gate
        if variant in ('legged12-v4','legged12-v6','legged12-v7'):
            lateral_target=foot_positions[:,:,1].mean(1)-rule['pelvis_lateral_target_amplitude']*xp.sin(phase[:,0])
            reward+=rule['pelvis_lateral_weight']*xp.exp(-(qpos[:,1]-lateral_target)**2/rule['pelvis_lateral_sigma'])
    if variant in ('legged12-v6','legged12-v7'):
        forward=xp.clip(target_velocity[:,0],-.5,.5) if xp is np else xp.clamp(target_velocity[:,0],min=-.5,max=.5)
        reward+=rule['forward_progress_weight']*forward
    if variant=='legged12-v7':
        heading_x=1-2*(qpos[:,5]*qpos[:,5]+qpos[:,6]*qpos[:,6])
        heading_y=2*(qpos[:,3]*qpos[:,6]+qpos[:,4]*qpos[:,5])
        heading_cos=heading_x/xp.sqrt(heading_x*heading_x+heading_y*heading_y+1e-8)
        reward+=rule['heading_weight']*(heading_cos-1)
    if variant in ('legged12-v2','legged12-v3','legged12-v4','legged12-v5','legged12-v6','legged12-v7'):
        assert foot_velocity is not None
        low=foot_positions[:,:,2]<rule['low_foot_height']
        slip=(foot_velocity[:,:,:2]*foot_velocity[:,:,:2]).sum(2)
        reward-=rule['low_foot_slip_weight']*(slip*low).sum(1)
    return .02*reward
