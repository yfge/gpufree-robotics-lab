"""Official walking policy parity/transfer check. This is inference, not training."""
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

ROOT=Path(__file__).resolve().parents[1]


def load_reference_model():
    directory=ROOT/'reference/playground-g1'
    assets={p.name:p.read_bytes() for p in directory.glob('*.xml')}
    assets.update({p.name:p.read_bytes() for p in (ROOT/'reference/sources/menagerie/unitree_g1/assets').iterdir() if p.is_file()})
    # The official asset loader also keys meshes by basename. Strip the original
    # checkout-relative mesh prefix, retaining identical mesh bytes/geometry.
    xml=assets['g1_mjx_feetonly.xml'].decode()
    prefix='../../../../../mujoco_menagerie/unitree_g1/assets/'
    assets['g1_mjx_feetonly.xml']=xml.replace(prefix,'').encode()
    m=mujoco.MjModel.from_xml_string(assets['scene_mjx_feetonly_flat_terrain.xml'].decode(),assets=assets)
    d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,1);mujoco.mj_forward(m,d)
    d.qacc_warmstart[:]=d.qacc
    return m,d


class ReferenceActor(torch.nn.Module):
    """Exact Torch implementation of this locked official ONNX actor."""
    def __init__(self):
        super().__init__()
        import onnx
        from onnx import numpy_helper
        path=ROOT/'reference/playground-g1/g1_policy.onnx'
        graph=onnx.load(path).graph
        expected=['Sub','Mul','Gemm','Sigmoid','Mul','Gemm','Sigmoid','Mul','Gemm','Sigmoid','Mul','Gemm','Split','Tanh']
        assert [n.op_type for n in graph.node]==expected
        values={v.name:numpy_helper.to_array(v).copy() for v in graph.initializer}
        self.register_buffer('mean',torch.from_numpy(values[graph.node[0].input[1]]))
        self.register_buffer('invstd',torch.from_numpy(values[graph.node[1].input[1]]))
        self.layers=torch.nn.ModuleList()
        for node in graph.node:
            if node.op_type!='Gemm':continue
            attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
            assert attrs.get('transA',0)==0 and attrs.get('transB',0)==0
            assert attrs.get('alpha',1)==1 and attrs.get('beta',1)==1
            w=values[node.input[1]];b=values[node.input[2]]
            layer=torch.nn.Linear(w.shape[0],w.shape[1])
            with torch.no_grad():layer.weight.copy_(torch.from_numpy(w.T.copy()));layer.bias.copy_(torch.from_numpy(b))
            self.layers.append(layer)
        self.eval().requires_grad_(False)

    def forward(self,obs):
        x=(obs-self.mean)*self.invstd
        for layer in self.layers[:-1]:x=torch.nn.functional.silu(layer(x))
        return torch.tanh(self.layers[-1](x)[...,:29])


def reference_obs(m,d,last,phase,command):
    rotation=d.site_xmat[m.site('imu_in_pelvis').id].reshape(3,3)
    return np.concatenate([d.sensor('local_linvel_pelvis').data,d.sensor('gyro_pelvis').data,
                           rotation.T@np.array([0,0,-1]),command,
                           d.qpos[7:]-m.keyframe('knees_bent').qpos[7:],d.qvel[6:],last,
                           np.cos(phase),np.sin(phase)]).astype(np.float32)


def main():
    import onnxruntime as ort
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['cpu','musa'],required=True)
    p.add_argument('--seconds',type=float,default=10);p.add_argument('--speed',type=float,default=.4)
    p.add_argument('--out',required=True);p.add_argument('--video',action='store_true')
    a=p.parse_args();out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False)
    (out/'code').mkdir();shutil.copy2(__file__,out/'code'/Path(__file__).name)
    (out/'arguments.json').write_text(json.dumps(vars(a),indent=2))
    shutil.copy2(ROOT/'reference/playground-g1/reference.lock.json',out/'upstream.lock.json')
    torch.set_num_threads(1);m,cpu=load_reference_model();dt=.02;substeps=round(dt/m.opt.timestep)
    actor=ReferenceActor();options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    session=ort.InferenceSession(str(ROOT/'reference/playground-g1/g1_policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    rng=np.random.default_rng(42);samples=rng.normal(size=(1,103)).astype(np.float32)
    expected=session.run(None,{'obs':samples})[0]
    parity={'torch_cpu_max_abs_error':float(np.max(np.abs(actor(torch.from_numpy(samples)).detach().numpy()-expected)))}
    assert parity['torch_cpu_max_abs_error']<1e-5
    ax=mjw=native=None
    if a.backend=='musa':
        import torch_musa
        import axinfra as ax
        import mujoco_warp.musa_api as mjw
        torch.zeros(1,device='musa');mjw.init();actor=actor.to('musa')
        actual=actor(torch.from_numpy(samples).to('musa')).cpu().numpy()
        parity['torch_musa_max_abs_error']=float(np.max(np.abs(actual-expected)))
        assert parity['torch_musa_max_abs_error']<1e-4
        with ax.ScopedDevice('musa:0'):
            model=mjw.put_model(m);native=mjw.put_data(m,cpu,nworld=1,nconmax=128,njmax=512)
    phase=np.array([0.,np.pi]);last=np.zeros(29,np.float32);poses=[];rows=[];cmd=np.array([a.speed,0,0]);start=time.perf_counter()
    renderer=writer=camera=None
    if a.video:
        m.vis.global_.offwidth=960;m.vis.global_.offheight=540;m.vis.quality.shadowsize=1024
        renderer=mujoco.Renderer(m,height=540,width=960);camera=mujoco.MjvCamera()
        camera.distance=3.2;camera.azimuth=125;camera.elevation=-16
        writer=imageio.get_writer(out/'reference.mp4',fps=25,codec='libx264',macro_block_size=2)
    for i in range(round(a.seconds/dt)):
        obs=reference_obs(m,cpu,last,phase,cmd)
        with torch.no_grad():action=actor(torch.from_numpy(obs[None]).to('musa' if native is not None else 'cpu')).cpu().numpy()[0]
        ctrl=m.keyframe('knees_bent').qpos[7:]+.5*action
        cpu.ctrl[:]=ctrl
        if native is None:
            for _ in range(substeps):mujoco.mj_step(m,cpu)
        else:
            with ax.ScopedDevice('musa:0'):
                native.ctrl.assign(np.asarray(ctrl[None],np.float32))
                for _ in range(substeps):mjw.step(model,native)
                ax.synchronize();cpu.qpos[:]=native.qpos.numpy()[0];cpu.qvel[:]=native.qvel.numpy()[0]
            mujoco.mj_forward(m,cpu) # observation/render preparation, no CPU integration
        last=action;phase=(phase+2*np.pi*1.5*dt+np.pi)%(2*np.pi)-np.pi
        q=cpu.qpos.copy();poses.append(q);up=float(1-2*(q[4]**2+q[5]**2))
        healthy=bool(np.isfinite(q).all() and .45<q[2]<1.3 and up>.7)
        rows.append({'seconds':(i+1)*dt,'x':float(q[0]),'y':float(q[1]),'height':float(q[2]),'upright':up,'healthy':healthy})
        if (i+1)%50==0:print(json.dumps(rows[-1]),flush=True)
        if writer and i%2==0:
            camera.lookat[:]=[q[0],q[1],.7];renderer.update_scene(cpu,camera=camera);writer.append_data(renderer.render())
        if not healthy:break
    if writer:writer.close();renderer.close()
    np.savez_compressed(out/'trajectory.npz',qpos=poses)
    result={'experiment':'official pretrained policy transfer check; no training','pretrained_weights':True,
            'backend':a.backend,'policy_device':str(next(actor.parameters()).device),'requested_seconds':a.seconds,
            'completed_seconds':rows[-1]['seconds'],'forward_distance_m':rows[-1]['x']-rows[0]['x'],
            'terminated':not rows[-1]['healthy'],'wall_seconds':time.perf_counter()-start,'parity':parity,
            'physics_timestep':m.opt.timestep,'control_dt':dt,'command_m_s':a.speed,'samples':rows,
            'cpu_mj_step_calls':len(rows)*substeps if native is None else 0,
            'upstream_lock_sha256':hashlib.sha256((ROOT/'reference/playground-g1/reference.lock.json').read_bytes()).hexdigest()}
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)

if __name__=='__main__':main()
