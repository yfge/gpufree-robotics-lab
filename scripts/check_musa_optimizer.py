"""Measure optimizer compatibility on the actual MUSA device, not robot learning."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import time
import torch
import torch_musa

ROOT=Path(__file__).resolve().parents[1]

class Networks(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pi=torch.nn.Sequential(torch.nn.Linear(50,128),torch.nn.Tanh(),torch.nn.Linear(128,128),torch.nn.Tanh(),torch.nn.Linear(128,12))
        self.vf=torch.nn.Sequential(torch.nn.Linear(50,128),torch.nn.Tanh(),torch.nn.Linear(128,128),torch.nn.Tanh(),torch.nn.Linear(128,1))
        self.log_std=torch.nn.Parameter(torch.full((12,),-1.))
    def loss(self,x):return self.pi(x).square().mean()+self.vf(x).square().mean()+.01*self.log_std.square().mean()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--updates',type=int,default=100);a=p.parse_args()
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False);shutil.copy2(__file__,out/'code.py')
    torch.set_num_threads(1);torch.manual_seed(7);original=Networks();x=torch.randn(512,50)
    cpu=copy.deepcopy(original);optimizer=torch.optim.Adam(cpu.parameters(),lr=3e-4,eps=1e-5,foreach=False)
    cpu.loss(x).backward();optimizer.step()
    rows=[]
    for mode in ['plain','foreach','fused']:
        try:
            model=copy.deepcopy(original).to('musa');data=x.to('musa')
            kwargs={'foreach':False} if mode=='plain' else {mode:True}
            opt=torch.optim.Adam(model.parameters(),lr=3e-4,eps=1e-5,**kwargs)
            model.loss(data).backward();opt.step();torch.musa.synchronize()
            error=max(float((p.detach().cpu()-q.detach()).abs().max()) for p,q in zip(model.parameters(),cpu.parameters()))
            assert error<1e-5,error
            for _ in range(10):opt.zero_grad();model.loss(data).backward();opt.step()
            torch.musa.synchronize();start=time.perf_counter()
            for _ in range(a.updates):opt.zero_grad();model.loss(data).backward();opt.step()
            torch.musa.synchronize();elapsed=time.perf_counter()-start
            rows.append({'mode':mode,'passed':True,'first_update_cpu_max_error':error,'updates':a.updates,'wall_seconds':elapsed,
                         'parameter_devices':sorted({str(p.device) for p in model.parameters()}),'gradient_devices':sorted({str(p.grad.device) for p in model.parameters()})})
        except Exception as error:
            rows.append({'mode':mode,'passed':False,'error':str(error)})
        print(json.dumps(rows[-1]),flush=True)
    (out/'result.json').write_text(json.dumps({'scope':'Synthetic actor/critic optimizer check; not G1 throughput or walking',
                                               'torch':torch.__version__,'torch_musa':torch_musa.__version__,'rows':rows},indent=2))

if __name__=='__main__':main()
