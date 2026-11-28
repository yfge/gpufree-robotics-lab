"""Run the exact shared C++ box routine on CPU to separate port/compiler effects."""
from pathlib import Path
import subprocess
import mujoco
from mujoco_warp._src.mujoco_musa.tests.collision_driver_test import CollisionTest

root=Path(__file__).resolve().parents[1]
cpp=root/"sources/mujoco_warp_musa_c/dependencies/mujoco-musa"
out=root/"artifacts/box-host";out.mkdir(exist_ok=True)
code=['#include <iostream>','#include "kernel/collision_primitive_core.ShareCode.h"',
      'int main() { using namespace MJM; using namespace MJM::ShareCode;']
for name in ("box_box_ee","box_box_ee_deep"):
    m=mujoco.MjModel.from_xml_string(CollisionTest._FIXTURES[name]);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    def value(kind, values): return kind+'('+','.join(f'{float(x):.16g}f' if '.' in f'{float(x):.16g}' or 'e' in f'{float(x):.16g}' else f'{float(x):.16g}.0f' for x in values.flatten())+')'
    arguments=[]
    for index in range(2): arguments += [value('vec3',d.geom_xpos[index]),value('mat33',d.geom_xmat[index]),value('vec3',m.geom_size[index])]
    code.append('{ auto [dist,pos,normal] = box_box('+','.join(arguments)+');')
    code.append('std::cout << "'+name+': "; for(int i=0;i<8;i++) std::cout << dist[i] << " "; std::cout << std::endl; }')
code.append('}')
(out/"check.cpp").write_text('\n'.join(code))
command=['g++','-O0','-std=c++17','-DDEVICE_MUSA','-I/usr/local/musa/include','-I'+str(cpp/'src'),'-I'+str(cpp/'dependencies/axinfra/axinfra/native/src'),str(out/'check.cpp'),'-o',str(out/'check')]
subprocess.run(command,check=True)
subprocess.run([str(out/'check')],check=True)
runtime_code = list(code)
runtime_code[2] = '__global__ void check_kernel(const float* input) { using namespace MJM; using namespace MJM::ShareCode;'
import re
flat_values=[]
for index,line in enumerate(runtime_code):
    def runtime_arguments(match):
        kind=match.group(1); values=match.group(2).split(',')
        offset=len(flat_values); flat_values.extend(values)
        return kind+'('+','.join('input['+str(offset+j)+']' for j in range(len(values)))+')'
    if line.startswith('{ auto'):
        runtime_code[index]=re.sub(r'(vec3|mat33)\(([^()]*)\)',runtime_arguments,line)
device_code = '\n'.join(runtime_code)
device_code = device_code.replace('#include <iostream>', '#include <iostream>\n#include <cstdio>\n#include <musa_runtime.h>')
# Device printf avoids depending on C++ iostreams inside the kernel.
for name in ("box_box_ee","box_box_ee_deep"):
    device_code = device_code.replace('std::cout << "'+name+': "; for(int i=0;i<8;i++) std::cout << dist[i] << " "; std::cout << std::endl;', 'printf("'+name+': "); for(int i=0;i<8;i++) printf("%g ",double(dist[i])); printf("\\n");')
device_code += '\nint main() { float values[] = {'+','.join(flat_values)+'}; float* input; musaMalloc(&input,sizeof(values)); musaMemcpy(input,values,sizeof(values),musaMemcpyHostToDevice); check_kernel<<<1,1>>>(input); auto e=musaDeviceSynchronize(); printf("musa_status=%d\\n",int(e)); musaFree(input); return int(e); }\n'
(out/'check.mu').write_text(device_code)
for optimization in ('-O0','-O3'):
    command[0]='mcc'; command[1]=optimization; command[-3]=str(out/'check.mu'); command[-1]=str(out/('check-musa'+optimization))
    subprocess.run(command[:2]+['--offload-arch=mp_22']+command[2:],check=True)
    print('MUSA standalone',optimization,flush=True)
    subprocess.run([command[-1]],check=True)
