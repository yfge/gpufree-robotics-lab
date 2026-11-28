#!/usr/bin/env python3
"""Record CPU geometry and the sign conversion difference in the MUSA port."""
import ast
import json
from pathlib import Path
import mujoco
import numpy as np

root=Path(__file__).resolve().parents[1]
source=root/"sources/mujoco_warp_musa_c/mujoco_warp/_src/mujoco_musa/tests/collision_driver_test.py"
tree=ast.parse(source.read_text())
cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="CollisionTest")
assignment=next(x for x in cls.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="_FIXTURES" for t in x.targets))
fixtures=ast.literal_eval(assignment.value)
results=[]
for name in ("box_box_ee","box_box_ee_deep"):
    m=mujoco.MjModel.from_xml_string(fixtures[name]);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    p1,p2=d.geom_xpos
    r1,r2=d.geom_xmat.reshape(2,3,3)
    s1,s2=m.geom_size
    pos21=r1.T@(p2-p1);pos12=r2.T@(p1-p2)
    r21=r1.T@r2;r12=r21.T
    a21=np.abs(r21);a12=a21.T
    separation=min(np.min(-np.abs(pos21)+s1+a21@s2),np.min(-np.abs(pos12)+s2+a12@s1))
    selected=None
    for i in range(3):
        for j in range(3):
            cross=np.cross(np.eye(3)[i],r21[:,j]);length=np.linalg.norm(cross)
            if length<1e-15:continue
            cross/=length;dist=float(pos21@cross)
            c3=sum(s1[k]*abs(cross[k]) for k in range(3) if k!=i)+sum(s2[k]*a21[i,3-k-j]/length for k in range(3) if k!=j)-abs(dist)
            if c3<separation*(1-1e-12):
                separation=c3
                old=sum(1<<k for k in range(3) if k!=i and (int(cross[k]>0)^(int(dist)<0)))
                corrected=sum(1<<k for k in range(3) if k!=i and (int(cross[k]>0)^int(dist<0)))
                selected={"edge1":i,"edge2":j,"projected_distance":dist,"original_corner_bits":old,"reference_corner_bits":corrected}
    results.append({"fixture":name,"cpu_contacts":int(d.ncon),"cpu_distances":d.contact.dist.tolist(),"minimum_axis":selected})
(root/"artifacts/box-edge-diagnosis.json").write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
