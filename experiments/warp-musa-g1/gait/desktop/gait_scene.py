"""使用 MuJoCo 的网格和运动学状态绘制 G1，绘制过程不执行物理积分。"""

import ctypes
import math
import os
import numpy as np
import mujoco as mj
from PyQt5 import QtCore as C, QtWidgets as W
from OpenGL.GL import (
    GL_ARRAY_BUFFER,
    GL_BLEND,
    GL_CLAMP_TO_EDGE,
    GL_COLOR_BUFFER_BIT,
    GL_COMPARE_REF_TO_TEXTURE,
    GL_CULL_FACE,
    GL_DEPTH_ATTACHMENT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_COMPONENT,
    GL_DEPTH_COMPONENT24,
    GL_DEPTH_TEST,
    GL_FLOAT,
    GL_FRAGMENT_SHADER,
    GL_FRAMEBUFFER,
    GL_FRAMEBUFFER_COMPLETE,
    GL_LEQUAL,
    GL_LINEAR,
    GL_NONE,
    GL_RENDERER,
    GL_SCISSOR_TEST,
    GL_STATIC_DRAW,
    GL_TEXTURE0,
    GL_TEXTURE_2D,
    GL_TEXTURE_COMPARE_FUNC,
    GL_TEXTURE_COMPARE_MODE,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLES,
    GL_VERSION,
    GL_VERTEX_SHADER,
    glActiveTexture,
    glBindBuffer,
    glBindFramebuffer,
    glBindTexture,
    glBindVertexArray,
    glBufferData,
    glCheckFramebufferStatus,
    glClear,
    glClearColor,
    glDepthMask,
    glDisable,
    glDrawArrays,
    glDrawBuffer,
    glEnable,
    glEnableVertexAttribArray,
    glFramebufferTexture2D,
    glGenBuffers,
    glGenFramebuffers,
    glGenTextures,
    glGenVertexArrays,
    glGetString,
    glGetUniformLocation,
    glReadBuffer,
    glTexImage2D,
    glTexParameteri,
    glUniform1i,
    glUniform3f,
    glUniformMatrix4fv,
    glUseProgram,
    glVertexAttribPointer,
    glViewport,
)
from OpenGL.GL.shaders import compileProgram, compileShader

VERT = """#version 330 core
layout(location=0) in vec3 pos;
layout(location=1) in vec3 normal;
layout(location=2) in float part;
layout(location=3) in float material;
uniform mat4 model[36];
uniform mat4 vp;
uniform mat4 light;
out vec3 world;
out vec3 n;
out vec4 lc;
out float mat;
void main(){
    mat4 m=model[int(part)];
    world=(m*vec4(pos,1)).xyz;
    n=mat3(m)*normal;
    mat=material;
    lc=light*vec4(world,1);
    gl_Position=vp*vec4(world,1);
}"""
DEPTH = """#version 330 core
void main(){}"""
FRAG = """#version 330 core
in vec3 world;
in vec3 n;
in float mat;
in vec4 lc;
uniform vec3 eye;
uniform vec3 center;
uniform vec3 leftFoot;
uniform vec3 rightFoot;
uniform sampler2DShadow depthTex;
out vec4 color;
float shadow(vec3 normal){
    vec3 c=lc.xyz*0.5+0.5;
    if(any(lessThan(c,vec3(0)))||any(greaterThan(c,vec3(1))))return 1.;
    float bias=.00022+.00054*(1.-abs(dot(normal,normalize(vec3(1.8,-1.6,3.4)))));
    float sum=0.;
    for(int i=-1;i<=1;++i)for(int j=-1;j<=1;++j){
        sum+=texture(depthTex,vec3(c.xy+vec2(i,j)*.00071,c.z-bias));
    }
    return sum/9.;
}
float grid(vec2 coord){
    vec2 d=abs(fract(coord-.5)-.5)/max(fwidth(coord),vec2(.0001));
    return 1.-min(min(d.x,d.y),1.);
}
float mark(float x,float w){
    return 1.-smoothstep(w,w+max(fwidth(x),.0001),abs(x));
}
float contact(vec3 foot){
    vec2 d=(world.xy-foot.xy)*vec2(6.,11.);
    return exp(-dot(d,d))*exp(-max(foot.z,0.)*8.);
}
void main(){
    vec3 N=normalize(n);
    vec3 V=normalize(eye-world);
    vec3 L=normalize(vec3(1.8,-1.6,3.4));
    float sh=shadow(N);
    vec3 col;
    if(mat>1.5){
        vec2 p=world.xy;
        float d=length(world.xy-center.xy);
        float fade=1.-smoothstep(1.,5.8,d);
        vec3 mint=vec3(.20,.91,.77);
        col=mix(vec3(.070,.103,.154),vec3(.224,.315,.392),exp(-.29*d*d));
        col+=vec3(.12,.19,.23)*fade*(.25*grid(p*4.)+.57*grid(p));
        float side=abs(p.y)-.55;
        float band=mark(side,.0025);
        float ticks=mark(fract(p.x*10.+.5)-.5,.016)*mark(side-.024,.023);
        float lane=(1.-smoothstep(.54,.56,abs(p.y)));
        float finish=mark(p.x-1.,.005)*lane;
        float start=mark(p.x,.003)*lane;
        float dash=mark(p.y,.0025)*step(.46,fract(p.x*6.));
        col=mix(col,vec3(.69,.79,.92),fade*.49*max(start,ticks));
        col=mix(col,mint,fade*max(max(finish,.63*band),.40*dash));
        col*=.68+.32*sh;
        col*=1.-.56*max(contact(leftFoot),contact(rightFoot));
        col+=vec3(.018,.023,.025)*exp(-pow((d-1.8)*1.2,2.));
    }else{
        float light=max(dot(N,L),0.)*sh;
        float facing=max(dot(N,V),0.);
        vec3 base=mat>.5 ? vec3(.105,.132,.162) : vec3(.78,.845,.90);
        float bounce=.09+.13*max(N.z,0.)+.10*facing;
        col=base*(bounce+.29+.51*light);
        col+=vec3(.22,.24,.26)*pow(max(dot(N,normalize(L+V)),0.),42.)*sh;
        float rim=pow(1.-clamp(facing,0.,1.),3.);
        col+=vec3(.26,.68,.77)*rim*(.35+.65*max(0.,N.y));
        col+=vec3(.11,.162,.20)*pow(max(0.,dot(N,normalize(vec3(-.7,.65,.5)))),3.);
        col+=vec3(.13,.115,.09)*pow(max(0.,dot(N,normalize(vec3(1.,.6,.3)))),5.);
    }
    color=vec4(col,1.);
}"""


def norm(v):
    return v / np.linalg.norm(v)


def look(eye, at):
    v = norm(at - eye)
    r = norm(np.cross(v, [0.0, 0.0, 1.0]))
    m = np.eye(4)
    m[:3, :3] = [r, np.cross(r, v), -v]
    m[:3, 3] = -m[:3, :3] @ eye
    return m


class Scene(W.QOpenGLWidget):
    rotated = C.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(370, 250)
        self.setCursor(C.Qt.OpenHandCursor)
        self.preset(0)
        self.m = m = mj.MjModel.from_xml_path(os.environ["MODEL"])
        self.data = mj.MjData(m)
        self.indices = np.where(m.geom_group == 2)[0]
        assert len(self.indices) == 35
        self.pose(m.key_qpos[0])
        self.left = m.site("left_foot").id
        self.right = m.site("right_foot").id
        self.frames = 0

    def preset(self, i):
        self.yaw, self.pitch, self.dist = [(-32, 13, 2.9), (-90, 8, 2.87), (0, 8, 2.9), (-70, 25, 3.86)][i]
        self.track = i != 3
        self.update()

    def mousePressEvent(self, e):
        self.prev = e.pos()
        self.setCursor(C.Qt.ClosedHandCursor)

    def mouseReleaseEvent(self, e):
        self.setCursor(C.Qt.OpenHandCursor)

    def mouseMoveEvent(self, e):
        d = e.pos() - self.prev
        self.prev = e.pos()
        self.yaw -= d.x() * 0.42
        self.pitch = np.clip(self.pitch + d.y() * 0.27, 1.0, 83.0)
        self.rotated.emit()
        self.update()

    def wheelEvent(self, e):
        self.dist = float(np.clip(self.dist * 0.90 ** (e.angleDelta().y() / 120.0), 1.25, 7.0))
        self.update()

    def pose(self, q):
        self.data.qpos[:] = q
        mj.mj_fwdPosition(self.m, self.data)
        self.update()

    def geometry(self):
        m = self.m
        verts = []
        for k, i in enumerate(self.indices):
            j = m.geom_dataid[i]
            sl = slice(m.mesh_faceadr[j], m.mesh_faceadr[j] + m.mesh_facenum[j])
            pos = m.mesh_vert[m.mesh_vertadr[j] + m.mesh_face[sl].ravel()]
            normal = m.mesh_normal[m.mesh_normaladr[j] + m.mesh_facenormal[sl].ravel()]
            verts.append(
                np.column_stack((pos, normal, np.full(len(pos), k), np.full(len(pos), m.geom_matid[i])))
            )
        verts.append(
            [
                [x, y, -0.001, 0, 0, 1, 35, 2]
                for x, y in [(-200, -200), (200, -200), (200, 200), (-200, -200), (200, 200), (-200, 200)]
            ]
        )
        return np.ascontiguousarray(np.vstack(verts), np.float32)

    def initializeGL(self):
        print("OpenGL", glGetString(GL_RENDERER), glGetString(GL_VERSION), flush=True)

        def program(fs):
            return compileProgram(
                compileShader(VERT, GL_VERTEX_SHADER), compileShader(fs, GL_FRAGMENT_SHADER), validate=False
            )

        self.solid, self.depth = program(FRAG), program(DEPTH)
        data = self.geometry()
        self.count = len(data)
        self.vao = glGenVertexArrays(1)
        glBindVertexArray(self.vao)
        self.vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        for j, (size, ofs) in enumerate([(3, 0), (3, 12), (1, 24), (1, 28)]):
            glEnableVertexAttribArray(j)
            glVertexAttribPointer(j, size, GL_FLOAT, False, 32, ctypes.c_void_p(ofs))
        glBindVertexArray(0)
        self.shadow = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.shadow)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, 1536, 1536, 0, GL_DEPTH_COMPONENT, GL_FLOAT, None
        )
        for key, value in [
            (GL_TEXTURE_MIN_FILTER, GL_LINEAR),
            (GL_TEXTURE_MAG_FILTER, GL_LINEAR),
            (GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE),
            (GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE),
            (GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE),
            (GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL),
        ]:
            glTexParameteri(GL_TEXTURE_2D, key, value)
        self.fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, self.shadow, 0)
        glDrawBuffer(GL_NONE)
        glReadBuffer(GL_NONE)
        assert glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE
        glBindFramebuffer(GL_FRAMEBUFFER, self.defaultFramebufferObject())

    def paintGL(self):
        d = self.data
        scale = self.devicePixelRatioF()
        w, h = int(self.width() * scale), max(1, int(self.height() * scale))
        center = np.array([d.qpos[0] if self.track else 0.61, 0.0, 0.65])
        a, b = np.radians([self.yaw, self.pitch])
        eye = center + self.dist * np.array(
            [math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), math.sin(b)]
        )
        f = 3.08
        vp = np.array([[f * h / w, 0, 0, 0], [0, f, 0, 0], [0, 0, -1.0002, -0.040004], [0, 0, -1, 0]]) @ look(
            eye, center
        )
        light = np.diag([0.68, 0.68, -0.25, 1.0]) @ look(center + [1.8, -1.6, 3.4], center)
        light[2, 3] -= 1.04
        models = np.repeat(np.eye(4, dtype="f")[None], 36, axis=0)
        models[:35, :3, :3] = d.geom_xmat[self.indices].reshape(-1, 3, 3)
        models[:35, :3, 3] = d.geom_xpos[self.indices]
        glBindVertexArray(self.vao)
        glEnable(GL_DEPTH_TEST)
        glDepthMask(True)
        glDisable(GL_BLEND)
        glDisable(GL_CULL_FACE)
        glDisable(GL_SCISSOR_TEST)
        for p in [self.depth, self.solid]:
            glUseProgram(p)

            def loc(name):
                return glGetUniformLocation(p, name)

            glUniformMatrix4fv(loc("model[0]"), 36, True, models)
            glActiveTexture(GL_TEXTURE0)
            if p == self.depth:
                glBindTexture(GL_TEXTURE_2D, 0)
                glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
                glViewport(0, 0, 1536, 1536)
                glClear(GL_DEPTH_BUFFER_BIT)
                glUniformMatrix4fv(loc("vp"), 1, True, light.astype("f"))
                glDrawArrays(GL_TRIANGLES, 0, self.count - 6)
            else:
                glBindFramebuffer(GL_FRAMEBUFFER, self.defaultFramebufferObject())
                glViewport(0, 0, w, h)
                glClearColor(0.070, 0.103, 0.154, 1.0)
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
                glUniformMatrix4fv(loc("vp"), 1, True, vp.astype("f"))
                glUniformMatrix4fv(loc("light"), 1, True, light.astype("f"))
                for name, v in [
                    ("eye", eye),
                    ("center", center),
                    ("leftFoot", d.site_xpos[self.left]),
                    ("rightFoot", d.site_xpos[self.right]),
                ]:
                    glUniform3f(loc(name), *v)
                glBindTexture(GL_TEXTURE_2D, self.shadow)
                glUniform1i(loc("depthTex"), 0)
                glDrawArrays(GL_TRIANGLES, 0, self.count)
        glBindVertexArray(0)
        glUseProgram(0)
        self.frames += 1
