"""续训残差控制器，兼容 44、56、66 参数，支持航向、横向位移反馈、足抬高、动作平滑、肩肘摆动。"""

import json
import math
import time
from collections import deque
import numpy as np
from pathlib import Path
import torch


class GaitAdapter:
    def __init__(self, env, path):
        p = json.loads(Path(path).read_text())["p"]
        self.torso_id = env.cpu_model.site("imu_in_torso").id
        self.imu_id = env.cpu_model.site("imu_in_pelvis").id

        def tensor(x):
            return torch.tensor(x, dtype=env.home_ctrl.dtype, device=env.home_ctrl.device)

        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in p):
            raise ValueError("控制参数应为有限数值")
        self.p = tensor(p)
        if len(p) not in (44, 56, 66):
            raise ValueError("不支持的控制器维数")
        self.filtered_speed = torch.full_like(env.qvel[:, 0], 0.215)
        self.filtered_lateral = torch.zeros_like(env.qvel[:, 1])
        self.scale = tensor([p[17]] * 4 + [p[18], p[19]]).repeat(2)
        self.bias = env.home_ctrl[:12] + self.p[:12]
        self.lo = torch.maximum(env.home_ctrl[:12] - 0.5, env.low[:12])
        self.hi = torch.minimum(env.home_ctrl[:12] + 0.5, env.high[:12])
        self.matrix = tensor(
            [
                [0, -0.5 * p[23], 0, p[40], p[24], p[32], p[30], p[31]],
                [0, 0, 0, p[25], p[26], p[33], 0, 0],
                [p[22], 0, 0, p[27], p[28], 0, p[34], p[35]],
                [0, p[23], 0, 0, p[41], 0, 0, 0],
                [0, -0.5 * p[23], 0, p[29], p[42], p[36], 0, 0],
                [0, 0, 0, p[43], 0, 0, 0, 0],
                [0, 0, -0.5 * p[23], -p[40], -p[24], -p[32], p[30], p[31]],
                [0, 0, 0, p[25], p[26], p[33], 0, 0],
                [p[22], 0, 0, p[27], p[28], 0, -p[34], -p[35]],
                [0, 0, p[23], 0, -p[41], 0, 0, 0],
                [0, 0, -0.5 * p[23], -p[29], -p[42], -p[36], 0, 0],
                [0, 0, 0, p[43], 0, 0, 0, 0],
            ]
        ).T.contiguous()

    @torch.no_grad()
    def apply(self, env, action):
        p = self.p
        torso = env.site_xmat[:, self.torso_id, 2, :]
        ctrl = env.ctrl
        yaw = env.site_xmat[:, self.imu_id, 1, 0]
        s = torch.sin(env.phase[:, 0])
        c = torch.cos(env.phase[:, 0])
        turn = yaw + 0.9 * env.qpos[:, 1]
        features = torch.stack([yaw, s.clamp(min=0), (-s).clamp(min=0), s, c, turn, turn * c, turn * s], 1)
        a = (1.0 - p[21]) * action.clamp(-1, 1) + p[21] * env.last_action
        target = self.bias + 0.5 * a * self.scale + features @ self.matrix
        if len(p) >= 56:
            # 使用每个环境独立的低通速度，回合重置时清除上一回合的记忆。
            avg = torch.where(env.lengths == 0, 0.215, self.filtered_speed)
            self.filtered_speed = 0.922 * avg + 0.078 * env.qvel[:, 0]
            err = self.filtered_speed - 0.215
            excess = (self.filtered_speed - 0.315).relu()
            tilt = 0.185 - env.site_xmat[:, self.imu_id, 2, 0]
            if len(p) == 66:
                lat = 0.90 * torch.where(env.lengths == 0, 0.0, self.filtered_lateral) + 0.10 * env.qvel[:, 1]
                self.filtered_lateral = lat
                yerr = env.qpos[:, 1] + 0.22 * lat
                side_tilt = env.site_xmat[:, self.imu_id, 2, 1]
            for side, j in ((1.0, 0), (-1.0, 6)):
                if len(p) == 66:
                    target[:, j + 1] += (
                        p[56] * yerr + p[57] * lat + p[58] * side_tilt + p[59] * s * side * lat
                    )
                    target[:, j + 5] += (
                        p[60] * yerr + p[61] * lat + p[62] * side_tilt + p[63] * s * side * lat
                    )
                target[:, j] += (
                    p[44] * err + p[45] * tilt + side * (p[46] * c + p[47] * s) * err + p[48] * excess
                )
                target[:, j + 3] += p[49] * err + side * p[50] * s * err
                target[:, j + 4] += p[51] * err + p[52] * tilt + side * p[53] * s * err
        ctrl[:, :12].copy_(torch.maximum(torch.minimum(target, self.hi), self.lo))
        ctrl[:, 12].copy_(p[12].expand(env.worlds))
        ctrl[:, 13].copy_(p[13] - p[16] * torso[:, 1])
        ctrl[:, 14].copy_(p[14] + p[15] * torso[:, 0])
        if len(p) >= 56:
            ctrl[:, 14] += p[54] * err + p[55] * excess
        if len(p) == 66:
            ctrl[:, 13] += p[64] * lat + p[65] * yerr
        arm = p[20] * c + p[37] * s
        ctrl[:, 15].copy_(0.02 - arm)
        ctrl[:, 22].copy_(0.02 + arm)
        ctrl[:, 18].copy_(1.05 + p[38] * c + p[39])
        ctrl[:, 25].copy_(1.05 - p[38] * c + p[39])

    def adjust_reward(self, env, reward, action, current, foot_velocity):
        # 第 15 轮，保留原观测和控制链，直接约束躯干而非仅看骨盆。
        tilt = env.site_xmat[:, self.torso_id, 2, :]
        self.rear = tilt[:, 0]
        flex = (self.rear - 0.025).relu()
        forward = (-self.rear - 0.12).relu()
        smooth = (action - env.last_action).square().sum(1)
        spread = (torch.linalg.vector_norm(current[:, 0, :2] - current[:, 1, :2], dim=1) - 0.34).relu()
        excess = (env.qpos[:, [7, 13]] - 0.18).relu().square().sum(1)
        reward -= 0.02 * (
            26.0 * flex.square()
            + 12.0 * forward.square()
            + 8.0 * tilt[:, 1].square()
            + 0.15 * smooth
            + 9.0 * spread.square()
            + 4.0 * excess
        )
        # 控制前进方向、侧向偏移和落脚冲击。保持原生接触与自由浮动根关节。
        y_err = env.qpos[:, 1].abs()
        yaw_err = 1.0 - (1.0 - 2.0 * (env.qpos[:, 5].square() + env.qpos[:, 6].square()))
        reward -= 0.02 * (
            4.0 * y_err.clamp(max=1.0)
            + 8.0 * yaw_err
            + 5.0 * env.qvel[:, 1].square()
            + 0.18 * smooth
            + 8.0 * tilt[:, 1].square()
            + 0.35 * foot_velocity[:, :, 2].square().sum(1)
        )
        # 按落脚高度连续加权，限制支撑脚的横向和纵向打滑。
        support_score = (1.0 - current[:, :, 2].clamp(min=0.0) / 0.014).clamp(min=0.0)
        speed_xy = foot_velocity[:, :, :2].square().sum(2)
        reward -= 0.02 * 5.0 * (support_score * (speed_xy + 0.0004).sqrt().clamp(max=1.2)).sum(1)
        self.roll_component = tilt[:, 1]
        return reward


class SamplingLog:
    """只记录 0 号环境最近两秒，训练统计覆盖全部并行环境。"""

    def __init__(self, out):
        self.out = out
        self.frames = deque(maxlen=100)
        self.stats = []
        self.completed = 0
        self.previous_save = 0.0

    def record(self, env, info, step):
        self.completed += len(info["episodes"])
        self.stats.append(torch.stack([env.adapter.rear, env.adapter.roll_component], 1))
        if any(e["environment"] == 0 for e in info["episodes"]):
            self.frames.clear()
        self.frames.append(env.qpos[0].cpu().numpy().copy())
        if time.monotonic() - self.previous_save >= 0.5:
            tmp = self.out / "frame.tmp"
            with tmp.open("wb") as f:
                np.savez(f, qpos=np.array(self.frames), dt=env.dt, step=step, tag=self.out.name)
            tmp.replace(self.out / "live.npz")
            self.previous_save = time.monotonic()

    def metrics(self):
        v = torch.cat(self.stats).detach().cpu().numpy()
        self.stats.clear()
        return dict(
            episodes=self.completed,
            lean=float(np.degrees(np.arcsin(np.clip(v[:, 0], 0, 1))).mean()),
            roll=float(np.degrees(np.arcsin(np.clip(abs(v[:, 1]), 0, 1))).mean()),
        )
