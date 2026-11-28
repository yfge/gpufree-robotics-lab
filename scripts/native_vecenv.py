"""SB3 adapter: native MUSA physics, with explicit host transfers at VecEnv API.

CPU handles Python scheduling and the NumPy API boundary. Physics state and
control remain native MUSA arrays. This does not claim a transfer-free pipeline.
"""
from pathlib import Path
import time
import axinfra as ax
import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco_warp.musa_api as mjw
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv
from native_smoke import load_model


class NativeMusaVecEnv(VecEnv):
    def __init__(self, task="pendulum", worlds=16, use_graph=False, host_early_stop=False):
        if host_early_stop and (task!="pendulum" or use_graph):
            raise ValueError("Host early stop is validated only for pendulum direct dispatch")
        self.task = task
        self.render_mode = None
        self.rng = np.random.default_rng(42)
        # Establish the PyTorch primary context before creating/wrapping ax arrays.
        # Native context scopes must restore a live context for DLPack handoff.
        torch.zeros(1, device="musa")
        torch.musa.synchronize()
        mjw.init()
        self.model, initial, self.path = load_model(task)
        self.initial_qpos = initial.qpos.copy()
        self.initial_ctrl = initial.ctrl.copy()
        with ax.ScopedDevice("musa:0"):
            self.m = mjw.put_model(self.model)
            self.m.opt.gpufree_host_early_exit = host_early_stop
            self.d = mjw.put_data(self.model, initial, nworld=worlds, nconmax=128, njmax=512)
            self.qpos = ax.to_torch(self.d.qpos)
            self.qvel = ax.to_torch(self.d.qvel)
            self.ctrl = ax.to_torch(self.d.ctrl)
        assert self.qpos.device.type == self.qvel.device.type == self.ctrl.device.type == "musa"
        self.home = torch.tensor(self.initial_qpos, device="musa", dtype=torch.float32)
        self.home_ctrl = torch.tensor(self.initial_ctrl, device="musa", dtype=torch.float32)
        self.returns = np.zeros(worlds, dtype=np.float64)
        self.lengths = np.zeros(worlds, dtype=np.int64)
        self.actions = np.zeros((worlds, self.model.nu), dtype=np.float32)
        self.last_actions = torch.zeros((worlds, self.model.nu), device="musa")
        self.frame_skip = 2 if task == "pendulum" else 5
        self.native_torch_stream = ax.stream_from_torch(torch.musa.current_stream())
        if task == "pendulum":
            observation_space = spaces.Box(-np.inf, np.inf, (4,), np.float32)
            action_space = spaces.Box(-3.0, 3.0, (1,), np.float32)
        else:
            observation_space = spaces.Box(-np.inf, np.inf, (self.model.nq - 2 + self.model.nv + 1,), np.float32)
            action_space = spaces.Box(-1.0, 1.0, (self.model.nu,), np.float32)
        super().__init__(worlds, observation_space, action_space)
        self.graph = None
        if use_graph:
            with ax.ScopedDevice("musa:0"):
                mjw.step(self.m,self.d)
                ax.synchronize()
                with ax.ScopedCapture() as capture:
                    mjw.step(self.m,self.d)
                self.graph = capture.graph
        self.clear_profile()

    def clear_profile(self):
        self.profile = {"vector_steps":0,"action_upload_and_control_s":0.0,
                        "native_dispatch_and_sync_s":0.0,"reward_observation_and_download_s":0.0,
                        "terminal_reset_s":0.0,"total_vecenv_step_s":0.0}

    def observation_tensor(self):
        if self.task == "pendulum":
            return torch.cat((self.qpos, self.qvel), dim=1)
        command = torch.full((self.num_envs, 1), 0.4, device="musa")
        return torch.cat((self.qpos[:, 2:], self.qvel, command), dim=1).clamp(-100, 100)

    def reset_selected(self, selected):
        selected = np.asarray(selected, dtype=bool)
        if not selected.any():
            return
        mask = torch.tensor(selected, device="musa", dtype=torch.bool)
        torch.musa.synchronize()
        with ax.ScopedDevice("musa:0"):
            mjw.reset_data(self.m, self.d, reset=ax.from_torch(mask))
        ax.synchronize()
        noise = self.rng.uniform(-0.01, 0.01, (int(selected.sum()), self.model.nq)).astype(np.float32)
        if self.task != "pendulum":
            noise[:, :7] = 0
        self.qpos[mask] = self.home + torch.tensor(noise, device="musa")
        self.qvel[mask] = 0
        if self.task == "pendulum":
            velocity_noise = self.rng.uniform(-0.01, 0.01, (int(selected.sum()), self.model.nv)).astype(np.float32)
            self.qvel[mask] = torch.tensor(velocity_noise, device="musa")
        self.ctrl[mask] = self.home_ctrl
        self.last_actions[mask] = 0
        self.returns[selected] = 0
        self.lengths[selected] = 0
        torch.musa.synchronize()

    def reset(self):
        if self._seeds[0] is not None:
            self.rng = np.random.default_rng(self._seeds[0])
        self.reset_selected(np.ones(self.num_envs, dtype=bool))
        self._reset_seeds()
        self._reset_options()
        return self.observation_tensor().cpu().numpy().astype(np.float32)

    def step_async(self, actions):
        self.actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        started = time.perf_counter()
        action = torch.tensor(self.actions, device="musa")
        if self.task == "pendulum":
            self.ctrl.copy_(action.clamp(-3, 3))
        else:
            low = torch.tensor(self.model.actuator_ctrlrange[:, 0], device="musa", dtype=torch.float32)
            high = torch.tensor(self.model.actuator_ctrlrange[:, 1], device="musa", dtype=torch.float32)
            self.ctrl.copy_(torch.maximum(torch.minimum(self.home_ctrl + 0.25 * action, high), low))
        torch.musa.synchronize()
        physics_started = time.perf_counter()
        with ax.ScopedDevice("musa:0"):
            for _ in range(self.frame_skip):
                if self.graph is None:
                    mjw.step(self.m, self.d)
                else:
                    ax.capture_launch(self.graph)
        ax.synchronize()
        physics_finished = time.perf_counter()
        finite = torch.isfinite(self.qpos).all(dim=1) & torch.isfinite(self.qvel).all(dim=1)
        if self.task == "pendulum":
            healthy = finite & (self.qpos[:, 1].abs() <= 0.2)
            reward = healthy.float()
        else:
            upright = 1 - 2 * (self.qpos[:, 4].square() + self.qpos[:, 5].square())
            healthy = finite & (self.qpos[:, 2] > 0.45) & (self.qpos[:, 2] < 1.3) & (upright > 0.3)
            reward = torch.exp(-(self.qvel[:, 0] - 0.4).square() / 0.25) + 0.2 * upright - 0.005 * action.square().sum(dim=1) - 0.01 * (action - self.last_actions).square().sum(dim=1) - 0.0001 * self.qvel[:, 6:].square().sum(dim=1)
        self.last_actions.copy_(action)
        obs = self.observation_tensor().cpu().numpy().astype(np.float32)
        rewards = reward.cpu().numpy().astype(np.float32)
        terminated = (~healthy).cpu().numpy()
        self.lengths += 1
        self.returns += rewards
        truncated = self.lengths >= 1000
        done = terminated | truncated
        infos = []
        for index in range(self.num_envs):
            info = {"TimeLimit.truncated": bool(truncated[index] and not terminated[index]), "physics": "native MUSA"}
            if done[index]:
                info["terminal_observation"] = obs[index].copy()
                info["terminal_qpos"] = self.qpos[index].cpu().numpy().copy()
                info["episode"] = {"r": float(self.returns[index]), "l": int(self.lengths[index])}
            infos.append(info)
        reset_started = time.perf_counter()
        self.reset_selected(done)
        if done.any():
            obs = self.observation_tensor().cpu().numpy().astype(np.float32)
        finished = time.perf_counter()
        self.profile["vector_steps"] += 1
        self.profile["action_upload_and_control_s"] += physics_started-started
        self.profile["native_dispatch_and_sync_s"] += physics_finished-physics_started
        self.profile["reward_observation_and_download_s"] += reset_started-physics_finished
        self.profile["terminal_reset_s"] += finished-reset_started
        self.profile["total_vecenv_step_s"] += finished-started
        return obs, rewards, done, infos

    def get_attr(self, name, indices=None):
        return [getattr(self, name) for _ in self._get_indices(indices)]

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [getattr(self, method_name)(*args, **kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]

    def close(self):
        ax.synchronize()
