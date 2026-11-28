"""Verify every own-checkpoint link back to a reproducible random initialization."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch_musa
from gymnasium import Env, spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from g1_locomotion_train import digest

ROOT = Path(__file__).resolve().parents[1]

class ShapeOnlyEnv(Env):
    """No simulation, teacher, model asset, or saved weights are read here."""
    def __init__(self, observations, actions):
        self.observation_space = spaces.Box(-np.inf, np.inf, (observations,), np.float32)
        self.action_space = spaces.Box(-1, 1, (actions,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, np.float32), {}

    def step(self, action):
        return np.zeros(self.observation_space.shape, np.float32), 0., False, False, {}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--training', required=True)
    a = parser.parse_args()
    final = ROOT / a.training
    run = final
    chain = []
    seen = set()
    torch.set_num_threads(1)
    while True:
        assert run.resolve().is_relative_to(ROOT.resolve())
        assert run not in seen, 'Checkpoint lineage must be acyclic'
        seen.add(run)
        args = json.loads((run / 'arguments.json').read_text())
        result = json.loads((run / 'result.json').read_text())
        assert args['mode'] == result['mode'] == 'scratch'
        assert result['pretrained_weights'] is False and result['pretrained_actor_loaded'] is False
        assert result['reference_actor_sha256'] is None
        assert result['parameters_changed'] and result['before_sha256'] != result['after_sha256']
        assert result['policy_devices'] == result['gradient_devices'] == ['musa:0']
        policy = PPO.load(run / 'policy.zip', device='musa')
        assert digest(policy.policy) == result['after_sha256']
        row = {'run': str(run.relative_to(ROOT)), 'seed': args['seed'],
               'transitions_this_run': result['training_transitions_this_run'],
               'cumulative_transitions': result['timesteps'],
               'initial_state_sha256': result['before_sha256'],
               'final_state_sha256': result['after_sha256'],
               'policy_file_sha256': hashlib.sha256((run / 'policy.zip').read_bytes()).hexdigest(),
               'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((run / 'code').glob('*.py'))}}
        chain.append(row)
        if not args.get('resume'):
            shape_env = DummyVecEnv([lambda: ShapeOnlyEnv(policy.observation_space.shape[0], policy.action_space.shape[0])])
            # These are the actual scratch factory's network and initialization settings.
            fresh = PPO('MlpPolicy', shape_env, device='musa', seed=args['seed'],
                        policy_kwargs={'net_arch': dict(pi=[128, 128], vf=[128, 128]),
                                       'log_std_init': -1, 'optimizer_kwargs': {'eps': 1e-5}},
                        verbose=0)
            assert digest(fresh.policy) == result['before_sha256'], 'Recorded root must match a fresh seeded network'
            row['random_initialization_reproduced_without_saved_weights'] = True
            shape_env.close()
            break
        parent = ROOT / args['resume']
        assert hashlib.sha256(parent.read_bytes()).hexdigest() == result['resume_checkpoint_file_sha256']
        parent_result = json.loads((parent.parent / 'result.json').read_text())
        assert parent_result['after_sha256'] == result.get('resume_loaded_state_sha256',result['before_sha256'])
        if args.get('reset_log_std') is not None:
            parent_policy = PPO.load(parent, device='musa')
            with torch.no_grad():parent_policy.policy.log_std.fill_(args['reset_log_std'])
            assert digest(parent_policy.policy) == result['before_sha256']
            row['exploration_log_std_reset'] = args['reset_log_std']
        else:assert parent_result['after_sha256'] == result['before_sha256']
        assert parent_result['timesteps'] + result['training_transitions_this_run'] == result['timesteps']
        run = parent.parent
    report = {'from_random_weights_lineage_verified': True,
              'root_to_final': list(reversed(chain)),
              'total_transitions': sum(r['transitions_this_run'] for r in chain),
              'pretrained_actor_or_teacher_loaded': False}
    assert report['total_transitions'] == chain[0]['cumulative_transitions']
    (final / 'scratch-lineage-verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
