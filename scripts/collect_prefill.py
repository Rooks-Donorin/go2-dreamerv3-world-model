"""Random warm-up: collect the 5,000-step prefill dataset into data/sim_prefill.

This is step 1 of DreamerV3 training, run on its own so the data can be
looked at, plotted and committed to the repo. For 5,000 steps (500 s, about
8.3 minutes of simulated time at 10 Hz) the dog is driven by random
sample-and-hold velocity commands, and every episode is saved as one .npz
replay file (format: go2wm/episodes.py).

train.py loads these files into the replay buffer before training starts,
so the random warm-up does not have to be repeated.

Usage:
  python scripts/collect_prefill.py                       # 5,000 steps
  python scripts/collect_prefill.py --steps 20000 --out data/sim_extra
"""

import argparse
import csv
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from go2wm import constants as C
from go2wm.env import Go2NavEnv
from go2wm.episodes import EpisodeRecorder
from go2wm.random_policy import RandomCommandPolicy


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--steps', type=int, default=5000)
  parser.add_argument('--out', default='data/sim_prefill')
  parser.add_argument('--seed', type=int, default=0)
  args = parser.parse_args()

  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  env = Go2NavEnv(seed=args.seed)
  policy = RandomCommandPolicy(seed=args.seed + 1)
  rec = EpisodeRecorder()
  rows = []

  def start_episode():
    obs = env.reset()
    policy.reset()
    return obs, dict(layout=env.layout.kind, boxes=len(env.layout.boxes),
                     cylinders=len(env.layout.cylinders),
                     tau=env.layout.tau, cmd_noise=env.layout.cmd_noise,
                     lidar_noise=env.layout.lidar_noise)

  obs, info0 = start_episode()
  reward, is_first, ep_return, total = 0.0, True, 0.0, 0
  while total < args.steps:
    action = policy(obs)
    last_step = total == args.steps - 1
    # Store (obs_t, action_t, reward_t, is_first, ...) for this row ...
    next_obs, next_reward, terminated, truncated, info = env.step(action)
    rec.add(obs, action, reward, is_first, False, False)
    total += 1
    ep_return += next_reward
    obs, reward, is_first = next_obs, next_reward, False
    if terminated or truncated or last_step:
      # ... and close the episode with the final observation. Its action is
      # never executed, so it is stored as zeros (DreamerV3 does the same).
      rec.add(obs, np.zeros(C.ACTION_DIM, np.float32), reward, False, True,
              bool(terminated))
      index = len(rows)
      name = out / f'episode_{index:04d}.npz'
      length = len(rec)
      rec.save(name, source='sim_random_prefill', seed=args.seed, **info0)
      rows.append(dict(
          file=name.name, steps=length, env_steps=length - 1,
          ret=round(ep_return, 3), goals=info['goals_reached'],
          crashed=bool(terminated), **{k: (round(v, 4) if isinstance(
              v, float) else v) for k, v in info0.items()}))
      print(f'{name.name}: {length - 1:4d} steps, return {ep_return:7.2f}, '
            f'goals {info["goals_reached"]}, crashed {bool(terminated)}, '
            f'layout {info0["layout"]}')
      if not last_step:
        obs, info0 = start_episode()
        reward, is_first, ep_return = 0.0, True, 0.0

  with open(out / 'summary.csv', 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
  print(f'\n{total} environment steps in {len(rows)} episodes -> {out}/')


if __name__ == '__main__':
  main()
