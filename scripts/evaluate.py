"""Evaluate a trained DreamerV3 agent (or the random baseline) and make videos.

Examples (from the repo root):
  # trained agent from a training logdir, 20 episodes, plus an mp4
  python scripts/evaluate.py --logdir logdir/go2nav_run1 --episodes 20 \
      --video docs/videos/trained.mp4

  # random-command baseline for comparison
  python scripts/evaluate.py --random --episodes 20 --video docs/videos/random.mp4

The video shows a chase camera (left) and a bird's-eye view (right). Red
lidar rays hit an obstacle, faint blue rays did not. The red disc is the
current goal waypoint. Upload the mp4 to YouTube for the exam deliverable.

Results (goals per episode, crash rate, return) are printed and saved to
docs/results/eval_<policy>.json (change with --results).
"""

import argparse
import json
import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'third_party' / 'dreamerv3'))

import numpy as np

from go2wm import constants as C
from go2wm.env import Go2NavEnv
from go2wm.random_policy import RandomCommandPolicy


class DreamerPolicy:
  """Loads the agent from a training logdir and acts one env at a time."""

  def __init__(self, logdir, mode='eval', platform=''):
    import importlib.util
    import elements
    # Reuse train.py's setup (config handling, env factory, agent builder).
    spec = importlib.util.spec_from_file_location(
        'go2_train', ROOT / 'scripts' / 'train.py')
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    config = elements.Config.load(elements.Path(logdir) / 'config.yaml')
    if platform:
      config = config.update({'jax.platform': platform})
    self.agent = train.dv3.make_agent(config)
    cp = elements.Checkpoint(elements.Path(logdir) / 'ckpt')
    cp.agent = self.agent
    cp.load(keys=['agent'])
    self.mode = mode
    self.carry = None

  def reset(self):
    self.carry = self.agent.init_policy(1)

  def __call__(self, obs, is_first):
    batch = {k: np.asarray(v)[None] for k, v in obs.items()}
    batch.update(reward=np.zeros(1, np.float32),
                 is_first=np.array([is_first]),
                 is_last=np.array([False]), is_terminal=np.array([False]))
    self.carry, acts, _ = self.agent.policy(self.carry, batch, mode=self.mode)
    return np.asarray(acts['action'][0], np.float32)


def side_by_side(env, width=640, height=480):
  follow = env.render(width, height, camera='follow')
  top = env.render(height, height, camera='top')
  return np.concatenate([follow, top], axis=1)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--logdir', help='training logdir with ckpt/')
  parser.add_argument('--random', action='store_true')
  parser.add_argument('--episodes', type=int, default=10)
  parser.add_argument('--seed', type=int, default=1000)
  parser.add_argument('--video', default='')
  parser.add_argument('--results', default=str(ROOT / 'docs' / 'results'),
                      help='folder for eval_<policy>.json')
  parser.add_argument('--video-episodes', type=int, default=3)
  parser.add_argument('--platform', default='',
                      help='override jax platform, e.g. cpu')
  parser.add_argument('--stochastic', action='store_true',
                      help="sample actions (mode='train') instead of eval")
  args = parser.parse_args()
  assert args.random or args.logdir, 'give --logdir or --random'

  env = Go2NavEnv(seed=args.seed)
  if args.random:
    policy, name = RandomCommandPolicy(args.seed), 'random'
  else:
    policy = DreamerPolicy(args.logdir,
                           'train' if args.stochastic else 'eval',
                           args.platform)
    name = 'dreamerv3'

  writer = None
  if args.video:
    import imageio
    pathlib.Path(args.video).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.video, format='FFMPEG',
                                fps=C.CONTROL_HZ * 2, codec='libx264',
                                quality=7, macro_block_size=8)

  results = []
  for ep in range(args.episodes):
    obs = env.reset()
    policy.reset()
    is_first, ret, crashed = True, 0.0, False
    for t in range(C.EPISODE_STEPS):
      action = policy(obs) if args.random else policy(obs, is_first)
      is_first = False
      if writer and ep < args.video_episodes:
        frame = side_by_side(env)
        writer.append_data(frame)
        writer.append_data(frame)   # 10 Hz control, 20 fps video
      obs, reward, terminated, truncated, info = env.step(action)
      ret += reward
      if terminated or truncated:
        crashed = terminated
        break
    results.append(dict(episode=ep, steps=t + 1, ret=ret,
                        goals=env.goals_reached, crashed=crashed,
                        layout=env.layout.kind))
    print(f'[{name}] episode {ep}: {t + 1} steps, return {ret:7.2f}, '
          f'goals {env.goals_reached}, crashed {crashed}, '
          f'layout {env.layout.kind}')
  if writer:
    writer.close()
    print('Video saved to', args.video)
  env.close()

  summary = dict(
      policy=name, episodes=len(results),
      mean_return=float(np.mean([r['ret'] for r in results])),
      goals_per_episode=float(np.mean([r['goals'] for r in results])),
      crash_rate=float(np.mean([r['crashed'] for r in results])),
      mean_steps=float(np.mean([r['steps'] for r in results])),
      results=results)
  print(json.dumps({k: v for k, v in summary.items() if k != 'results'},
                   indent=2))
  out_dir = pathlib.Path(args.results)
  out_dir.mkdir(parents=True, exist_ok=True)
  with open(out_dir / f'eval_{name}.json', 'w') as f:
    json.dump(summary, f, indent=2)


if __name__ == '__main__':
  main()
