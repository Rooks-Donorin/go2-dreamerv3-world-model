"""Figures that describe the collected training data (docs/figures/data_*.png).

  sim_frame.png          the simulated Go2: chase camera + top view
  data_layouts.png       six random reset() layouts (domain randomization)
  data_actions.png       distribution of commanded vx, vy, wz in the prefill
  data_episodes.png      episode length and how episodes ended, per layout
  data_rewards.png       reward values: raw vs symlog (motivates symlog/two-hot)
  data_lidar_episode.png one episode: trajectory + lidar over time

Also plots data/real_dog/replay if it contains episodes.

Usage:  python scripts/plot_data.py
"""

import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402

import plot_style as S  # noqa: E402
from go2wm import constants as C  # noqa: E402
from go2wm import episodes as episodelib  # noqa: E402

plt = S.plt
OUT = ROOT / 'docs' / 'figures'


def load(directory):
  path = ROOT / directory
  return episodelib.load_dir(path) if path.exists() else []


def fig_layouts():
  from go2wm.env import Go2NavEnv
  env = Go2NavEnv(seed=7)
  fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
  for ax in axes.flat:
    env.reset()
    img = env.render(420, 420, camera='top', show_lidar=True)
    ax.imshow(img)
    ax.set_title(f'{env.layout.kind}: {len(env.layout.boxes)} boxes, '
                 f'{len(env.layout.cylinders)} cylinders', fontsize=9)
    ax.axis('off')
  env.close()
  fig.suptitle('Domain randomization: six random reset() layouts '
               '(red disc = goal waypoint)', fontweight='bold')
  fig.savefig(OUT / 'data_layouts.png')
  plt.close(fig)


def fig_sim_frame():
  import imageio
  from go2wm.env import Go2NavEnv
  env = Go2NavEnv(seed=21)
  env.reset()
  for _ in range(12):
    env.step([0.2, 0.0, 0.3])
  follow = env.render(640, 480, camera='follow')
  top = env.render(480, 480, camera='top')
  imageio.imwrite(OUT / 'sim_frame.png', np.concatenate([follow, top], 1))
  env.close()


def fig_actions(sim):
  act = np.concatenate([ep['action'][:-1] for _, ep, _ in sim])
  cmd = C.action_to_command(act)
  names = ['vx forward (m/s)', 'vy sideways (m/s)', 'wz turn rate (rad/s)']
  fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
  for i, ax in enumerate(axes):
    ax.hist(cmd[:, i], bins=30, color=S.BLUE, edgecolor='white',
            linewidth=0.8)
    ax.set_xlabel(names[i])
  axes[0].set_ylabel('steps')
  fig.suptitle(f'Random warm-up commands ({len(act):,} steps): uniform '
               'over the whole action range', fontweight='bold')
  fig.savefig(OUT / 'data_actions.png')
  plt.close(fig)


def fig_episodes(sim):
  lengths = [len(ep['reward']) - 1 for _, ep, _ in sim]
  kinds = [str(m['layout']) for _, _, m in sim]
  crashed = [bool(ep['is_terminal'][-1]) for _, ep, _ in sim]
  fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
  axes[0].hist(lengths, bins=20, color=S.BLUE, edgecolor='white')
  axes[0].set_xlabel('episode length (steps of 0.1 s)')
  axes[0].set_ylabel('episodes')
  axes[0].set_title('Episode lengths')
  layouts = ['clutter', 'corridor', 'mixed']
  crash = [sum(c for c, k in zip(crashed, kinds) if k == l) for l in layouts]
  other = [sum((not c) for c, k in zip(crashed, kinds) if k == l)
           for l in layouts]
  x = np.arange(3)
  axes[1].bar(x, crash, color=S.ORANGE, label='ended in a collision',
              edgecolor='white', linewidth=2)
  axes[1].bar(x, other, bottom=crash, color=S.BLUE,
              label='time limit / end of prefill', edgecolor='white',
              linewidth=2)
  axes[1].set_xticks(x, layouts)
  axes[1].set_ylabel('episodes')
  axes[1].set_title('How episodes ended, by layout type', pad=22)
  axes[1].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2,
                 fontsize=8)
  fig.savefig(OUT / 'data_episodes.png')
  plt.close(fig)


def fig_rewards(sim, real):
  rew = np.concatenate([ep['reward'][1:] for _, ep, _ in sim])
  symlog = np.sign(rew) * np.log1p(np.abs(rew))
  fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
  axes[0].hist(rew, bins=60, color=S.BLUE, edgecolor='white', log=True,
               label='simulator prefill')
  axes[0].set_xlabel('reward per step (raw)')
  axes[0].set_ylabel('steps (log scale)')
  axes[0].set_title('Raw rewards: tiny shaping terms vs +-10 events')
  axes[1].hist(symlog, bins=60, color=S.AQUA, edgecolor='white', log=True)
  axes[1].set_xlabel('symlog(reward)')
  axes[1].set_title('After symlog: one compact range')
  if real:
    rr = np.concatenate([ep['reward'][1:] for _, ep, _ in real])
    axes[0].hist(rr, bins=60, color=S.ORANGE, alpha=0.6, log=True,
                 label='real dog')
    axes[0].legend()
  fig.savefig(OUT / 'data_rewards.png')
  plt.close(fig)


def fig_lidar_episode(sim):
  # Longest episode, for a readable picture.
  _, ep, meta = max(sim, key=lambda e: len(e[1]['reward']))
  fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6),
                           gridspec_kw=dict(width_ratios=[2.2, 1]))
  im = axes[0].imshow(ep['lidar'].T, aspect='auto', cmap='Blues_r',
                      vmin=0, vmax=C.LIDAR_MAX, origin='lower',
                      extent=[0, len(ep['reward']) * C.CONTROL_DT, 0, 360])
  axes[0].set_xlabel('time (s)')
  axes[0].set_ylabel('lidar ray angle (deg, 0 = ahead)')
  axes[0].set_title('Lidar ranges during one warm-up episode')
  axes[0].grid(False)
  fig.colorbar(im, ax=axes[0], label='range (m)')
  t = np.arange(len(ep['reward'])) * C.CONTROL_DT
  axes[1].plot(t, ep['velocity'][:, 0], label='vx (m/s)', color=S.BLUE)
  axes[1].plot(t, ep['velocity'][:, 2], label='wz (rad/s)', color=S.ORANGE)
  axes[1].set_xlabel('time (s)')
  axes[1].set_title('Measured body velocity', pad=22)
  axes[1].legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2,
                 fontsize=8)
  fig.savefig(OUT / 'data_lidar_episode.png')
  plt.close(fig)


def main():
  import argparse
  parser = argparse.ArgumentParser()
  parser.add_argument('--no-render', action='store_true',
                      help='skip the MuJoCo-rendered figures (no GPU/EGL)')
  args = parser.parse_args()
  S.setup()
  OUT.mkdir(parents=True, exist_ok=True)
  sim = load('data/sim_prefill')
  real = load('data/real_dog/replay')
  print(f'sim episodes: {len(sim)}, real-dog episodes: {len(real)}')
  if not args.no_render:
    fig_layouts()
    fig_sim_frame()
  fig_actions(sim)
  fig_episodes(sim)
  fig_rewards(sim, real)
  fig_lidar_episode(sim)
  print('figures written to', OUT)


if __name__ == '__main__':
  main()
