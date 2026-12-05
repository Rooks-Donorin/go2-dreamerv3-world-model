"""Training curves from a DreamerV3 logdir (metrics.jsonl) -> docs/figures.

  train_episode.png     episode return, goals and crashes per episode
  train_world_model.png world-model losses: reconstruction, reward,
                        continue, and the KL dynamics/representation terms
  train_actor_critic.png policy entropy, imagined return, value estimate

Usage:  python scripts/plot_training.py --logdir logdir/go2nav_run1
        [--label "CPU demo run"]
"""

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402

import plot_style as S  # noqa: E402

plt = S.plt
OUT = ROOT / 'docs' / 'figures'


def series(rows, key):
  pts = [(r['step'], r[key]) for r in rows if key in r and
         np.isfinite(r[key])]
  if not pts:
    return np.array([]), np.array([])
  x, y = zip(*pts)
  return np.array(x), np.array(y)


def kfmt(ax):
  ax.xaxis.set_major_formatter(S.matplotlib.ticker.FuncFormatter(
      lambda v, _: f'{v / 1000:.0f}k' if v else '0'))


def panel(ax, rows, key, title, color, smooth=0.6, ylabel=None):
  x, y = series(rows, key)
  if not len(x):
    ax.set_title(title + ' (no data)')
    return
  ax.plot(x, y, color=color, alpha=0.25, linewidth=1)
  ax.plot(x, S.smooth(y, smooth), color=color)
  ax.set_title(title)
  ax.set_xlabel('environment steps')
  kfmt(ax)
  if ylabel:
    ax.set_ylabel(ylabel)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--logdir', required=True)
  parser.add_argument('--label', default='')
  args = parser.parse_args()
  S.setup()
  OUT.mkdir(parents=True, exist_ok=True)
  rows = [json.loads(line) for line in
          open(pathlib.Path(args.logdir) / 'metrics.jsonl')]
  suffix = f' - {args.label}' if args.label else ''

  fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
  panel(axes[0], rows, 'episode/score', 'Episode return', S.BLUE)
  panel(axes[1], rows, 'epstats/log/goal_reached/sum',
        'Goals reached per episode', S.AQUA)
  panel(axes[2], rows, 'episode/length', 'Episode length (steps)', S.ORANGE)
  fig.suptitle('Task performance during training' + suffix,
               fontweight='bold', y=1.04)
  fig.savefig(OUT / 'train_episode.png')
  plt.close(fig)

  fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
  panel(axes[0, 0], rows, 'train/loss/lidar', 'Lidar reconstruction',
        S.BLUE)
  panel(axes[0, 1], rows, 'train/loss/goal', 'Goal reconstruction', S.BLUE)
  panel(axes[0, 2], rows, 'train/loss/velocity', 'Velocity reconstruction',
        S.BLUE)
  panel(axes[1, 0], rows, 'train/loss/rew', 'Reward (two-hot CE)', S.AQUA)
  panel(axes[1, 1], rows, 'train/loss/con', 'Continue flag (BCE)', S.AQUA)
  ax = axes[1, 2]
  # DreamerV3's dynamics loss and representation loss are the SAME KL
  # number with the stop-gradient on different sides, so one line shows both.
  x, y = series(rows, 'train/loss/dyn')
  if len(x):
    ax.plot(x, y, color=S.VIOLET, alpha=0.25, linewidth=1)
    ax.plot(x, S.smooth(y, 0.6), color=S.VIOLET)
  ax.axhline(1.0, color='#999999', linewidth=1, linestyle='--')
  ax.text(0.02, 0.04, 'free bits = 1 nat (KL is not pushed lower)',
          transform=ax.transAxes, color=S.TEXT2, fontsize=8)
  ax.set_title('KL(posterior || prior)')
  ax.set_xlabel('environment steps')
  kfmt(ax)
  fig.suptitle('World-model losses' + suffix, fontweight='bold')
  fig.tight_layout()
  fig.savefig(OUT / 'train_world_model.png')
  plt.close(fig)

  fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
  panel(axes[0], rows, 'train/ent/action', 'Policy entropy', S.VIOLET)
  panel(axes[1], rows, 'train/ret', 'Imagined lambda-return', S.BLUE)
  panel(axes[2], rows, 'train/val', 'Critic value estimate', S.AQUA)
  fig.suptitle('Actor-critic (trained in H = 15 imagined rollouts)' + suffix,
               fontweight='bold', y=1.04)
  fig.savefig(OUT / 'train_actor_critic.png')
  plt.close(fig)
  print('figures written to', OUT)


if __name__ == '__main__':
  main()
