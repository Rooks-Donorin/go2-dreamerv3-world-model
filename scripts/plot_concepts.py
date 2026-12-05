"""Figures that explain the three exam concept questions (docs/figures/concept_*).

These are worked calculations, not training results:

  concept_gaussian_vs_categorical.png
      A dog 1.5 m in front of a pillar can pass left or right. We fit (a) one
      Gaussian and (b) a categorical distribution over lateral offsets to the
      same two-way outcome and see which one predicts a state that never
      happens.
  concept_symlog_twohot.png
      symlog vs identity; the two-hot target of a reward; and the size of the
      gradient that a squared-error head vs a two-hot cross-entropy head
      receives as the target reward grows.

Usage:  python scripts/plot_concepts.py
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402

import plot_style as S  # noqa: E402

plt = S.plt
OUT = ROOT / 'docs' / 'figures'


def symlog(x):
  return np.sign(x) * np.log1p(np.abs(x))


def symexp(x):
  return np.sign(x) * np.expm1(np.abs(x))


BINS = np.linspace(-20, 20, 255)        # DreamerV3: 255 bins in symlog space


def twohot(y):
  """Two-hot target exactly as DreamerV3 builds it (in symlog space)."""
  y = symlog(y)
  k = np.clip(np.searchsorted(BINS, y) - 1, 0, len(BINS) - 2)
  w_hi = (y - BINS[k]) / (BINS[k + 1] - BINS[k])
  t = np.zeros(len(BINS))
  t[k], t[k + 1] = 1 - w_hi, w_hi
  return t


def gaussian_vs_categorical():
  rng = np.random.default_rng(0)
  # Half the time the dog goes left of the pillar (-0.6 m), half right.
  outcomes = np.concatenate([rng.normal(-0.6, 0.08, 5000),
                             rng.normal(0.6, 0.08, 5000)])
  mu, sd = outcomes.mean(), outcomes.std()
  edges = np.linspace(-1.2, 1.2, 25)
  probs, _ = np.histogram(outcomes, edges)
  probs = probs / probs.sum()
  centers = (edges[:-1] + edges[1:]) / 2
  x = np.linspace(-1.2, 1.2, 400)

  fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), sharey=False)
  for ax in axes:
    ax.axvspan(-0.25, 0.25, color=S.RED, alpha=0.12)
    ax.text(0, 0.96, 'pillar\n(collision)', transform=ax.get_xaxis_transform(),
            ha='center', va='top', fontsize=8, color=S.TEXT2)
    ax.set_xlabel('predicted lateral position 1 s ahead (m)')
  gauss = np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
  axes[0].plot(x, gauss, color=S.ORANGE)
  axes[0].axvline(mu, color=S.ORANGE, linestyle='--', linewidth=1)
  axes[0].set_title('One Gaussian: peak = mean = straight into the pillar')
  axes[0].set_ylabel('density')
  axes[0].set_ylim(bottom=0)
  axes[1].bar(centers, probs, width=(edges[1] - edges[0]) * 0.85,
              color=S.BLUE)
  axes[1].set_title('Categorical: two separate futures kept apart')
  axes[1].set_ylabel('probability')
  fig.savefig(OUT / 'concept_gaussian_vs_categorical.png')
  plt.close(fig)


def symlog_twohot():
  fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
  x = np.linspace(-100, 100, 1001)
  axes[0].plot(x, x, color=S.TEXT2, linestyle='--', linewidth=1,
               label='identity')
  axes[0].plot(x, symlog(x), color=S.BLUE, label='symlog(x)')
  axes[0].set_ylim(-10, 10)
  axes[0].set_title('symlog squashes large targets')
  axes[0].set_xlabel('x')
  axes[0].legend(loc='lower right')

  y = 7.3
  t = twohot(y)
  idx = np.nonzero(t)[0]
  window = slice(idx[0] - 6, idx[-1] + 7)
  axes[1].bar(symexp(BINS[window]), t[window], width=0.18, color=S.AQUA)
  for i in idx:
    axes[1].text(symexp(BINS[i]), t[i] + 0.03, f'{t[i]:.2f}', ha='center',
                 fontsize=8, color=S.TEXT)
  axes[1].set_title(f'Two-hot target for reward {y}')
  axes[1].set_xlabel('bin value (reward)')
  axes[1].set_ylabel('target probability')
  axes[1].set_ylim(0, 1.1)

  # Gradient w.r.t. the network output when the network currently predicts 0
  # (MSE) or a uniform distribution over bins (two-hot cross-entropy).
  targets = np.array([0.5, 1, 2, 5, 10, 20, 50, 100, 1000])
  mse = np.abs(2 * (0 - targets))
  uniform = np.full(len(BINS), 1 / len(BINS))
  ce = np.array([np.abs(uniform - twohot(v)).sum() for v in targets])
  axes[2].plot(targets, mse, marker='o', color=S.ORANGE,
               label='squared error on raw reward')
  axes[2].plot(targets, ce, marker='o', color=S.BLUE,
               label='two-hot cross-entropy (all bins)')
  axes[2].set_xscale('log')
  axes[2].set_yscale('log')
  axes[2].set_xlabel('size of the true reward')
  axes[2].set_ylabel('gradient size at the output')
  axes[2].set_title('Gradient grows with the target only for MSE')
  axes[2].legend(loc='upper left', fontsize=8)
  fig.tight_layout()
  fig.savefig(OUT / 'concept_symlog_twohot.png')
  plt.close(fig)


def main():
  S.setup()
  OUT.mkdir(parents=True, exist_ok=True)
  gaussian_vs_categorical()
  symlog_twohot()
  print('figures written to', OUT)


if __name__ == '__main__':
  main()
