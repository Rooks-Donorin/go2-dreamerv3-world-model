"""Shared matplotlib style for every figure in docs/figures.

Colors come in a fixed order and always mean the same thing across figures
(e.g. blue = simulated data / DreamerV3, orange = real dog / random).
"""

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
MAGENTA, GREEN, VIOLET, RED = '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'


def setup():
  plt.rcParams.update({
      'figure.dpi': 110, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
      'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
      'axes.labelcolor': TEXT2, 'axes.edgecolor': '#bbbbbb',
      'axes.spines.top': False, 'axes.spines.right': False,
      'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
      'axes.axisbelow': True, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
      'lines.linewidth': 2.0, 'legend.frameon': False,
      'axes.prop_cycle': matplotlib.cycler(color=SERIES),
  })


def smooth(values, weight=0.9):
  """Exponential moving average, like TensorBoard's smoothing slider."""
  out, last = [], None
  for v in values:
    last = v if last is None else weight * last + (1 - weight) * v
    out.append(last)
  return out
