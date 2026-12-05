"""The random warm-up policy used to prefill the replay buffer.

For the first 5,000 environment steps DreamerV3 ignores its networks and
sends random velocity commands (vx, vy, wz). That gives the world model a
diverse first dataset: bumps, turns, wall collisions, and the occasional
lucky goal.

Picking a brand-new random action every 0.1 s mostly makes the dog jitter in
place, because opposite commands cancel out. So we use "sample and hold":
pick a random command and keep it for 0.5-2 s, then pick another one. This
covers the action space just as well but produces real trajectories
(straight runs, arcs, spins) that actually reach walls and obstacles.
"""

import numpy as np

from . import constants as C


class RandomCommandPolicy:

  def __init__(self, seed=None, hold_range=(5, 20)):
    self.rng = np.random.default_rng(seed)
    self.hold_range = hold_range
    self.remaining = 0
    self.action = np.zeros(C.ACTION_DIM, np.float32)

  def reset(self):
    self.remaining = 0

  def __call__(self, obs=None):
    if self.remaining <= 0:
      self.action = self.rng.uniform(-1, 1, C.ACTION_DIM).astype(np.float32)
      self.remaining = int(self.rng.integers(*self.hold_range, endpoint=True))
    self.remaining -= 1
    return self.action.copy()
