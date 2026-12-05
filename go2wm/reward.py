"""The reward function, shared by the simulator and the real-dog converter.

Using one function for both datasets matters: the world model learns a
single reward head, so "reward" must mean the same thing whether a step
came from MuJoCo or from the real Go2.

  progress   +5 per metre the dog gets closer to its goal (dense signal)
  goal       +10 when it gets within GOAL_RADIUS of the goal
  proximity  up to -0.5 per step for being closer than 0.5 m to an obstacle
  collision  -10, and the episode terminates (is_terminal = True)

These sizes are deliberately very different (0.01 vs 10). DreamerV3 copes
with that thanks to symlog + two-hot reward prediction, which is one of the
concept questions in the exam.
"""

import numpy as np

from . import constants as C

PROGRESS_SCALE = 5.0
GOAL_BONUS = 10.0
COLLISION_PENALTY = -10.0
PROXIMITY_DIST = 0.5
PROXIMITY_SCALE = 1.0


def compute_reward(prev_goal_dist, goal_dist, min_lidar, reached, collided):
  r = PROGRESS_SCALE * (prev_goal_dist - goal_dist)
  r -= PROXIMITY_SCALE * max(0.0, PROXIMITY_DIST - float(min_lidar))
  if reached:
    r += GOAL_BONUS
  if collided:
    r += COLLISION_PENALTY
  return float(r)


def lidar_min_front(lidar):
  """Smallest range among rays pointing roughly forward (+-60 degrees)."""
  ang = (C.LIDAR_ANGLES + np.pi) % (2 * np.pi) - np.pi
  return float(np.min(np.asarray(lidar)[np.abs(ang) <= np.deg2rad(60)]))
