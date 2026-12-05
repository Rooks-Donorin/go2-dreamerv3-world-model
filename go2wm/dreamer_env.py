"""Adapter: makes Go2NavEnv look like a DreamerV3 ("embodied") environment.

The official DreamerV3 code talks to environments through a tiny interface:

  env.obs_space  dict of name -> elements.Space   (what observations look like)
  env.act_space  dict of name -> elements.Space   (what actions look like)
  env.step(action_dict) -> observation dict

There is no separate reset(): DreamerV3 sends action['reset'] = True when it
wants a new episode, and the env answers with the first observation of that
episode (is_first=True). Every observation also carries the bookkeeping
fields reward, is_first, is_last and is_terminal, which go straight into the
replay buffer next to the action. Together that is the exam's transition
tuple (obs_x, action, reward, is_first, is_terminal).

Keys starting with "log/" are not seen by the agent; DreamerV3 only
aggregates them into per-episode statistics (we log goals and crashes).
"""

import elements
import embodied
import numpy as np

from . import constants as C
from .env import Go2NavEnv


class Go2Nav(embodied.Env):

  def __init__(self, task='obstacles', seed=None, length=C.EPISODE_STEPS):
    # task is the part after "go2nav_" in --task; only one task exists now,
    # but the name leaves room for variants (e.g. "go2nav_corridors").
    del task
    self._env = Go2NavEnv(seed=seed, episode_steps=length)
    self._done = True

  @property
  def obs_space(self):
    return {
        'lidar': elements.Space(np.float32, (C.LIDAR_RAYS,), 0, C.LIDAR_MAX),
        'goal': elements.Space(np.float32, (2,), -C.GOAL_CLIP, C.GOAL_CLIP),
        'velocity': elements.Space(np.float32, (3,)),
        'prev_action': elements.Space(np.float32, (C.ACTION_DIM,), -1, 1),
        'reward': elements.Space(np.float32),
        'is_first': elements.Space(bool),
        'is_last': elements.Space(bool),
        'is_terminal': elements.Space(bool),
        'log/goal_reached': elements.Space(np.float32),
        'log/collision': elements.Space(np.float32),
        'log/speed': elements.Space(np.float32),
    }

  @property
  def act_space(self):
    return {
        'action': elements.Space(np.float32, (C.ACTION_DIM,), -1, 1),
        'reset': elements.Space(bool),
    }

  def step(self, action):
    if action['reset'] or self._done:
      self._done = False
      obs = self._env.reset()
      return self._format(obs, 0.0, is_first=True)
    obs, reward, terminated, truncated, info = self._env.step(action['action'])
    self._done = terminated or truncated
    return self._format(
        obs, reward, is_last=self._done, is_terminal=terminated,
        goal_reached=float(info['reached']),
        collision=float(info['collided']))

  def _format(self, obs, reward, is_first=False, is_last=False,
              is_terminal=False, goal_reached=0.0, collision=0.0):
    return {
        **{k: np.asarray(v, np.float32) for k, v in obs.items()},
        'reward': np.float32(reward),
        'is_first': is_first,
        'is_last': is_last,
        'is_terminal': is_terminal,
        'log/goal_reached': np.float32(goal_reached),
        'log/collision': np.float32(collision),
        'log/speed': np.float32(np.linalg.norm(obs['velocity'][:2])),
    }

  def render(self, **kwargs):
    return self._env.render(**kwargs)

  def close(self):
    self._env.close()
