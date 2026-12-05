"""Replay episodes on disk: one .npz file per episode.

Every file in data/sim_prefill/ and data/real_dog/replay/ uses this format,
so the training script can load simulated and real data the same way.

Each key is an array whose first axis is time (T steps):

  lidar        float32 (T, 36)
  goal         float32 (T, 2)
  velocity     float32 (T, 3)
  prev_action  float32 (T, 3)
  action       float32 (T, 3)   action taken AFTER seeing row t's observation
  reward       float32 (T,)     reward received on arriving at row t
  is_first     bool    (T,)     True only on row 0
  is_last      bool    (T,)     True only on the final row
  is_terminal  bool    (T,)     True on the final row if the episode ended
                                for real (a crash), False for a time limit

This is the transition tuple from the exam, (obs, action, reward, is_first,
is_terminal), laid out the way DreamerV3's replay buffer stores it: row 0 has
reward 0 and is_first=True, and the action on the last row is unused.
"""

import pathlib

import numpy as np

OBS_KEYS = ('lidar', 'goal', 'velocity', 'prev_action')
ALL_KEYS = OBS_KEYS + ('action', 'reward', 'is_first', 'is_last',
                       'is_terminal')
DTYPES = dict(
    lidar=np.float32, goal=np.float32, velocity=np.float32,
    prev_action=np.float32, action=np.float32, reward=np.float32,
    is_first=bool, is_last=bool, is_terminal=bool)


class EpisodeRecorder:
  """Collects steps in memory and writes them out as one .npz file."""

  def __init__(self):
    self.steps = []

  def add(self, obs, action, reward, is_first, is_last, is_terminal):
    row = {k: np.asarray(obs[k]) for k in OBS_KEYS}
    row.update(action=np.asarray(action), reward=reward, is_first=is_first,
               is_last=is_last, is_terminal=is_terminal)
    self.steps.append(row)

  def __len__(self):
    return len(self.steps)

  def to_arrays(self):
    return {k: np.stack([s[k] for s in self.steps]).astype(DTYPES[k])
            for k in ALL_KEYS}

  def save(self, path, **metadata):
    save_episode(path, self.to_arrays(), **metadata)
    self.steps = []


def save_episode(path, arrays, **metadata):
  validate(arrays)
  path = pathlib.Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  meta = {f'meta_{k}': np.asarray(v) for k, v in metadata.items()}
  np.savez_compressed(path, **arrays, **meta)


def load_episode(path):
  with np.load(path) as f:
    arrays = {k: f[k] for k in ALL_KEYS}
    meta = {k[5:]: f[k] for k in f.files if k.startswith('meta_')}
  validate(arrays)
  return arrays, meta


def load_dir(directory):
  files = sorted(pathlib.Path(directory).glob('*.npz'))
  return [(f, *load_episode(f)) for f in files]


def validate(ep):
  """Catch format mistakes early (especially in converted real-dog data)."""
  missing = [k for k in ALL_KEYS if k not in ep]
  assert not missing, f'episode is missing keys {missing}'
  T = len(ep['reward'])
  assert T >= 2, 'episode needs at least 2 steps'
  for k in ALL_KEYS:
    assert len(ep[k]) == T, f'{k} has length {len(ep[k])}, expected {T}'
  assert ep['lidar'].shape[1:] == (36,), ep['lidar'].shape
  assert ep['goal'].shape[1:] == (2,), ep['goal'].shape
  assert ep['velocity'].shape[1:] == (3,), ep['velocity'].shape
  assert ep['action'].shape[1:] == (3,), ep['action'].shape
  assert ep['is_first'][0] and not ep['is_first'][1:].any(), 'bad is_first'
  assert ep['is_last'][-1] and not ep['is_last'][:-1].any(), 'bad is_last'
  assert not ep['is_terminal'][:-1].any(), 'is_terminal before the end'
  for k in ALL_KEYS:
    if ep[k].dtype != bool:
      assert np.isfinite(ep[k]).all(), f'{k} has NaN or inf'
  assert np.abs(ep['action']).max() <= 1.0 + 1e-6, 'actions must be in [-1,1]'
