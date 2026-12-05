"""Tests for the environment, the data format and the real-dog converter.

Run from the repo root:   python -m pytest tests -q
"""

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'real_dog'))

from go2wm import constants as C  # noqa: E402
from go2wm import episodes as episodelib  # noqa: E402
from go2wm.env import Go2NavEnv  # noqa: E402
from go2wm.random_policy import RandomCommandPolicy  # noqa: E402


def test_action_mapping_roundtrip():
  a = np.random.default_rng(0).uniform(-1, 1, (100, 3))
  cmd = C.action_to_command(a)
  assert cmd[:, 0].min() >= 0 and cmd[:, 0].max() <= C.VX_MAX
  np.testing.assert_allclose(C.command_to_action(cmd), a, atol=1e-5)


def test_lidar_matches_geometry():
  """Every simulated lidar ray must agree with an exact 2D ray march."""
  env = Go2NavEnv(seed=11)
  for _ in range(5):
    env.reset()
    env.layout.lidar_noise = 0.0
    for _ in range(3):
      env.step(np.random.uniform(-1, 1, 3))
    lidar = env._lidar()
    origin = env.data.site_xpos[env.lidar_site][:2]
    for dist, ang in zip(lidar, C.LIDAR_ANGLES + env.yaw()):
      ts = np.linspace(0, C.LIDAR_MAX, 801)
      clear = [env.layout.clearance(origin[0] + t * np.cos(ang),
                                    origin[1] + t * np.sin(ang)) for t in ts]
      hits = np.where(np.array(clear) <= 0)[0]
      true = ts[hits[0]] if len(hits) else C.LIDAR_MAX
      assert abs(true - dist) < 0.02


def test_velocity_tracking():
  env = Go2NavEnv(seed=1)
  env.reset()
  env.layout.cmd_noise = 0.0
  for _ in range(15):
    obs, *_ = env.step([0.0, 0.0, 0.5])        # vx = 0.4 m/s, wz = 0.5
  np.testing.assert_allclose(obs['velocity'], [0.4, 0.0, 0.5], atol=0.05)


def test_driving_into_walls_terminates():
  env = Go2NavEnv(seed=2)
  env.reset()
  for _ in range(C.EPISODE_STEPS):
    _, reward, terminated, truncated, info = env.step([1.0, 0.0, 0.0])
    if terminated or truncated:
      break
  assert terminated and info['collided'] and reward < -9


def test_prefill_data_is_valid():
  eps = episodelib.load_dir(ROOT / 'data' / 'sim_prefill')
  assert eps, 'run scripts/collect_prefill.py first'
  steps = sum(len(ep['reward']) - 1 for _, ep, _ in eps)
  assert steps == 5000


def _fake_raw_log_from_sim(seed=0, steps=600):
  """A stand-in for a real teleop log, generated in simulation, used ONLY to
  test the converter. It is never saved into data/."""
  env = Go2NavEnv(seed=seed, episode_steps=10_000)
  pol = RandomCommandPolicy(seed)
  obs = env.reset()
  log = {k: [] for k in ('t', 'pos', 'yaw', 'vel', 'stick', 'lidar')}
  for t in range(steps):
    act = pol(obs)
    vx, vy, wz = C.action_to_command(act)
    stick = [-vy / C.VY_MAX, vx / C.VX_MAX, -wz / C.WZ_MAX, 0.0]
    log['t'].append(t * C.CONTROL_DT)
    log['pos'].append(env.position())
    log['yaw'].append(env.yaw())
    log['vel'].append(obs['velocity'])
    log['stick'].append(stick)
    log['lidar'].append(obs['lidar'])
    obs, _, terminated, _, _ = env.step(act)
    if terminated:
      break
  return {k: np.asarray(v) for k, v in log.items()}


def test_converter_produces_valid_episodes(tmp_path):
  import convert_teleop_to_replay as conv
  raw = _fake_raw_log_from_sim()
  raw_dir = tmp_path / 'raw'
  raw_dir.mkdir()
  np.savez(raw_dir / 'fake.npz', **raw)
  out = tmp_path / 'replay'
  sys.argv = ['x', '--raw', str(raw_dir), '--out', str(out)]
  conv.main()
  eps = episodelib.load_dir(out)
  assert eps
  for _, ep, meta in eps:
    episodelib.validate(ep)
    assert str(meta['source']) == 'real_dog_teleop'
    # Hindsight goals are reached, so there must be goal bonuses.
    assert (ep['reward'] > 5).any()


def test_dreamer_env_interface():
  pytest.importorskip('elements')
  sys.path.insert(0, str(ROOT / 'third_party' / 'dreamerv3'))
  pytest.importorskip('embodied')
  from go2wm.dreamer_env import Go2Nav
  env = Go2Nav(seed=0)
  obs = env.step({'action': np.zeros(3, np.float32), 'reset': True})
  assert obs['is_first']
  for key, space in env.obs_space.items():
    assert key in obs
    assert np.asarray(obs[key]).shape == space.shape
  obs = env.step({'action': np.zeros(3, np.float32), 'reset': False})
  assert not obs['is_first']
