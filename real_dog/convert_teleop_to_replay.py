"""Convert raw real-dog teleop logs into DreamerV3 replay episodes.

Input:  data/real_dog/raw/*.npz   (from record_teleop.py)
        or *.csv with columns t,x,y,yaw,vx,vy,wz,lx,ly,rx,ry,lidar_0..lidar_35
Output: data/real_dog/replay/*.npz in exactly the same format as the
        simulated episodes (go2wm/episodes.py), so train.py can mix them.

The real dog gives us observations and the human's joystick, but two things
the simulator has are missing, so we reconstruct them:

1. GOALS (hindsight relabeling). A human driving around has no goal
   waypoint. So we say: "the goal was wherever the dog actually ended up a
   few seconds later". The trajectory is cut into chunks of --goal-every
   steps (default 40 = 4 s); the goal of each chunk is the dog's position at
   the end of that chunk. When the chunk ends the dog has, by construction,
   reached its goal, which gives the +10 goal bonus, and the next waypoint
   becomes active. This is the same "sequence of waypoints" structure as in
   simulation.

2. REWARDS and CRASHES. We call go2wm.reward.compute_reward, the same
   function the simulator uses. A "collision" is declared if any lidar range
   drops below --crash-dist (default 0.15 m); the episode then ends with
   is_terminal=True. (Please do not actually crash the real dog!)

Actions: the joystick is turned into (vx, vy, wz) with --stick-scale and
then into the normalized action in [-1, 1] that the agent would have
produced (constants.command_to_action). Use --action-source velocity to use
the measured velocity instead, if your joystick scaling is unknown.

Usage:
  python real_dog/convert_teleop_to_replay.py
  python real_dog/convert_teleop_to_replay.py --raw data/real_dog/raw \
      --out data/real_dog/replay --goal-every 40
"""

import argparse
import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from go2wm import constants as C  # noqa: E402
from go2wm import episodes as episodelib  # noqa: E402
from go2wm import reward as rewardlib  # noqa: E402


def load_raw(path):
  """Read a raw log (.npz from record_teleop.py, or .csv) into arrays."""
  path = pathlib.Path(path)
  if path.suffix == '.npz':
    with np.load(path) as f:
      return dict(t=f['t'], pos=f['pos'], yaw=f['yaw'], vel=f['vel'],
                  stick=f['stick'], lidar=f['lidar'])
  with open(path) as f:
    rows = list(csv.DictReader(f))
  col = lambda k: np.array([float(r[k]) for r in rows])
  return dict(
      t=col('t'), pos=np.stack([col('x'), col('y')], -1), yaw=col('yaw'),
      vel=np.stack([col('vx'), col('vy'), col('wz')], -1),
      stick=np.stack([col(k) for k in ('lx', 'ly', 'rx', 'ry')], -1),
      lidar=np.stack([col(f'lidar_{i}') for i in range(C.LIDAR_RAYS)], -1))


def stick_to_command(stick, scale):
  """Unitree handheld: left stick up (ly>0) = forward, left stick right
  (lx>0) = strafe right (so vy<0), right stick right (rx>0) = turn right
  (so wz<0). `scale` = (vx at full stick, vy at full stick, wz at full)."""
  lx, ly, rx = stick[:, 0], stick[:, 1], stick[:, 2]
  return np.stack([ly * scale[0], -lx * scale[1], -rx * scale[2]], -1)


def body_frame(delta, yaw):
  c, s = np.cos(yaw), np.sin(yaw)
  return np.stack([c * delta[..., 0] + s * delta[..., 1],
                   -s * delta[..., 0] + c * delta[..., 1]], -1)


def segment_moving(raw, min_speed=0.05, min_len=20):
  """Split the log into stretches where the dog is actually moving (drops
  long idle periods at the start/end and while the operator rests)."""
  speed = np.abs(raw['vel'][:, 0]) + np.abs(raw['vel'][:, 1]) + 0.3 * np.abs(
      raw['vel'][:, 2])
  moving = speed > min_speed
  # Close small gaps (< 2 s) so brief stops do not split an episode.
  idx = np.where(moving)[0]
  segments, start = [], None
  for i, j in zip(idx[:-1], idx[1:]):
    if start is None:
      start = i
    if j - i > 20:
      segments.append((start, i + 1))
      start = None
  if start is not None and len(idx):
    segments.append((start, idx[-1] + 1))
  return [(a, b) for a, b in segments if b - a >= min_len]


def convert_segment(raw, a, b, args):
  """Turn raw[a:b] into one or more replay episodes (dicts of arrays)."""
  pos, yaw = raw['pos'][a:b], raw['yaw'][a:b]
  lidar = np.clip(raw['lidar'][a:b], 0, C.LIDAR_MAX).astype(np.float32)
  vel = raw['vel'][a:b].astype(np.float32)
  if args.action_source == 'joystick':
    cmd = stick_to_command(raw['stick'][a:b], args.stick_scale)
  else:
    # The velocity measured one step later is what the command achieved.
    cmd = np.concatenate([vel[1:], vel[-1:]], 0)
  action = C.command_to_action(cmd)

  T = len(pos)
  # Crash = any range under crash_dist. Cut the trajectory there.
  crash = np.where(lidar.min(1) < args.crash_dist)[0]
  crash_t = int(crash[0]) if len(crash) and crash[0] > 0 else None
  if crash_t is not None:
    T = crash_t + 1

  # Hindsight goals: chunk k ends at step end_k; its goal is pos[end_k].
  ends = list(range(args.goal_every, T, args.goal_every))
  if not ends or ends[-1] != T - 1:
    ends.append(T - 1)
  goal_at = np.zeros((T, 2))
  reached = np.zeros(T, bool)
  start = 0
  for e in ends:
    goal_at[start:e + 1] = pos[e]
    reached[e] = True
    start = e + 1
  # The goal shown at step t is the one that is active AFTER step t (after
  # reaching a waypoint the next one appears immediately, as in sim).
  goal_obs = goal_at.copy()
  for k, e in enumerate(ends[:-1]):
    goal_obs[e] = pos[ends[k + 1]]
  goal_body = np.clip(body_frame(goal_obs - pos[:T], yaw[:T]),
                      -C.GOAL_CLIP, C.GOAL_CLIP).astype(np.float32)

  rewards = np.zeros(T, np.float32)
  for t in range(1, T):
    g = goal_at[t]
    d_prev = np.linalg.norm(g - pos[t - 1])
    d_now = np.linalg.norm(g - pos[t])
    collided = crash_t is not None and t == crash_t
    rewards[t] = rewardlib.compute_reward(
        d_prev, d_now, lidar[t].min(), bool(reached[t]) and not collided,
        collided)

  prev_action = np.concatenate([np.zeros((1, 3), np.float32), action[:T - 1]])
  ep = dict(
      lidar=lidar[:T], goal=goal_body, velocity=vel[:T],
      prev_action=prev_action.astype(np.float32),
      action=action[:T].copy(), reward=rewards,
      is_first=np.arange(T) == 0, is_last=np.arange(T) == T - 1,
      is_terminal=(np.arange(T) == T - 1) & (crash_t is not None))
  ep['action'][-1] = 0.0      # the final action is never executed

  # Long episodes are split into EPISODE_STEPS pieces like the sim time limit.
  pieces = []
  for s in range(0, T, C.EPISODE_STEPS):
    e = min(T, s + C.EPISODE_STEPS + 1)
    if e - s < 10:
      continue
    piece = {k: v[s:e].copy() for k, v in ep.items()}
    piece['is_first'][:] = False
    piece['is_first'][0] = True
    piece['is_last'][:] = False
    piece['is_last'][-1] = True
    piece['is_terminal'][:] = False
    piece['is_terminal'][-1] = bool(ep['is_terminal'][e - 1])
    piece['reward'][0] = 0.0
    piece['prev_action'][0] = 0.0
    piece['action'][-1] = 0.0
    pieces.append(piece)
  return pieces


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--raw', default=str(ROOT / 'data/real_dog/raw'))
  parser.add_argument('--out', default=str(ROOT / 'data/real_dog/replay'))
  parser.add_argument('--goal-every', type=int, default=40)
  parser.add_argument('--crash-dist', type=float, default=0.15)
  parser.add_argument('--action-source', choices=['joystick', 'velocity'],
                      default='joystick')
  parser.add_argument('--stick-scale', type=float, nargs=3,
                      default=[C.VX_MAX, C.VY_MAX, C.WZ_MAX],
                      help='vx vy wz reached at full stick deflection')
  args = parser.parse_args()

  raw_files = sorted(pathlib.Path(args.raw).glob('*.npz')) + sorted(
      pathlib.Path(args.raw).glob('*.csv'))
  if not raw_files:
    sys.exit(f'No raw logs in {args.raw}. Record some with record_teleop.py')
  out = pathlib.Path(args.out)
  count = steps = 0
  for path in raw_files:
    raw = load_raw(path)
    segments = segment_moving(raw)
    for si, (a, b) in enumerate(segments):
      for pi, ep in enumerate(convert_segment(raw, a, b, args)):
        name = out / f'{path.stem}_seg{si:02d}_{pi:02d}.npz'
        episodelib.save_episode(
            name, ep, source='real_dog_teleop', raw_file=path.name,
            raw_start=a, raw_end=b, goal_every=args.goal_every,
            action_source=args.action_source)
        count += 1
        steps += len(ep['reward']) - 1
        print(f'{name.name}: {len(ep["reward"]) - 1} steps, '
              f'return {ep["reward"].sum():.2f}, '
              f'crash {bool(ep["is_terminal"][-1])}')
  print(f'\n{count} episodes, {steps} steps -> {out}/')


if __name__ == '__main__':
  main()
