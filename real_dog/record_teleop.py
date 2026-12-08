"""Record a human-teleoperated Go2 session into a raw log file.

Runs on the laptop that is plugged into the Go2 with an Ethernet cable
(the usual unitree_sdk2_python setup). While it runs, you drive the dog
with the normal Unitree handheld controller; this script only LISTENS, it
never sends commands, so it cannot make the dog move on its own.

Every 0.1 s (10 Hz, the same rate as the simulator) it stores:

  t            time since start (s)
  pos          (x, y) odometry position (m)            SportModeState.position
  yaw          heading (rad)                           SportModeState.imu_state.rpy[2]
  vel          (vx, vy, wz) measured velocity          SportModeState.velocity, yaw_speed
  stick        (lx, ly, rx, ry) joystick values        WirelessController
  lidar        36 ranges (m), one per 10 degrees,      L1 lidar point cloud,
               body frame, 0 deg = straight ahead      binned (see cloud_to_ranges)

Press Ctrl+C to stop; the log is saved to data/real_dog/raw/<timestamp>.npz.
Then run convert_teleop_to_replay.py to turn raw logs into DreamerV3 replay
episodes.

Usage (Linux):    python real_dog/record_teleop.py --iface enp3s0
Usage (Windows):  python real_dog\record_teleop.py --iface Ethernet
  (the adapter name from `Get-NetAdapter` in PowerShell; see real_dog/README.md)

IMPORTANT - check these on your dog before a long session (see README):
  * topic names: rt/sportmodestate, rt/wirelesscontroller, rt/utlidar/cloud
    (change with --state-topic / --stick-topic / --cloud-topic)
  * which frame the point cloud is in (--cloud-frame odom or body)
  * which frame SportModeState.velocity is in (--velocity-frame)
  Run with --check first: it prints a few decoded messages and a lidar
  "radar" so you can see if obstacles show up in the right direction.
"""

import argparse
import os
import pathlib
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from go2wm import constants as C  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def cloud_to_ranges(points_body, z_min=-0.15, z_max=0.35):
  """Turn a 3D point cloud (body frame, N x 3) into 36 lidar ranges.

  Keep points between z_min and z_max relative to the torso (drops the floor
  and the ceiling), then for each 10-degree sector keep the closest point.
  Sectors with no points read LIDAR_MAX, exactly like a miss in simulation.
  """
  ranges = np.full(C.LIDAR_RAYS, C.LIDAR_MAX, np.float32)
  if len(points_body) == 0:
    return ranges
  p = points_body[(points_body[:, 2] > z_min) & (points_body[:, 2] < z_max)]
  dist = np.hypot(p[:, 0], p[:, 1])
  keep = (dist > 0.05) & (dist < C.LIDAR_MAX)
  p, dist = p[keep], dist[keep]
  ang = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2 * np.pi)
  width = 2 * np.pi / C.LIDAR_RAYS
  sector = np.round(ang / width).astype(int) % C.LIDAR_RAYS
  np.minimum.at(ranges, sector, dist.astype(np.float32))
  return ranges


def parse_pointcloud2(msg):
  """sensor_msgs/PointCloud2 (Unitree DDS version) -> N x 3 float array."""
  offsets = {f.name: f.offset for f in msg.fields}
  raw = np.frombuffer(bytes(msg.data), np.uint8)
  n = msg.width * msg.height
  raw = raw[:n * msg.point_step].reshape(n, msg.point_step)
  xyz = [raw[:, offsets[k]:offsets[k] + 4].copy().view(np.float32)[:, 0]
         for k in ('x', 'y', 'z')]
  pts = np.stack(xyz, -1)
  return pts[np.isfinite(pts).all(-1)]


class Recorder:

  def __init__(self, args):
    self.args = args
    self.lock = threading.Lock()
    self.state = None
    self.stick = np.zeros(4, np.float32)
    self.ranges = np.full(C.LIDAR_RAYS, C.LIDAR_MAX, np.float32)
    self.cloud_count = 0

  # --- DDS callbacks (run in SDK threads) -----------------------------------
  def on_state(self, msg):
    with self.lock:
      self.state = dict(
          pos=np.array(msg.position[:3], np.float64),
          yaw=float(msg.imu_state.rpy[2]),
          vel=np.array([msg.velocity[0], msg.velocity[1], msg.yaw_speed],
                       np.float64))

  def on_stick(self, msg):
    with self.lock:
      self.stick = np.array([msg.lx, msg.ly, msg.rx, msg.ry], np.float32)

  def on_cloud(self, msg):
    pts = parse_pointcloud2(msg)
    with self.lock:
      state = self.state
    if state is None:
      return
    if self.args.cloud_frame == 'odom':
      # World points -> body frame: subtract position, rotate by -yaw.
      d = pts - state['pos']
      c, s = np.cos(state['yaw']), np.sin(state['yaw'])
      pts = np.stack([c * d[:, 0] + s * d[:, 1],
                      -s * d[:, 0] + c * d[:, 1], d[:, 2]], -1)
    ranges = cloud_to_ranges(pts, self.args.z_min, self.args.z_max)
    with self.lock:
      self.ranges = ranges
      self.cloud_count += 1

  # --- 10 Hz sampling --------------------------------------------------------
  def sample(self):
    with self.lock:
      if self.state is None:
        return None
      s = self.state
      vel = s['vel'].copy()
      if self.args.velocity_frame == 'odom':
        c, si = np.cos(s['yaw']), np.sin(s['yaw'])
        vel[:2] = (c * vel[0] + si * vel[1], -si * vel[0] + c * vel[1])
      return dict(pos=s['pos'][:2].copy(), yaw=s['yaw'], vel=vel,
                  stick=self.stick.copy(), lidar=self.ranges.copy())


def radar_string(ranges):
  """Tiny text picture of the 36 ranges: front first, going left."""
  chars = ' .:-=+*#%@'
  out = []
  for r in ranges:
    level = int((1 - min(r, C.LIDAR_MAX) / C.LIDAR_MAX) * (len(chars) - 1))
    out.append(chars[level])
  return '[' + ''.join(out) + ']  (front ... left ... back ... right)'


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--iface', default='', help='network interface to Go2')
  parser.add_argument('--out', default=str(ROOT / 'data/real_dog/raw'))
  parser.add_argument('--state-topic', default='rt/sportmodestate')
  parser.add_argument('--stick-topic', default='rt/wirelesscontroller')
  parser.add_argument('--cloud-topic', default='rt/utlidar/cloud')
  parser.add_argument('--cloud-frame', choices=['odom', 'body'],
                      default='odom')
  parser.add_argument('--velocity-frame', choices=['odom', 'body'],
                      default='odom')
  parser.add_argument('--z-min', type=float, default=-0.15)
  parser.add_argument('--z-max', type=float, default=0.35)
  parser.add_argument('--check', action='store_true',
                      help='print decoded data for 10 s, save nothing')
  args = parser.parse_args()

  from unitree_sdk2py.core.channel import (
      ChannelFactoryInitialize, ChannelSubscriber)
  from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
  from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
      SportModeState_, WirelessController_)

  if os.name == 'nt':
    # The SDK's DDS config writes a log to /tmp; make sure it exists on
    # Windows (it becomes C:\\tmp).
    os.makedirs('/tmp', exist_ok=True)
  if args.iface:
    ChannelFactoryInitialize(0, args.iface)
  else:
    ChannelFactoryInitialize(0)
  rec = Recorder(args)
  subs = []
  for topic, typ, cb in (
      (args.state_topic, SportModeState_, rec.on_state),
      (args.stick_topic, WirelessController_, rec.on_stick),
      (args.cloud_topic, PointCloud2_, rec.on_cloud)):
    sub = ChannelSubscriber(topic, typ)
    sub.Init(cb, 10)
    subs.append(sub)

  print('Waiting for SportModeState ...')
  while rec.sample() is None:
    time.sleep(0.1)
  print('Connected. Drive the dog with the handheld controller.')
  print('Drive FORWARD and turn; backing up cannot be represented (vx >= 0).')
  print('Press Ctrl+C to stop and save.\n')

  log = {k: [] for k in ('t', 'pos', 'yaw', 'vel', 'stick', 'lidar')}
  t0 = time.time()
  next_tick = t0
  try:
    while True:
      next_tick += C.CONTROL_DT
      sample = rec.sample()
      t = time.time() - t0
      log['t'].append(t)
      for k, v in sample.items():
        log[k].append(v)
      n = len(log['t'])
      if args.check or n % 50 == 0:
        print(f't={t:6.1f}s pos=({sample["pos"][0]:+.2f},'
              f'{sample["pos"][1]:+.2f}) yaw={sample["yaw"]:+.2f} '
              f'vel={np.round(sample["vel"], 2)} '
              f'stick={np.round(sample["stick"], 2)} '
              f'clouds={rec.cloud_count}')
        print('   ', radar_string(sample['lidar']))
      if args.check and t > 10:
        print('Check finished; nothing saved.')
        return
      time.sleep(max(0.0, next_tick - time.time()))
  except KeyboardInterrupt:
    pass

  out = pathlib.Path(args.out)
  out.mkdir(parents=True, exist_ok=True)
  name = out / time.strftime('teleop_%Y%m%d_%H%M%S.npz')
  np.savez_compressed(
      name, **{k: np.asarray(v) for k, v in log.items()},
      cloud_frame=args.cloud_frame, velocity_frame=args.velocity_frame,
      rate_hz=C.CONTROL_HZ)
  print(f'\nSaved {len(log["t"])} samples ({log["t"][-1]:.1f} s) to {name}')


if __name__ == '__main__':
  main()
