"""All the numbers that define the navigation task, in one place.

Keeping them together means the simulator, the random warm-up policy and the
real-dog converter can never silently disagree about, say, the lidar range or
how an action in [-1, 1] maps to a velocity in m/s.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
# The exam asks for a high-level control step of 10-20 Hz. We use 10 Hz, so
# one environment step = 0.1 s. That makes the 5,000-step random warm-up
# exactly 500 s (about 8.3 minutes) of simulated time, matching the
# "first ~8 minutes" in the exam.
CONTROL_HZ = 10
CONTROL_DT = 1.0 / CONTROL_HZ
PHYSICS_DT = 0.005                       # MuJoCo integrator step (200 Hz)
SUBSTEPS = int(round(CONTROL_DT / PHYSICS_DT))   # 20 physics steps per action

EPISODE_STEPS = 500                      # 50 s time limit per episode

# ---------------------------------------------------------------------------
# Actions: 3 normalized numbers in [-1, 1] -> sport.Move(vx, vy, wz)
# ---------------------------------------------------------------------------
# Action 0 -> vx = (a0 + 1) * 0.4      in [0.0, 0.8] m/s (forward only, so the
#                                      dog never backs blindly into things)
# Action 1 -> vy = 0.3 * a1            in [-0.3, 0.3] m/s (sideways strafe)
# Action 2 -> wz = 1.0 * a2            in [-1.0, 1.0] rad/s (turn rate)
ACTION_DIM = 3
VX_MAX = 0.8
VY_MAX = 0.3
WZ_MAX = 1.0


def action_to_command(action):
  """Normalized action in [-1, 1]^3 -> physical (vx, vy, wz) command."""
  a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
  vx = (a[..., 0] + 1.0) * (VX_MAX / 2.0)
  vy = a[..., 1] * VY_MAX
  wz = a[..., 2] * WZ_MAX
  return np.stack([vx, vy, wz], -1)


def command_to_action(command):
  """Inverse of action_to_command. Used by the real-dog converter, which
  starts from velocities and needs the normalized action the agent would
  have produced."""
  c = np.asarray(command, np.float64)
  a0 = c[..., 0] / (VX_MAX / 2.0) - 1.0
  a1 = c[..., 1] / VY_MAX
  a2 = c[..., 2] / WZ_MAX
  return np.clip(np.stack([a0, a1, a2], -1), -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------
LIDAR_RAYS = 36                          # one ray every 10 degrees, full circle
LIDAR_MAX = 4.0                          # metres; "no hit" reads as 4.0
LIDAR_HEIGHT = 0.30                      # ray height above the floor (m)
# Ray i points at angle LIDAR_ANGLES[i] in the robot's body frame.
# Index 0 = straight ahead, angles increase counter-clockwise (to the left).
LIDAR_ANGLES = np.linspace(0, 2 * np.pi, LIDAR_RAYS, endpoint=False)

GOAL_CLIP = 8.0                          # body-frame goal (dx, dy) is clipped

# ---------------------------------------------------------------------------
# World
# ---------------------------------------------------------------------------
ARENA_HALF = 5.0                         # arena is 10 m x 10 m, walled
OBSTACLE_HEIGHT = 0.6                    # every obstacle is 0.6 m tall
N_BOX_POOL = 20                          # boxes available to the randomizer
N_CYL_POOL = 10                          # cylinders available
BASE_HEIGHT = 0.30                       # Go2 torso height while walking
GOAL_RADIUS = 0.5                        # "reached the goal" distance (m)
ROBOT_CLEARANCE = 0.6                    # free space needed to spawn the dog
