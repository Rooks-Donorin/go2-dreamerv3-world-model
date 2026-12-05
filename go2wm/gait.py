"""A simple trot animation for the 12 leg joints. Visual only.

The navigation agent never controls the legs (just like sport.Move on the
real dog, where Unitree's own controller does the walking). We still swing
the legs so the videos look like a walking Go2: diagonal leg pairs
(front-left + rear-right, front-right + rear-left) move together, half a
cycle apart, at 2.5 steps per second (the Go2 trot frequency from lecture).
"""

import numpy as np

# Standing pose for one leg: hip (abduction), thigh, calf, in radians.
STAND = np.array([0.0, 0.9, -1.8])
TROT_HZ = 2.5
# Phase offset of each leg: FL, FR, RL, RR.
PHASE = np.array([0.0, np.pi, np.pi, 0.0])


def leg_angles(phase, speed, turn):
  """12 joint angles for the current gait phase.

  speed: walking speed in m/s (sets the stride amplitude)
  turn:  yaw rate in rad/s (lets the legs move a bit even when turning
         on the spot)
  """
  amp = np.clip(abs(speed) / 0.8 + abs(turn) * 0.4, 0.0, 1.0)
  q = np.tile(STAND, 4).reshape(4, 3).copy()
  p = phase + PHASE
  q[:, 1] += amp * 0.35 * np.sin(p)                      # thigh swings
  q[:, 2] -= amp * 0.45 * np.maximum(0.0, np.cos(p))     # calf lifts foot
  return q.reshape(-1)
