"""go2wm: a DreamerV3 world model for high-level Unitree Go2 navigation in MuJoCo.

Modules (read them in this order if you are learning the code):

  constants.py      every number that defines the task (rates, ranges, sizes)
  scene.py          builds the MuJoCo model: Go2 + floor + arena + obstacle pool
  obstacles.py      domain randomization: boxes, cylinders, corridors, goals
  gait.py           a simple trot animation for the legs (visual only)
  reward.py         the reward function, shared by the simulator AND the
                    real-dog converter so both datasets mean the same thing
  env.py            Go2NavEnv: plain-Python reset()/step() simulator
  dreamer_env.py    adapter that makes Go2NavEnv look like a DreamerV3 env
  episodes.py       save / load replay episodes as .npz files
  random_policy.py  the "random warm-up" velocity-command policy
"""
