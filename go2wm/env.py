"""Go2NavEnv: the MuJoCo simulator for high-level Go2 navigation.

This is a plain Python environment with reset() and step(), similar to a
Gymnasium env. It knows nothing about DreamerV3; dreamer_env.py adapts it.

What the agent sees each step (the observation x_t, a dict):

  lidar        (36,)  ranges in metres, one ray every 10 degrees, max 4 m
                      (stands in for the Go2's L1 lidar)
  goal         (2,)   where the goal is, in the dog's own frame: (dx, dy) in m
                      (+x = straight ahead, +y = to the left)
  velocity     (3,)   measured (vx, vy, wz) in the body frame
                      (on the real dog: SportModeState velocity + yaw_speed)
  prev_action  (3,)   the action sent last step (helps predict momentum)

What the agent does (the action a_t): 3 numbers in [-1, 1] that become
sport.Move(vx, vy, wz); see constants.action_to_command.

One step = 0.1 s = 20 MuJoCo physics steps.
"""

import mujoco
import numpy as np

from . import constants as C
from . import gait
from . import obstacles
from . import reward as rewardlib
from . import scene


class Go2NavEnv:

  def __init__(self, seed=None, episode_steps=C.EPISODE_STEPS):
    self.rng = np.random.default_rng(seed)
    self.episode_steps = episode_steps
    self.model = scene.build_model()
    self.data = mujoco.MjData(self.model)
    m = self.model

    # Look up the ids we need once, instead of by name every step.
    self.base_body = m.body('base').id
    self.bumper = m.geom('bumper').id
    self.lidar_site = m.site('lidar').id
    self.goal_mocap = m.body('goal').mocapid[0]
    self.base_qpos = [m.joint(n).qposadr[0] for n in
                      ('base_x', 'base_y', 'base_yaw')]
    self.base_qvel = [m.joint(n).dofadr[0] for n in
                      ('base_x', 'base_y', 'base_yaw')]
    self.leg_qpos = np.array([m.joint(n).qposadr[0] for n in scene.LEG_JOINTS])
    self.leg_qvel = np.array([m.joint(n).dofadr[0] for n in scene.LEG_JOINTS])
    self.obstacle_geoms = {
        'box': [m.geom(f'box{i}').id for i in range(C.N_BOX_POOL)],
        'cyl': [m.geom(f'cyl{i}').id for i in range(C.N_CYL_POOL)]}

    # Effective inertia of the three base joints (mass for x/y, rotational
    # inertia for yaw). Used to turn a time constant tau into a gain kv.
    mujoco.mj_forward(m, self.data)
    full = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, full, self.data.qM)
    self.base_inertia = np.diag(full)[self.base_qvel].copy()

    # Lidar ray setup.
    self.geomgroup = np.zeros(6, np.uint8)
    self.geomgroup[scene.OBSTACLE_GROUP] = 1
    self._ray_dist = np.zeros(C.LIDAR_RAYS)

    self.layout = None
    self._renderer = None

  # -------------------------------------------------------------------------
  # reset(): new random world, new dog position, new goal
  # -------------------------------------------------------------------------
  def reset(self):
    m, d, rng = self.model, self.data, self.rng
    mujoco.mj_resetData(m, d)

    # 1. Domain randomization: obstacle layout + dynamics.
    self.layout = obstacles.sample_layout(rng)
    start = obstacles.sample_free_point(rng, self.layout, C.ROBOT_CLEARANCE)
    obstacles.remove_blocking(self.layout, start, C.ROBOT_CLEARANCE)
    obstacles.apply_to_model(m, self.layout, self.obstacle_geoms)

    # Velocity actuator gain kv = inertia / tau gives a first-order response
    # with time constant tau (like the real dog's velocity tracking lag).
    kv = self.base_inertia / self.layout.tau
    for i in range(3):
      m.actuator_gainprm[i, 0] = kv[i]
      m.actuator_biasprm[i, 2] = -kv[i]

    # 2. Place the dog with a random heading.
    d.qpos[self.base_qpos] = (start[0], start[1], rng.uniform(-np.pi, np.pi))
    d.qpos[self.leg_qpos] = gait.leg_angles(0.0, 0.0, 0.0)
    self.gait_phase = 0.0

    # 3. First goal waypoint: free space, at least 2 m away.
    self._new_goal()

    mujoco.mj_forward(m, d)
    self.t = 0
    self.goals_reached = 0
    self.collisions = 0
    self.prev_action = np.zeros(C.ACTION_DIM, np.float32)
    self.goal_dist = self._goal_distance()
    return self._observation()

  def _new_goal(self):
    pos = self.position()
    self.goal = obstacles.sample_free_point(
        self.rng, self.layout, clearance=0.45, avoid=pos, min_dist=2.0)
    self.data.mocap_pos[self.goal_mocap] = (self.goal[0], self.goal[1], 0.02)

  # -------------------------------------------------------------------------
  # step(): apply a velocity command for 0.1 s
  # -------------------------------------------------------------------------
  def step(self, action):
    m, d = self.model, self.data
    action = np.clip(np.asarray(action, np.float32), -1, 1)
    command = C.action_to_command(action)                    # vx, vy, wz
    # Command noise models gait imperfections and small foot slips.
    executed = command + self.rng.normal(0, self.layout.cmd_noise, 3) * (
        1.0, 1.0, 1.5)

    collided = False
    for _ in range(C.SUBSTEPS):
      yaw = d.qpos[self.base_qpos[2]]
      c, s = np.cos(yaw), np.sin(yaw)
      # Body-frame (vx, vy) -> world-frame targets for the slide joints.
      d.ctrl[0] = c * executed[0] - s * executed[1]
      d.ctrl[1] = s * executed[0] + c * executed[1]
      d.ctrl[2] = executed[2]
      # Legs are animated, not simulated: overwrite their angles.
      speed = float(np.hypot(*executed[:2]))
      self.gait_phase += 2 * np.pi * gait.TROT_HZ * C.PHYSICS_DT * (
          1.0 if speed > 0.05 or abs(executed[2]) > 0.1 else 0.0)
      d.qpos[self.leg_qpos] = gait.leg_angles(
          self.gait_phase, speed, executed[2])
      d.qvel[self.leg_qvel] = 0.0
      mujoco.mj_step(m, d)
      collided = collided or self._bumper_contact()

    self.t += 1
    prev_dist = self.goal_dist
    self.goal_dist = self._goal_distance()
    reached = self.goal_dist < C.GOAL_RADIUS
    obs = self._observation(action)
    reward = rewardlib.compute_reward(
        prev_dist, self.goal_dist, obs['lidar'].min(), reached, collided)
    if reached:
      self.goals_reached += 1
      self._new_goal()                 # keep going to the next waypoint
      self.goal_dist = self._goal_distance()
      obs['goal'] = self._goal_body_frame()
    self.collisions += int(collided)
    self.prev_action = action

    terminated = collided              # crash = true end of the episode
    truncated = self.t >= self.episode_steps   # time limit, not a failure
    info = dict(collided=collided, reached=reached,
                goals_reached=self.goals_reached, layout=self.layout.kind,
                position=self.position(), yaw=self.yaw(), command=command)
    return obs, reward, terminated, truncated, info

  # -------------------------------------------------------------------------
  # Sensors
  # -------------------------------------------------------------------------
  def _observation(self, action=None):
    return dict(
        lidar=self._lidar(),
        goal=self._goal_body_frame(),
        velocity=self._body_velocity(),
        prev_action=(np.zeros(3, np.float32) if action is None
                     else np.asarray(action, np.float32)))

  def _lidar(self):
    m, d = self.model, self.data
    origin = d.site_xpos[self.lidar_site].copy()
    angles = C.LIDAR_ANGLES + self.yaw()
    vec = np.stack([np.cos(angles), np.sin(angles),
                    np.zeros_like(angles)], -1).reshape(-1)
    # One mj_ray per beam. (mj_multiRay is faster but its Python signature
    # changes between MuJoCo versions; 36 rays are cheap either way.)
    vec = vec.reshape(C.LIDAR_RAYS, 3)
    geomid = np.zeros(1, np.int32)
    for i in range(C.LIDAR_RAYS):
      self._ray_dist[i] = mujoco.mj_ray(
          m, d, origin, vec[i], self.geomgroup, 1, self.base_body, geomid)
    dist = self._ray_dist.copy()
    dist[(dist < 0) | (dist > C.LIDAR_MAX)] = C.LIDAR_MAX
    dist += self.rng.normal(0, self.layout.lidar_noise, dist.shape)
    return np.clip(dist, 0.0, C.LIDAR_MAX).astype(np.float32)

  def _goal_body_frame(self):
    delta = self.goal - self.position()
    yaw = self.yaw()
    c, s = np.cos(yaw), np.sin(yaw)
    local = np.array([c * delta[0] + s * delta[1],
                      -s * delta[0] + c * delta[1]])
    return np.clip(local, -C.GOAL_CLIP, C.GOAL_CLIP).astype(np.float32)

  def _body_velocity(self):
    vx_w, vy_w, wz = self.data.qvel[self.base_qvel]
    yaw = self.yaw()
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * vx_w + s * vy_w, -s * vx_w + c * vy_w, wz],
                    np.float32)

  def _goal_distance(self):
    return float(np.linalg.norm(self.goal - self.position()))

  def _bumper_contact(self):
    d = self.data
    for i in range(d.ncon):
      con = d.contact[i]
      if con.geom1 == self.bumper or con.geom2 == self.bumper:
        return True
    return False

  def position(self):
    return self.data.qpos[self.base_qpos[:2]].copy()

  def yaw(self):
    return float(self.data.qpos[self.base_qpos[2]])

  # -------------------------------------------------------------------------
  # Rendering (for videos and figures)
  # -------------------------------------------------------------------------
  def render(self, width=640, height=480, camera='follow', show_lidar=True,
             lidar=None):
    """Return an RGB image. camera='follow' chases the dog; 'top' is a
    bird's-eye view of the whole arena."""
    if self._renderer is None or self._renderer.width != width or (
        self._renderer.height != height):
      self._renderer = mujoco.Renderer(self.model, height, width)
    if camera == 'top':
      cam = 'top'
    else:
      cam = mujoco.MjvCamera()
      cam.type = mujoco.mjtCamera.mjCAMERA_FREE
      pos = self.position()
      cam.lookat[:] = (pos[0], pos[1], 0.2)
      cam.distance = 3.5
      cam.azimuth = np.rad2deg(self.yaw()) + 180 - 30
      cam.elevation = -30
    self._renderer.update_scene(self.data, camera=cam)
    if show_lidar:
      self._draw_lidar(self._renderer.scene, lidar)
    return self._renderer.render()

  def _draw_lidar(self, scn, lidar=None):
    if lidar is None:
      lidar = self._lidar()
    origin = self.data.site_xpos[self.lidar_site]
    angles = C.LIDAR_ANGLES + self.yaw()
    for dist, ang in zip(lidar, angles):
      if scn.ngeom >= scn.maxgeom:
        break
      end = origin + dist * np.array([np.cos(ang), np.sin(ang), 0.0])
      hit = dist < C.LIDAR_MAX - 1e-3
      rgba = np.array([1, 0.2, 0.2, 0.7] if hit else [0.2, 0.9, 1, 0.25],
                      np.float32)
      geom = scn.geoms[scn.ngeom]
      mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3),
                          np.zeros(3), np.zeros(9), rgba)
      mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2.0,
                           origin, end)
      scn.ngeom += 1

  def close(self):
    if self._renderer is not None:
      self._renderer.close()
      self._renderer = None
