"""Build the MuJoCo model: Unitree Go2 + floor + walled arena + obstacle pool.

The Go2 model is the official one from mujoco_menagerie (vendored under
go2wm/assets/unitree_go2, BSD-3 licensed by Unitree). We change it in three
ways so it fits a *high-level* navigation task:

1. The 6-DoF free joint of the torso is replaced by three planar joints:
   slide-x, slide-y and hinge-yaw. The torso therefore stays level at walking
   height and moves in the plane, exactly like the dog does when you drive it
   with sport.Move(vx, vy, wz) on the real robot. On the real Go2 the onboard
   locomotion controller is what keeps the body level; here the joints do it.

2. Three velocity actuators drive those planar joints. They act like the
   real dog's built-in velocity tracker: you ask for a speed, and the body
   reaches it after a short lag (a first-order response, time constant tau).
   tau is randomized per episode (domain randomization of the dynamics).

3. The leg collision geoms are switched off and a single invisible "bumper"
   box around the whole dog is added. The bumper is what collides with
   obstacles. This keeps contacts simple and makes "did we crash?" a single,
   clear check. The legs are still drawn and animated with a trot (gait.py),
   so videos look like a walking dog.

Obstacles are not created and destroyed every episode (recompiling a model is
slow). Instead we build a fixed *pool* of boxes and cylinders once. At every
reset the randomizer moves the ones it needs into the arena, resizes them, and
parks the rest far away. See obstacles.py. Each obstacle sits in its own
joint-less body, because MuJoCo recomputes a body's pose from the model every
step, so editing model.body_pos / body_quat at reset takes effect right away.
"""

import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import constants as C

ASSET_DIR = pathlib.Path(__file__).parent / 'assets' / 'unitree_go2'

# Collision bit masks. Two geoms touch when (A.contype & B.conaffinity) or
# (B.contype & A.conaffinity) is non-zero.
BUMPER_TYPE, BUMPER_AFF = 2, 1
OBST_TYPE, OBST_AFF = 1, 2
FLOOR_TYPE, FLOOR_AFF = 4, 4          # the floor touches nothing we care about

OBSTACLE_GROUP = 1                    # lidar rays only "see" geom group 1
PARK = np.array([50.0, 50.0, -5.0])   # where unused obstacles wait

LEG_JOINTS = [
    f'{leg}_{part}_joint'
    for leg in ('FL', 'FR', 'RL', 'RR')
    for part in ('hip', 'thigh', 'calf')]


def _patched_go2():
  """Load go2.xml and apply the three modifications described above."""
  tree = ET.parse(ASSET_DIR / 'go2.xml')
  root = tree.getroot()

  # Mesh paths become absolute so we can compile from a string anywhere.
  compiler = root.find('compiler')
  compiler.set('meshdir', str(ASSET_DIR / 'assets'))

  # Turn off the original collision geoms (legs, torso pieces, feet).
  for default in root.iter('default'):
    if default.get('class') == 'collision':
      geom = default.find('geom')
      geom.set('contype', '0')
      geom.set('conaffinity', '0')

  base = root.find('worldbody').find('body')
  assert base.get('name') == 'base'
  base.set('pos', f'0 0 {C.BASE_HEIGHT}')

  # (1) free joint -> planar joints.
  free = base.find('freejoint')
  idx = list(base).index(free)
  base.remove(free)
  planar = [
      dict(name='base_x', type='slide', axis='1 0 0'),
      dict(name='base_y', type='slide', axis='0 1 0'),
      dict(name='base_yaw', type='hinge', axis='0 0 1'),
  ]
  for i, attrs in enumerate(planar):
    el = ET.Element('joint', dict(
        attrs, damping='0', armature='0', frictionloss='0', limited='false'))
    base.insert(idx + i, el)

  # (3) the bumper box: 0.72 m long, 0.36 m wide, covers legs and head.
  ET.SubElement(base, 'geom', {
      'name': 'bumper', 'type': 'box', 'size': '0.36 0.18 0.10',
      'pos': '0.02 0 -0.05', 'rgba': '1 0 0 0', 'group': '3',
      'contype': str(BUMPER_TYPE), 'conaffinity': str(BUMPER_AFF),
      'mass': '0.001', 'condim': '3', 'friction': '0.3 0.005 0.0001'})
  # Lidar origin marker (the real Go2's L1 lidar sits on the head).
  ET.SubElement(base, 'site', {
      'name': 'lidar', 'pos': f'0.28 0 {C.LIDAR_HEIGHT - C.BASE_HEIGHT + 0.0}',
      'size': '0.02', 'rgba': '0 1 1 0.6'})

  # (2) replace the 12 leg torque motors with 3 base velocity actuators.
  # kv values are placeholders; env.py sets them from the inertia and tau.
  actuator = root.find('actuator')
  for child in list(actuator):
    actuator.remove(child)
  for name, limit in (('base_x', 300), ('base_y', 300), ('base_yaw', 60)):
    ET.SubElement(actuator, 'velocity', {
        'name': f'cmd_{name}', 'joint': name, 'kv': '100',
        'forcelimited': 'true', 'forcerange': f'{-limit} {limit}',
        'ctrllimited': 'false'})

  # The keyframe no longer matches the new joint layout; drop it.
  keyframe = root.find('keyframe')
  if keyframe is not None:
    root.remove(keyframe)
  return root


def build_xml():
  """Return the complete scene as an MJCF string."""
  root = _patched_go2()
  root.set('model', 'go2_nav')

  option = root.find('option')
  option.set('timestep', str(C.PHYSICS_DT))

  ET.SubElement(root, 'visual').append(ET.fromstring(
      '<headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" '
      'specular="0 0 0"/>'))
  root.find('visual').append(ET.fromstring(
      '<global offwidth="1280" offheight="720"/>'))

  asset = root.find('asset')
  asset.append(ET.fromstring(
      '<texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" '
      'rgb2="0 0 0" width="512" height="3072"/>'))
  asset.append(ET.fromstring(
      '<texture type="2d" name="grid" builtin="checker" mark="edge" '
      'rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" '
      'width="300" height="300"/>'))
  asset.append(ET.fromstring(
      '<material name="grid" texture="grid" texuniform="true" '
      'texrepeat="2 2" reflectance="0.1"/>'))
  asset.append(ET.fromstring('<material name="box" rgba="0.85 0.55 0.25 1"/>'))
  asset.append(ET.fromstring('<material name="cyl" rgba="0.35 0.65 0.35 1"/>'))
  asset.append(ET.fromstring('<material name="wall" rgba="0.6 0.6 0.65 1"/>'))

  world = root.find('worldbody')
  world.insert(0, ET.fromstring(
      '<light pos="0 0 6" dir="0 0 -1" directional="true" castshadow="false"/>'))
  world.insert(1, ET.fromstring(
      f'<geom name="floor" size="0 0 0.05" type="plane" material="grid" '
      f'contype="{FLOOR_TYPE}" conaffinity="{FLOOR_AFF}"/>'))

  h = C.OBSTACLE_HEIGHT / 2
  common = (f'contype="{OBST_TYPE}" conaffinity="{OBST_AFF}" '
            f'group="{OBSTACLE_GROUP}"')

  # Arena walls (fixed).
  a, t = C.ARENA_HALF, 0.1
  for name, pos, size in (
      ('wall_n', (0, a + t, h), (a + 2 * t, t, h)),
      ('wall_s', (0, -a - t, h), (a + 2 * t, t, h)),
      ('wall_e', (a + t, 0, h), (t, a, h)),
      ('wall_w', (-a - t, 0, h), (t, a, h))):
    world.append(ET.fromstring(
        f'<geom name="{name}" type="box" pos="{pos[0]} {pos[1]} {pos[2]}" '
        f'size="{size[0]} {size[1]} {size[2]}" material="wall" {common}/>'))

  # Obstacle pool (parked; obstacles.py moves them in at reset).
  for i in range(C.N_BOX_POOL):
    world.append(ET.fromstring(
        f'<body name="box{i}_body" pos="{PARK[0] + i} {PARK[1]} {PARK[2]}">'
        f'<geom name="box{i}" type="box" size="0.2 0.2 {h}" material="box" '
        f'{common}/></body>'))
  for i in range(C.N_CYL_POOL):
    world.append(ET.fromstring(
        f'<body name="cyl{i}_body" pos="{PARK[0] - i - 1} {PARK[1]} '
        f'{PARK[2]}"><geom name="cyl{i}" type="cylinder" size="0.2 {h}" '
        f'material="cyl" {common}/></body>'))

  # Goal marker: a mocap body so we can move it freely. Pure visual.
  world.append(ET.fromstring(
      '<body name="goal" mocap="true" pos="2 0 0.05">'
      '<geom type="cylinder" size="0.25 0.02" rgba="1 0.2 0.2 0.8" '
      'contype="0" conaffinity="0" group="2"/>'
      '<geom type="sphere" size="0.08" pos="0 0 0.5" rgba="1 0.2 0.2 0.9" '
      'contype="0" conaffinity="0" group="2"/>'
      '</body>'))

  # A camera that we point at the dog when recording videos.
  world.append(ET.fromstring(
      '<camera name="top" pos="0 0 13" xyaxes="1 0 0 0 1 0" fovy="50"/>'))

  return ET.tostring(root, encoding='unicode')


def build_model():
  model = mujoco.MjModel.from_xml_string(build_xml())
  return model
