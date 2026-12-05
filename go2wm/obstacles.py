"""Domain randomization: a new obstacle layout and new goals every episode.

The exam asks that reset() "spawns randomized boxes, cylinders, corridors,
and random goal waypoints every episode" so the world model learns general
obstacle geometry instead of memorizing one room. This file does that.

Every episode picks one of three layout families:

  clutter   3-12 boxes and 2-8 cylinders scattered around the arena
  corridor  one or two corridors made of long walls (1.0-1.8 m wide),
            sometimes with a gap or a small obstacle inside, plus clutter
  mixed     a single corridor plus heavier clutter

Besides geometry we also randomize a few physical properties per episode
(dynamics randomization), so the model does not over-fit one exact dog:

  tau          how fast the dog reaches the commanded velocity (0.08-0.25 s)
  cmd_noise    random noise added to the executed command (slips, uneven gait)
  lidar_noise  standard deviation of lidar range noise (0-3 cm)

We keep a 2D description of every obstacle (shapes list) so that we can
quickly check free space when choosing where to spawn the dog and the goals.
"""

import dataclasses

import numpy as np

from . import constants as C


@dataclasses.dataclass
class Box:
  x: float
  y: float
  hx: float      # half length along the box's own x axis
  hy: float      # half width
  yaw: float

  def distance(self, px, py):
    """Signed distance from point(s) to the box outline (negative inside)."""
    c, s = np.cos(-self.yaw), np.sin(-self.yaw)
    dx, dy = px - self.x, py - self.y
    lx, ly = c * dx - s * dy, s * dx + c * dy
    qx, qy = np.abs(lx) - self.hx, np.abs(ly) - self.hy
    outside = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0))
    inside = np.minimum(np.maximum(qx, qy), 0)
    return outside + inside


@dataclasses.dataclass
class Cylinder:
  x: float
  y: float
  r: float

  def distance(self, px, py):
    return np.hypot(px - self.x, py - self.y) - self.r


@dataclasses.dataclass
class Layout:
  kind: str
  boxes: list
  cylinders: list
  tau: float
  cmd_noise: float
  lidar_noise: float

  def clearance(self, px, py):
    """Distance from a point to the nearest obstacle or arena wall."""
    d = C.ARENA_HALF - max(abs(px), abs(py))
    for shape in self.boxes + self.cylinders:
      d = min(d, float(shape.distance(px, py)))
    return d


def _random_box(rng, lo=0.15, hi=0.6):
  return Box(
      x=rng.uniform(-C.ARENA_HALF + 0.5, C.ARENA_HALF - 0.5),
      y=rng.uniform(-C.ARENA_HALF + 0.5, C.ARENA_HALF - 0.5),
      hx=rng.uniform(lo, hi), hy=rng.uniform(lo, hi),
      yaw=rng.uniform(-np.pi, np.pi))


def _random_cylinder(rng):
  return Cylinder(
      x=rng.uniform(-C.ARENA_HALF + 0.5, C.ARENA_HALF - 0.5),
      y=rng.uniform(-C.ARENA_HALF + 0.5, C.ARENA_HALF - 0.5),
      r=rng.uniform(0.1, 0.35))


def _corridor(rng, boxes, cylinders):
  """Two long parallel walls with a random direction, width and length."""
  cx, cy = rng.uniform(-2, 2, size=2)
  yaw = rng.uniform(-np.pi, np.pi)
  width = rng.uniform(1.0, 1.8)          # free space between the walls
  length = rng.uniform(4.0, 8.0)
  thick = 0.08
  ux, uy = np.cos(yaw), np.sin(yaw)      # along the corridor
  nx, ny = -uy, ux                       # across the corridor
  off = width / 2 + thick
  for side in (-1, 1):
    if rng.random() < 0.35:
      # Split this wall in two, leaving a doorway-sized gap.
      gap = rng.uniform(0.9, 1.4)
      gpos = rng.uniform(-length / 4, length / 4)
      seg1 = (gpos - gap / 2 + length / 2) / 2
      seg2 = (length / 2 - (gpos + gap / 2)) / 2
      for center, half in (
          (-length / 2 + seg1, seg1), (gpos + gap / 2 + seg2, seg2)):
        if half > 0.1:
          boxes.append(Box(
              cx + side * off * nx + center * ux,
              cy + side * off * ny + center * uy, half, thick, yaw))
    else:
      boxes.append(Box(
          cx + side * off * nx, cy + side * off * ny, length / 2, thick, yaw))
  if rng.random() < 0.5:
    # A small obstacle inside the corridor that must be squeezed past.
    t = rng.uniform(-length / 3, length / 3)
    s = rng.uniform(-0.25, 0.25) * width
    cylinders.append(Cylinder(cx + t * ux + s * nx, cy + t * uy + s * ny,
                              rng.uniform(0.08, 0.15)))


def sample_layout(rng):
  kind = rng.choice(['clutter', 'corridor', 'mixed'], p=[0.4, 0.35, 0.25])
  boxes, cylinders = [], []
  if kind == 'clutter':
    n_box, n_cyl = rng.integers(3, 13), rng.integers(2, 9)
  elif kind == 'corridor':
    _corridor(rng, boxes, cylinders)
    if rng.random() < 0.4:
      _corridor(rng, boxes, cylinders)
    n_box, n_cyl = rng.integers(0, 5), rng.integers(0, 4)
  else:
    _corridor(rng, boxes, cylinders)
    n_box, n_cyl = rng.integers(4, 10), rng.integers(3, 8)
  boxes += [_random_box(rng) for _ in range(n_box)]
  cylinders += [_random_cylinder(rng) for _ in range(n_cyl)]
  boxes = boxes[:C.N_BOX_POOL]
  cylinders = cylinders[:C.N_CYL_POOL]
  return Layout(
      kind=str(kind), boxes=boxes, cylinders=cylinders,
      tau=rng.uniform(0.08, 0.25),
      cmd_noise=rng.uniform(0.0, 0.08),
      lidar_noise=rng.uniform(0.0, 0.03))


def sample_free_point(rng, layout, clearance, avoid=None, min_dist=0.0,
                      tries=500):
  """Random (x, y) with at least `clearance` metres of free space around it,
  and at least `min_dist` from the point `avoid` (if given)."""
  lim = C.ARENA_HALF - clearance
  best, best_c = None, -np.inf
  for _ in range(tries):
    x, y = rng.uniform(-lim, lim, size=2)
    if avoid is not None and np.hypot(x - avoid[0], y - avoid[1]) < min_dist:
      continue
    c = layout.clearance(x, y)
    if c >= clearance:
      return np.array([x, y])
    if c > best_c:
      best, best_c = np.array([x, y]), c
  return best   # very crowded layout: fall back to the roomiest point found


def remove_blocking(layout, point, clearance):
  """Delete obstacles that sit on top of a point (used for the spawn)."""
  keep = lambda s: float(s.distance(*point)) >= clearance
  layout.boxes = [b for b in layout.boxes if keep(b)]
  layout.cylinders = [c for c in layout.cylinders if keep(c)]


def apply_to_model(model, layout, geom_ids):
  """Move pool obstacles into place in the MuJoCo model (park the rest).

  Position and heading live on the obstacle's body (body_pos, body_quat);
  the size lives on the geom (geom_size). Tiny height offsets per obstacle
  stop overlapping boxes from flickering in the renderer (z-fighting).
  """
  from .scene import PARK
  h = C.OBSTACLE_HEIGHT / 2
  for i, gid in enumerate(geom_ids['box']):
    bid = model.geom_bodyid[gid]
    hh = h + 0.002 * i
    if i < len(layout.boxes):
      b = layout.boxes[i]
      model.body_pos[bid] = (b.x, b.y, hh)
      model.body_quat[bid] = (np.cos(b.yaw / 2), 0, 0, np.sin(b.yaw / 2))
      model.geom_size[gid] = (b.hx, b.hy, hh)
    else:
      model.body_pos[bid] = PARK + (i, 0, 0)
      model.body_quat[bid] = (1, 0, 0, 0)
      model.geom_size[gid] = (0.05, 0.05, 0.05)
    sx, sy, sz = model.geom_size[gid]
    model.geom_rbound[gid] = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)
    model.geom_aabb[gid] = (0, 0, 0, sx, sy, sz)
  for i, gid in enumerate(geom_ids['cyl']):
    bid = model.geom_bodyid[gid]
    hh = h + 0.002 * i + 0.001
    if i < len(layout.cylinders):
      c = layout.cylinders[i]
      model.body_pos[bid] = (c.x, c.y, hh)
      model.geom_size[gid] = (c.r, hh, 0)
    else:
      model.body_pos[bid] = PARK - (i + 1, 0, 0)
      model.geom_size[gid] = (0.05, 0.05, 0)
    r, hz = model.geom_size[gid][:2]
    model.geom_rbound[gid] = np.sqrt(r ** 2 + hz ** 2)
    model.geom_aabb[gid] = (0, 0, 0, r, r, hz)
