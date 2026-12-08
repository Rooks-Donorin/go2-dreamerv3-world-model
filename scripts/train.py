"""Train DreamerV3 on the Go2 navigation task.

We use the OFFICIAL DreamerV3 code (danijar/dreamerv3, pinned as a git
submodule in third_party/dreamerv3) without modifying it. This script:

  1. loads the official config file, then our configs/go2nav.yaml on top
  2. tells DreamerV3 how to build our environment (go2wm/dreamer_env.py)
  3. runs a training loop that is the official embodied/run/train.py with
     two additions, both marked "GO2 ADDITION" below:
       a. offline data: saved episodes from data/sim_prefill (the random
          warm-up) and, optionally, data/real_dog/replay (converted teleop)
          are loaded into the replay buffer before training starts
       b. random warm-up: until `prefill` random steps exist, the dog is
          driven by random velocity commands, not by the actor network

How training works, in one paragraph: the envs step; every transition goes
into the replay buffer; and every time the env step counter advances by
batch_size * batch_length / train_ratio (= 2 steps with our config) the agent
samples a batch of 16 sequences x 64 steps from replay and does ONE update of
the world model (encoder, RSSM, decoder, reward and continue heads) and of
the actor-critic (trained on H = 15 step imagined rollouts that start from
the states the world model just inferred).

Usage (from the repo root):
  python scripts/train.py --configs go2nav --logdir logdir/go2nav_run1
  python scripts/train.py --configs go2nav go2nav_cpu --logdir logdir/cpu
Any config value can be overridden on the command line, e.g.
  --run.steps 1e5 --run.train_ratio 256 --batch_size 8
Re-running with the same --logdir resumes from the last checkpoint.
Add --run.duration 14400 to stop by itself after 4 hours (wall clock).
"""

import collections
import os
import pathlib
import sys
import time
from functools import partial as bind

# If a ROS environment is sourced, its Python packages (/opt/ros/...) are on
# PYTHONPATH and can shadow this venv's packages. Drop them.
_ros = [p for p in sys.path if '/opt/ros/' in p]
if _ros:
  print('Ignoring ROS Python paths:', ', '.join(_ros))
  sys.path[:] = [p for p in sys.path if '/opt/ros/' not in p]

ROOT = pathlib.Path(__file__).resolve().parents[1]
DREAMER = ROOT / 'third_party' / 'dreamerv3'
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(DREAMER))

if not (DREAMER / 'dreamerv3' / 'main.py').exists():
  sys.exit('DreamerV3 not found. Run:  git submodule update --init')

import elements
import embodied
import numpy as np
import ruamel.yaml as yaml

from dreamerv3 import main as dv3        # official helpers (agent, replay...)

from go2wm import episodes as episodelib
from go2wm.random_policy import RandomCommandPolicy


# ---------------------------------------------------------------------------
# 1. Config: official defaults -> our extra keys -> chosen blocks -> flags
# ---------------------------------------------------------------------------
def load_config(argv):
  official = yaml.YAML(typ='safe').load(
      (DREAMER / 'dreamerv3' / 'configs.yaml').read_text())
  ours = yaml.YAML(typ='safe').load(
      (ROOT / 'configs' / 'go2nav.yaml').read_text())
  defaults = official['defaults']
  extra = ours.pop('extra_defaults')
  defaults['env'].update(extra.pop('env'))
  defaults.update(extra)
  blocks = {**official, **ours}

  parsed, other = elements.Flags(configs=['go2nav']).parse_known(argv)
  config = elements.Config(defaults)
  for name in parsed.configs:
    config = config.update(blocks[name])
  config = elements.Flags(config).parse(other)
  return config.update(logdir=config.logdir.format(
      timestamp=elements.timestamp()))


# ---------------------------------------------------------------------------
# 2. Environment factory (DreamerV3 calls this once per parallel env)
# ---------------------------------------------------------------------------
def make_env(config, index, **overrides):
  suite, task = config.task.split('_', 1)
  assert suite == 'go2nav', f'this script only knows go2nav, got {suite}'
  from go2wm.dreamer_env import Go2Nav
  kwargs = dict(config.env.get('go2nav', {}))
  kwargs.update(overrides)
  if kwargs.pop('use_seed', False):
    kwargs['seed'] = hash((config.seed, index)) % (2 ** 32 - 1)
  env = Go2Nav(task, **kwargs)
  # Same wrappers the official code uses: action normalization/clipping and
  # dtype checks.
  return dv3.wrap_env(env, config)


# Official helpers build the agent with dv3.make_env, so point it at ours.
dv3.make_env = make_env


# ---------------------------------------------------------------------------
# GO2 ADDITION (a): load saved episodes into the replay buffer
# ---------------------------------------------------------------------------
def load_offline(replay, dirs, worker, act_space):
  """Feed every saved episode, step by step, into the replay buffer.

  All episodes from one source share one replay "worker" stream, as if one
  simulator had produced them back to back. That matters: DreamerV3 samples
  64-step windows from a stream, and many random-warm-up episodes are
  shorter than 64 steps (the dog crashes). Within a window, is_first tells
  the RSSM where one episode ends and the next begins.
  """
  total = 0
  for directory in [d.strip() for d in dirs.split(',') if d.strip()]:
    path = pathlib.Path(directory)
    path = path if path.is_absolute() else ROOT / path
    files = sorted(path.glob('*.npz'))
    for file in files:
      ep, _ = episodelib.load_episode(file)
      for t in range(len(ep['reward'])):
        step = {k: ep[k][t] for k in episodelib.OBS_KEYS}
        step.update(
            reward=np.float32(ep['reward'][t]),
            is_first=bool(ep['is_first'][t]),
            is_last=bool(ep['is_last'][t]),
            is_terminal=bool(ep['is_terminal'][t]),
            action=ep['action'][t].astype(act_space['action'].dtype))
        replay.add(step, worker)
      total += len(ep['reward']) - 1
    print(f'Loaded {len(files)} episodes ({total} steps) from {path}')
  return total


def random_policy_fn(num_envs, seed):
  """Batched random warm-up policy with the Driver's (carry, obs) API."""
  policies = [RandomCommandPolicy(seed + i) for i in range(num_envs)]

  def policy(carry, obs):
    acts = []
    for i, pol in enumerate(policies):
      if obs['is_first'][i]:
        pol.reset()
      acts.append(pol(None))
    return carry, {'action': np.stack(acts).astype(np.float32)}, {}
  return policy


# ---------------------------------------------------------------------------
# 3. Training loop (official embodied.run.train + the two additions)
# ---------------------------------------------------------------------------
def train(config):
  args = elements.Config(
      **config.run, replica=config.replica, replicas=config.replicas,
      logdir=config.logdir, batch_size=config.batch_size,
      batch_length=config.batch_length, report_length=config.report_length,
      consec_train=config.consec_train, consec_report=config.consec_report,
      replay_context=config.replay_context)

  agent = dv3.make_agent(config)
  replay = dv3.make_replay(config, 'replay')
  logger = dv3.make_logger(config)

  logdir = elements.Path(args.logdir)
  step = logger.step
  usage = elements.Usage(**args.usage)
  train_agg = elements.Agg()
  epstats = elements.Agg()
  episodes = collections.defaultdict(elements.Agg)
  policy_fps = elements.FPS()
  train_fps = elements.FPS()

  batch_steps = args.batch_size * args.batch_length
  should_train = elements.when.Ratio(args.train_ratio / batch_steps)
  should_log = embodied.LocalClock(args.log_every)
  should_report = embodied.LocalClock(args.report_every)
  should_save = embodied.LocalClock(args.save_every)

  def logfn(tran, worker):
    episode = episodes[worker]
    tran['is_first'] and episode.reset()
    episode.add('score', tran['reward'], agg='sum')
    episode.add('length', 1, agg='sum')
    for key, value in tran.items():
      if key.startswith('log/'):
        episode.add(key + '/sum', value, agg='sum')
        episode.add(key + '/avg', value, agg='avg')
    if tran['is_last']:
      result = episode.result()
      logger.add({'score': result.pop('score'),
                  'length': result.pop('length')}, prefix='episode')
      epstats.add(result)

  fns = [bind(make_env, config, i) for i in range(args.envs)]
  driver = embodied.Driver(fns, parallel=not args.debug)
  driver.on_step(lambda tran, _: step.increment())
  driver.on_step(lambda tran, _: policy_fps.step())
  driver.on_step(replay.add)
  driver.on_step(logfn)

  stream_train = iter(agent.stream(dv3.make_stream(config, replay, 'train')))
  stream_report = iter(agent.stream(dv3.make_stream(config, replay, 'report')))
  carry_train = [agent.init_train(args.batch_size)]
  carry_report = agent.init_report(args.batch_size)

  # GO2 ADDITION (b): no gradient updates until the warm-up is complete.
  warmup = {'done': False}

  def trainfn(tran, worker):
    if not warmup['done'] or len(replay) < args.batch_size:
      return
    for _ in range(should_train(step)):
      batch = next(stream_train)
      carry_train[0], outs, mets = agent.train(carry_train[0], batch)
      train_fps.step(batch_steps)
      if 'replay' in outs:
        replay.update(outs['replay'])
      train_agg.add(mets, prefix='train')
  driver.on_step(trainfn)

  cp = elements.Checkpoint(logdir / 'ckpt')
  cp.step = step
  cp.agent = agent
  cp.replay = replay
  fresh = not cp.exists()
  cp.load_or_save()

  # GO2 ADDITION (a): offline data goes in only on a fresh run (a resumed
  # run already has it inside the checkpointed replay buffer).
  act_space = {k: v for k, v in driver.act_space.items() if k != 'reset'}
  offline_sim = offline_real = 0
  if fresh:
    offline_sim = load_offline(
        replay, config.offline_sim_dirs, 'offline_sim', act_space)
    offline_real = load_offline(
        replay, config.offline_real_dirs, 'offline_real', act_space)
    logger.add({'offline_sim_steps': offline_sim,
                'offline_real_steps': offline_real}, prefix='data')

  # GO2 ADDITION (b): how many live random steps are still needed?
  prefill_left = max(0, config.prefill - offline_sim - int(step)) if fresh \
      else 0
  if prefill_left:
    print(f'Random warm-up: {prefill_left} random-command steps')
    driver.reset()
    driver(random_policy_fn(args.envs, config.seed), steps=prefill_left)
    logger.add({'prefill_steps': prefill_left}, prefix='data')
  warmup['done'] = True
  print(f'Replay holds {len(replay)} sampleable sequences. Training starts.')

  policy = lambda *a: agent.policy(*a, mode='train')
  driver.reset(agent.init_policy)
  should_train(step)              # start counting update credit from here
  # Optional wall-clock limit: --run.duration 14400 stops after 4 hours
  # (0 = no limit). A checkpoint is saved when it stops.
  start_time = time.time()
  while step < args.steps:
    if args.duration and time.time() - start_time > args.duration:
      print(f'Time limit of {args.duration} s reached at step {int(step)}.')
      break
    driver(policy, steps=10)

    if should_report(step) and len(replay):
      agg = elements.Agg()
      for _ in range(args.consec_report * args.report_batches):
        carry_report, mets = agent.report(carry_report, next(stream_report))
        agg.add(mets)
      logger.add(agg.result(), prefix='report')

    if should_log(step):
      logger.add(train_agg.result())
      logger.add(epstats.result(), prefix='epstats')
      logger.add(replay.stats(), prefix='replay')
      logger.add(usage.stats(), prefix='usage')
      logger.add({'fps/policy': policy_fps.result()})
      logger.add({'fps/train': train_fps.result()})
      logger.write()

    if should_save(step):
      cp.save()

  cp.save()
  logger.close()
  driver.close()


def main(argv=None):
  config = load_config(argv if argv is not None else sys.argv[1:])
  logdir = elements.Path(config.logdir)
  logdir.mkdir()
  config.save(logdir / 'config.yaml')
  print('Logdir:', logdir)
  os.chdir(ROOT)
  train(config)


if __name__ == '__main__':
  main()
