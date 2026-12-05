"""How far ahead can the trained world model "dream" before it drifts?

This produces the evidence for the H = 15 exam question. For held-out
episodes (new random layouts the model never saw) we:

  1. let the world model OBSERVE the first 16 real steps (posterior states),
  2. then IMAGINE the next 48 steps open loop: only the actions that were
     really taken are given, no observations at all,
  3. decode every imagined state back into lidar / goal / velocity / reward
     and compare with what really happened.

The prediction error per imagined step shows how errors compound over the
horizon. Two baselines are drawn for scale: "repeat the last observation"
and the error of the model when it is allowed to see every observation.

Usage:
  python scripts/openloop_eval.py --logdir logdir/go2nav_run1 [--platform cpu]
Writes docs/figures/wm_openloop_error.png, wm_openloop_lidar.png and
docs/results/openloop.json.
"""

import argparse
import importlib.util
import json
import os
import pathlib
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import numpy as np  # noqa: E402

CONTEXT = 16   # observed steps before imagination starts


def patched_report(self, carry, data):
  """Replacement for dreamerv3.agent.Agent.report that returns open-loop
  predictions for our vector observations and the reward (the official
  report only renders open-loop *videos*, for image observations)."""
  import jax
  import jax.numpy as jnp
  carry, obs, prevact, _ = self._apply_replay_context(carry, data)
  (enc_carry, dyn_carry, dec_carry) = carry
  B, T = obs['is_first'].shape
  first = lambda xs: jax.tree.map(lambda x: x[:, :CONTEXT], xs)
  rest = lambda xs: jax.tree.map(lambda x: x[:, CONTEXT:], xs)

  # Closed loop on everything (model sees all observations).
  _, (new_carry, entries, outs, mets) = self.loss(
      carry, obs, prevact, training=False)
  enc_carry2, _, tokens = self.enc(enc_carry, obs, obs['is_first'],
                                   training=False)
  _, _, allfeat = self.dyn.observe(
      dyn_carry, tokens, prevact, obs['is_first'], training=False)
  # Open loop: observe CONTEXT steps, then imagine with the real actions.
  dyn_carry2, _, obsfeat = self.dyn.observe(
      dyn_carry, first(tokens), first(prevact), first(obs['is_first']),
      training=False)
  _, imgfeat, _ = self.dyn.imagine(
      dyn_carry2, rest(prevact), length=T - CONTEXT, training=False)

  metrics = {}
  for name, feat in (('img', imgfeat), ('obs', rest(allfeat))):
    _, _, recons = self.dec(dec_carry, feat, jnp.zeros_like(
        rest(obs['is_first'])), training=False)
    for key in ('lidar', 'goal', 'velocity'):
      # Vector decoders predict in symlog space; symexp maps back to metres.
      x = recons[key].pred()
      metrics[f'{name}/{key}'] = jnp.sign(x) * (jnp.exp(jnp.abs(x)) - 1)
    metrics[f'{name}/reward'] = self.rew(self.feat2tensor(feat), 2).pred()
  for key in ('lidar', 'goal', 'velocity', 'reward'):
    metrics[f'true/{key}'] = rest(obs)[key]
    metrics[f'last/{key}'] = obs[key][:, CONTEXT - 1]
  metrics['true/is_first'] = rest(obs)['is_first']
  return (*new_carry, {k: data[k][:, -1] for k in self.act_space}), metrics


def collect_heldout(n_steps, seed):
  """Fresh random-command episodes with an unseen seed (held-out layouts)."""
  from go2wm.env import Go2NavEnv
  from go2wm.random_policy import RandomCommandPolicy
  env, pol = Go2NavEnv(seed=seed), RandomCommandPolicy(seed)
  steps, obs, reward, first = [], env.reset(), 0.0, True
  while len(steps) < n_steps:
    act = pol(obs)
    nxt, nrew, term, trunc, _ = env.step(act)
    steps.append(dict(**obs, action=act, reward=np.float32(reward),
                      is_first=first, is_last=False, is_terminal=False))
    obs, reward, first = nxt, nrew, False
    if term or trunc:
      steps.append(dict(**obs, action=np.zeros(3, np.float32),
                        reward=np.float32(reward), is_first=False,
                        is_last=True, is_terminal=bool(term)))
      obs, reward, first = env.reset(), 0.0, True
      pol.reset()
  return steps


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--logdir', required=True)
  parser.add_argument('--platform', default='')
  parser.add_argument('--batches', type=int, default=8)
  parser.add_argument('--seed', type=int, default=4242)
  args = parser.parse_args()

  spec = importlib.util.spec_from_file_location(
      'go2_train', ROOT / 'scripts' / 'train.py')
  train = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(train)
  import elements
  import embodied
  from dreamerv3 import agent as agentlib
  agentlib.Agent.report = patched_report

  config = elements.Config.load(elements.Path(args.logdir) / 'config.yaml')
  config = config.update({'report_length': 64})
  if args.platform:
    config = config.update({'jax.platform': args.platform})
  agent = train.dv3.make_agent(config)
  cp = elements.Checkpoint(elements.Path(args.logdir) / 'ckpt')
  cp.agent = agent
  cp.load(keys=['agent'])
  print('Loaded checkpoint at env step', end=' ')
  print(json.loads(open(pathlib.Path(args.logdir) / 'metrics.jsonl')
                   .readlines()[-1])['step'])

  replay = embodied.replay.Replay(length=64, capacity=int(1e5), online=False)
  for step in collect_heldout(20000, args.seed):
    replay.add({k: np.asarray(v) for k, v in step.items()}, 'heldout')
  stream = iter(agent.stream(train.dv3.make_stream(config, replay, 'report')))
  carry = agent.init_report(config.batch_size)

  results = {}
  for _ in range(args.batches):
    carry, mets = agent.report(carry, next(stream))
    # Ignore windows where a new episode starts during imagination.
    valid = ~np.cumsum(mets['true/is_first'], 1).astype(bool)   # (B, H)
    for key in ('lidar', 'goal', 'velocity', 'reward'):
      true = np.asarray(mets[f'true/{key}'], np.float64)
      true = true.reshape(true.shape[:2] + (-1,))
      for name in ('img', 'obs'):
        pred = np.asarray(mets[f'{name}/{key}'], np.float64).reshape(
            true.shape)
        err = np.abs(pred - true).mean(-1)
        results.setdefault(f'{name}/{key}', []).append((err, valid))
      last = np.asarray(mets[f'last/{key}'], np.float64).reshape(
          true.shape[0], 1, -1)
      err = np.abs(last - true).mean(-1)
      results.setdefault(f'last/{key}', []).append((err, valid))
    example = {k: np.asarray(v[0]) for k, v in mets.items()
               if k.startswith(('img/lidar', 'true/lidar'))}

  curves = {}
  for key, chunks in results.items():
    err = np.concatenate([e for e, _ in chunks])
    val = np.concatenate([v for _, v in chunks])
    curves[key] = (np.where(val, err, 0).sum(0) /
                   np.maximum(val.sum(0), 1)).tolist()

  out = ROOT / 'docs' / 'results'
  out.mkdir(parents=True, exist_ok=True)
  with open(out / 'openloop.json', 'w') as f:
    json.dump(dict(context=CONTEXT, curves=curves), f)
  plot(curves, example)


def plot(curves, example):
  import plot_style as S
  from go2wm import constants as C
  S.setup()
  plt = S.plt
  figs = ROOT / 'docs' / 'figures'
  H = len(curves['img/lidar'])
  steps = np.arange(1, H + 1)
  titles = dict(lidar='Lidar range error (m)', velocity='Velocity error',
                reward='Reward prediction error')
  fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
  for ax, key in zip(axes, ('lidar', 'velocity', 'reward')):
    ax.plot(steps, curves[f'img/{key}'], color=S.BLUE,
            label='imagined (open loop)')
    ax.plot(steps, curves[f'obs/{key}'], color=S.AQUA,
            label='observed every step')
    ax.plot(steps, curves[f'last/{key}'], color=S.ORANGE, linestyle='--',
            label='repeat last observation')
    ax.axvline(15, color='#999999', linewidth=1)
    ax.text(15.5, ax.get_ylim()[1] * 0.92, 'H = 15', color=S.TEXT2,
            fontsize=9)
    ax.set_title(titles[key])
    ax.set_xlabel('steps into the imagined future (x 0.1 s)')
  axes[0].set_ylabel('mean absolute error')
  axes[0].legend(loc='lower center', bbox_to_anchor=(1.7, 1.1), ncol=3)
  fig.savefig(figs / 'wm_openloop_error.png')
  plt.close(fig)

  fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
  for ax, key, title in ((axes[0], 'true/lidar', 'What really happened'),
                         (axes[1], 'img/lidar', 'What the world model '
                          'imagined')):
    im = ax.imshow(np.asarray(example[key]).T, aspect='auto', origin='lower',
                   cmap='Blues_r', vmin=0, vmax=C.LIDAR_MAX,
                   extent=[0.5, H + 0.5, 0, 360])
    ax.axvline(15.5, color='white', linewidth=1.5, linestyle='--')
    ax.set_title(title)
    ax.set_xlabel('imagined step (x 0.1 s)')
    ax.grid(False)
  axes[0].set_ylabel('lidar ray angle (deg)')
  fig.colorbar(im, ax=axes, label='range (m)')
  fig.savefig(figs / 'wm_openloop_lidar.png')
  plt.close(fig)
  print('figures written to', figs)


if __name__ == '__main__':
  main()
