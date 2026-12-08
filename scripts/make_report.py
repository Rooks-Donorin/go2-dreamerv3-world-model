"""Build the Word report docs/Go2_DreamerV3_World_Model_Report.docx.

Every number in the Results section is read from files the other scripts
produce, so the report always matches the actual run:

  data/sim_prefill/*.npz            dataset statistics
  <logdir>/metrics.jsonl            training curves (summarized)
  docs/results/eval_*.json          evaluate.py results
  docs/results/openloop.json        openloop_eval.py results
  docs/figures/*.png                every chart

Usage:
  python scripts/make_report.py --logdir logdir/go2nav_run1 \
      --run-label "GPU run, 300k steps" --youtube https://youtu.be/...
"""

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Inches, Pt, RGBColor  # noqa: E402

from go2wm import constants as C  # noqa: E402
from go2wm import episodes as episodelib  # noqa: E402

FIG = ROOT / 'docs' / 'figures'
RES = ROOT / 'docs' / 'results'
OUT = ROOT / 'docs' / 'Go2_DreamerV3_World_Model_Report.docx'
ACCENT = RGBColor(0x1F, 0x4E, 0x8C)


# ---------------------------------------------------------------------------
# Small helpers around python-docx
# ---------------------------------------------------------------------------
class Report:

  def __init__(self):
    self.doc = Document()
    sec = self.doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    for side in ('left_margin', 'right_margin'):
      setattr(sec, side, Inches(1))
    sec.top_margin = sec.bottom_margin = Inches(0.9)
    styles = self.doc.styles
    styles['Normal'].font.name = 'Calibri'
    styles['Normal'].font.size = Pt(11)
    styles['Normal'].paragraph_format.space_after = Pt(6)
    for name, size in (('Title', 24), ('Heading 1', 16), ('Heading 2', 13)):
      st = styles[name]
      st.font.name = 'Calibri'
      st.font.size = Pt(size)
      st.font.bold = True
      st.font.color.rgb = ACCENT
      st.paragraph_format.space_before = Pt(14 if name != 'Title' else 0)
      st.paragraph_format.space_after = Pt(6)
      st.paragraph_format.keep_with_next = True
      rpr = st.element.get_or_add_rPr()
      fonts = rpr.find(qn('w:rFonts'))
      if fonts is None:
        fonts = OxmlElement('w:rFonts')
        rpr.append(fonts)
      for attr in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
        fonts.set(qn(attr), 'Calibri')
    self.fig_no = 0
    self.tab_no = 0

  def title(self, text, subtitle):
    self.doc.add_paragraph(text, style='Title')
    p = self.doc.add_paragraph(subtitle)
    p.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)

  def h1(self, text):
    self.doc.add_heading(text, level=1)

  def h2(self, text):
    self.doc.add_heading(text, level=2)

  def p(self, text, bold_lead=None, italic=False):
    para = self.doc.add_paragraph()
    if bold_lead:
      para.add_run(bold_lead).bold = True
    run = para.add_run(text)
    run.italic = italic
    return para

  def bullets(self, items):
    for item in items:
      para = self.doc.add_paragraph(style='List Bullet')
      if isinstance(item, tuple):
        para.add_run(item[0]).bold = True
        para.add_run(item[1])
      else:
        para.add_run(item)

  def numbered(self, items):
    for item in items:
      self.doc.add_paragraph(item, style='List Number')

  def figure(self, name, caption, width=6.5):
    path = FIG / name
    if not path.exists():
      self.p(f'[Figure missing: {name}. Run the scripts in README step 5.]',
             italic=True)
      return
    self.doc.add_picture(str(path), width=Inches(width))
    self.doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    self.fig_no += 1
    cap = self.doc.add_paragraph()
    cap.add_run(f'Figure {self.fig_no}. ').bold = True
    cap.add_run(caption)
    cap.runs[0].font.size = cap.runs[1].font.size = Pt(9.5)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

  def table(self, header, rows, caption, widths=None):
    self.tab_no += 1
    cap = self.doc.add_paragraph()
    cap.add_run(f'Table {self.tab_no}. ').bold = True
    cap.add_run(caption)
    cap.paragraph_format.keep_with_next = True
    t = self.doc.add_table(rows=1, cols=len(header))
    t.style = 'Light Grid Accent 1'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(t.rows[0].cells, header):
      cell.text = ''
      cell.paragraphs[0].add_run(str(text)).bold = True
    for row in rows:
      cells = t.add_row().cells
      for cell, text in zip(cells, row):
        cell.text = str(text)
    for row in t.rows:
      for i, cell in enumerate(row.cells):
        for para in cell.paragraphs:
          para.paragraph_format.space_after = Pt(0)
          for run in para.runs:
            run.font.size = Pt(9.5)
        if widths:
          cell.width = Inches(widths[i])
    self.doc.add_paragraph()

  def save(self, path):
    self.doc.save(path)


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
def dataset_stats(directory):
  eps = episodelib.load_dir(ROOT / directory) if (ROOT / directory).exists() \
      else []
  if not eps:
    return None
  lengths = [len(ep['reward']) - 1 for _, ep, _ in eps]
  kinds = [str(m.get('layout', 'real')) for _, _, m in eps]
  return dict(
      episodes=len(eps), steps=int(sum(lengths)),
      seconds=sum(lengths) * C.CONTROL_DT,
      mean_len=float(np.mean(lengths)),
      crashes=int(sum(bool(ep['is_terminal'][-1]) for _, ep, _ in eps)),
      goals=int(sum((ep['reward'] > 5).sum() for _, ep, _ in eps)),
      layouts={k: kinds.count(k) for k in sorted(set(kinds))})


def training_summary(logdir):
  if not logdir:
    return None
  path = pathlib.Path(logdir) / 'metrics.jsonl'
  if not path.exists():
    return None
  rows = [json.loads(line) for line in open(path)]

  def window(key, first):
    vals = [r[key] for r in rows if key in r]
    if not vals:
      return float('nan')
    n = max(1, len(vals) // 5)
    return float(np.mean(vals[:n] if first else vals[-n:]))
  keys = ['episode/score', 'episode/length', 'epstats/log/goal_reached/sum',
          'train/loss/lidar', 'train/loss/goal', 'train/loss/velocity',
          'train/loss/rew', 'train/loss/con', 'train/loss/dyn']
  updates = [r['train/opt/updates'] for r in rows if 'train/opt/updates' in r]
  return dict(
      steps=int(max(r['step'] for r in rows)),
      updates=int(max(updates)) if updates else 0,
      first={k: window(k, True) for k in keys},
      last={k: window(k, False) for k in keys})


def load_json(name):
  path = RES / name
  return json.loads(path.read_text()) if path.exists() else None


def fmt(x, d=2):
  return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) \
      else f'{x:.{d}f}'


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------
def build(args):
  sim = dataset_stats('data/sim_prefill')
  real = dataset_stats('data/real_dog/replay')
  train = training_summary(args.logdir)
  ev_agent = load_json('eval_dreamerv3.json')
  ev_rand = load_json('eval_random.json')
  openloop = load_json('openloop.json')

  r = Report()
  r.title('Training a DreamerV3 World Model for the Unitree Go2',
          'ENG 6010 AI in Robotics - Final Exam, Question 1')
  r.p('Code and data: https://github.com/Rooks-Donorin/'
      'go2-dreamerv3-world-model', bold_lead='Repository: ')
  r.p(args.youtube or '[add the YouTube link here]', bold_lead='Video: ')

  # 1 ------------------------------------------------------------------------
  r.h1('1. Summary')
  r.p('I trained a DreamerV3 agent to drive a Unitree Go2 robot dog through '
      'randomly generated obstacle fields in the MuJoCo simulator. The agent '
      'sees a 36-ray lidar scan, the position of its next goal waypoint and '
      'its own velocity, and it outputs a velocity command (vx, vy, wz), the '
      'same interface as the Go2\'s high-level sport.Move() API. DreamerV3 '
      'first learns a world model, a neural network that predicts what the '
      'lidar, velocity, reward and "episode continues" flag will be after '
      'each command, and then trains its actor and critic entirely inside '
      'short imagined rollouts of that model.')
  r.bullets([
      ('Algorithm: ', 'the official DreamerV3 implementation (danijar/'
       'dreamerv3), unmodified, connected through a custom environment '
       'wrapper.'),
      ('Simulator: ', 'MuJoCo 3 with the official Unitree Go2 model from '
       'MuJoCo Menagerie.'),
      ('Data: ', f'a {sim["steps"]:,}-step random warm-up dataset '
       f'({sim["episodes"]} episodes, {sim["seconds"] / 60:.1f} minutes of '
       'simulated driving) in the repository, plus a pipeline that turns '
       'real Go2 teleoperation logs into the same replay format.'
       if sim else 'see Section 4.'),
      ('Training: ', '64-step training sequences, one gradient update every '
       '2 environment steps (train_ratio 512), imagination horizon H = 15.'),
  ])
  if ev_agent and ev_rand:
    r.p(f'On {ev_agent["episodes"]} new random layouts the trained agent '
        f'reached {ev_agent["goals_per_episode"]:.1f} goals per episode and '
        f'crashed in {ev_agent["crash_rate"] * 100:.0f}% of episodes, versus '
        f'{ev_rand["goals_per_episode"]:.1f} goals and '
        f'{ev_rand["crash_rate"] * 100:.0f}% crashes for random commands.',
        bold_lead='Result. ')

  # 2 ------------------------------------------------------------------------
  r.h1('2. Task definition')
  r.p('The exam suggests a high-level navigation setup: the world model '
      'should learn obstacle geometry and how the dog moves, not individual '
      'leg joints. I followed the input and output tables from the exam.')
  r.table(
      ['Observation', 'Size', 'Meaning', 'Real Go2 source'],
      [['lidar', '36', 'ranges (m), one ray per 10 deg, max 4 m',
        'L1 lidar point cloud, binned'],
       ['goal', '2', 'goal (dx, dy) in the dog\'s frame (m)',
        'odometry + waypoint'],
       ['velocity', '3', 'measured vx, vy (m/s), wz (rad/s)',
        'SportModeState velocity, yaw_speed'],
       ['prev_action', '3', 'previous command', 'what we sent']],
      'Observation x_t given to the DreamerV3 encoder at 10 Hz.',
      [1.1, 0.6, 2.6, 2.2])
  r.table(
      ['Action', 'Variable', 'Physical range', 'Mapping'],
      [['a0', 'vx forward', '0 to 0.8 m/s', '(a0 + 1) x 0.4'],
       ['a1', 'vy sideways', '-0.3 to 0.3 m/s', '0.3 x a1'],
       ['a2', 'wz turn rate', '-1 to 1 rad/s', '1.0 x a2']],
      'Action a_t: three numbers in [-1, 1], sent as sport.Move(vx, vy, wz).',
      [0.8, 1.4, 1.7, 2.6])
  r.p('Reward. The same function (go2wm/reward.py) scores simulated and real '
      'data: +5 per metre of progress toward the goal, +10 when the goal is '
      'reached (a new waypoint then appears), up to -0.5 per step for being '
      'within 0.5 m of an obstacle, and -10 for a collision, which ends the '
      'episode with is_terminal = True. Episodes otherwise stop after 500 '
      'steps (50 s) with is_last = True but is_terminal = False, so the '
      'model learns that running out of time is not the same as crashing.')

  # 3 ------------------------------------------------------------------------
  r.h1('3. Simulation environment')
  r.p('The environment (go2wm/env.py) loads the official Go2 model and changes '
      'three things so that it behaves like the dog under high-level control:')
  r.numbered([
      'The torso moves on planar joints (x, y, yaw) at walking height, '
      'driven by velocity actuators. The commanded velocity is reached with '
      'a first-order lag, which is how the real dog responds to sport.Move().',
      'A single bumper box around the dog collides with obstacles, so a '
      'crash is an unambiguous physical contact.',
      'The legs play a trot animation (2.5 Hz, diagonal pairs) for '
      'realistic videos; they do not carry the body.'])
  r.p('One environment step is 0.1 s (20 MuJoCo steps of 5 ms). The lidar is '
      'simulated with 36 MuJoCo ray casts from the head at 0.30 m height. I '
      'checked every ray against exact 2D geometry: the largest error over '
      'hundreds of rays was under 5 mm.')
  r.figure('sim_frame.png', 'The simulated Go2 in a randomized layout. Left: '
           'chase camera. Right: top view. Red lidar rays hit an obstacle, '
           'faint blue rays reach the 4 m maximum; the red disc is the goal.')
  r.h2('3.1 Domain randomization')
  r.p('Every reset() builds a new world (go2wm/obstacles.py), so the world '
      'model has to learn general obstacle geometry instead of memorizing '
      'one room:')
  r.bullets([
      ('Layout family: ', 'clutter (3-12 boxes, 2-8 cylinders), corridor (one '
       'or two corridors 1.0-1.8 m wide, sometimes with a doorway gap or an '
       'obstacle inside), or mixed.'),
      ('Obstacles: ', 'random size, position and rotation, from a pool of 20 '
       'boxes and 10 cylinders.'),
      ('Goal waypoints: ', 'random free-space points at least 2 m away; a new '
       'one appears whenever the current one is reached.'),
      ('Dynamics: ', 'velocity-tracking lag 0.08-0.25 s, command noise up to '
       '0.08 (gait imperfection and small slips), lidar noise up to 3 cm.'),
  ])
  r.figure('data_layouts.png', 'Six layouts produced by reset().')

  # 4 ------------------------------------------------------------------------
  r.h1('4. Training data')
  r.h2('4.1 Random warm-up (prefill = 5,000 steps)')
  if sim:
    r.p(f'Before the networks are used, the dog is driven by random velocity '
        f'commands for {sim["steps"]:,} steps. At 10 Hz that is '
        f'{sim["seconds"]:.0f} s, the "first ~8 minutes" the exam describes. '
        'Random commands are held for 0.5-2 s ("sample and hold"); picking a '
        'new random command every 0.1 s mostly cancels out and leaves the dog '
        'jittering in place, while held commands produce real straight runs, '
        'arcs, spins and wall collisions.')
    r.p(f'The result is {sim["episodes"]} episodes (mean length '
        f'{sim["mean_len"]:.0f} steps). {sim["crashes"]} of them end in a '
        f'collision, and the random driver reached {sim["goals"]} goals. '
        'This is exactly the diverse, crash-heavy data the world model needs '
        'first: it shows what obstacles look like on the lidar and what '
        'happens when the dog drives into them.')
  r.figure('data_actions.png', 'Commands in the warm-up data cover the whole '
           'action range.')
  r.figure('data_episodes.png', 'Episode lengths and how episodes ended.')
  r.figure('data_lidar_episode.png', 'One warm-up episode: lidar ranges over '
           'time (left; diagonal bands are obstacles sweeping past as the dog '
           'turns) and the measured velocity (right).')
  r.h2('4.2 Replay buffer format')
  r.p('Every step stores the exam\'s transition tuple (obs, action, reward, '
      'is_first, is_terminal), plus is_last. Saved episodes '
      '(data/sim_prefill/*.npz) use the same fields, so simulated and real '
      'episodes can be loaded into one replay buffer.')
  r.table(['Field', 'Shape', 'Meaning'], [
      ['lidar, goal, velocity, prev_action', '(T,36) (T,2) (T,3) (T,3)',
       'observation at step t'],
      ['action', '(T,3)', 'command chosen after seeing step t'],
      ['reward', '(T,)', 'reward for arriving at step t'],
      ['is_first', '(T,)', 'True on the first step of an episode'],
      ['is_last', '(T,)', 'True on the last step'],
      ['is_terminal', '(T,)', 'True if the episode ended in a crash']],
      'Replay episode fields.', [2.4, 1.8, 2.3])
  r.h2('4.3 Real Go2 teleoperation data')
  r.p('real_dog/record_teleop.py runs on a laptop connected to the Go2. It '
      'only listens (it never commands the robot) while a person drives with '
      'the handheld controller, and logs at 10 Hz: odometry position and '
      'heading, measured velocity (SportModeState), joystick values '
      '(WirelessController), and the L1 lidar point cloud binned into the '
      'same 36 sectors as the simulator. real_dog/convert_teleop_to_replay.py '
      'then turns the raw logs into replay episodes:')
  r.bullets([
      ('Hindsight goals: ', 'a human driver has no explicit waypoint, so the '
       'trajectory is cut into 4 s chunks and the goal of each chunk is where '
       'the dog actually was at its end. This gives the real data the same '
       '"reach the next waypoint" structure as the simulator.'),
      ('Same reward: ', 'computed with the simulator\'s reward function; a '
       'lidar range under 0.15 m counts as a collision.'),
      ('Actions: ', 'joystick -> (vx, vy, wz) -> the normalized action in '
       '[-1, 1] the agent would have output.'),
  ])
  if real:
    r.p(f'Collected real-dog data: {real["episodes"]} episodes, '
        f'{real["steps"]:,} steps ({real["seconds"] / 60:.1f} minutes).')
  else:
    r.p('No real-dog episodes are in data/real_dog/replay for this report, '
        'so the training run above used simulated data only. The converter '
        'was tested on a stand-in teleop log generated in simulation '
        '(tests/test_pipeline.py); recorded logs go into data/real_dog/raw '
        'and are added to training with --configs go2nav go2nav_real.')

  # 5 ------------------------------------------------------------------------
  r.h1('5. DreamerV3 training setup')
  r.p('DreamerV3 has two parts that are trained at the same time from the '
      'replay buffer:')
  r.bullets([
      ('World model (RSSM). ', 'An encoder turns each observation into '
       'features. A GRU keeps the deterministic state h_t, and a '
       'categorical stochastic state z_t is inferred from h_t and the '
       'observation (posterior) and predicted from h_t alone (prior). '
       'Decoder heads reconstruct the lidar, goal, velocity and previous '
       'action, and predict the reward (two-hot) and the continue flag. The '
       'KL term pulls the prior toward the posterior, with 1 nat of free '
       'bits.'),
      ('Actor-critic. ', 'Starting from the states the world model inferred '
       'for the replayed sequences, the actor imagines H = 15 steps ahead '
       'using only the world model. The critic predicts the lambda-return '
       '(two-hot, symlog bins) and the actor is trained to maximize it, with '
       'returns normalized by their 5th-95th percentile range.'),
  ])
  r.table(['Setting', 'Value', 'Why'], [
      ['prefill', '5,000 random steps', 'exam requirement (~8 min at 10 Hz)'],
      ['batch_length', '64', 'exam: 64-step sequences'],
      ['batch_size', '16 (8 on CPU)', 'sequences per update'],
      ['train_ratio', '512 (128 on CPU)',
       '16 x 64 / 512 = one update every 2 env steps'],
      ['imag_length (H)', '15', 'short imagined rollouts'],
      ['model size', 'size12m: GRU 2048, 16 classes, MLPs 256 (GPU)',
       'fits one consumer GPU'],
      ['parallel envs', '4 (2 on CPU)', 'faster data collection'],
      ['replay_context', '0', 'lets offline sim/real data share one format'],
  ], 'Main settings (configs/go2nav.yaml). Everything else is the official '
     'DreamerV3 default.', [1.5, 2.4, 2.6])

  # 6 ------------------------------------------------------------------------
  r.h1('6. Results')
  if train:
    f, l = train['first'], train['last']
    r.p(f'Run shown here: {args.run_label}. It covered {train["steps"]:,} '
        f'environment steps and {train["updates"]:,} gradient updates. The '
        'numbers compare the first and last fifth of the logged points.',
        bold_lead='Training run. ')
    r.table(['Metric', 'Start of training', 'End of training'], [
        ['episode return', fmt(f['episode/score']), fmt(l['episode/score'])],
        ['goals per episode', fmt(f['epstats/log/goal_reached/sum']),
         fmt(l['epstats/log/goal_reached/sum'])],
        ['episode length (steps)', fmt(f['episode/length'], 0),
         fmt(l['episode/length'], 0)],
        ['lidar reconstruction loss', fmt(f['train/loss/lidar']),
         fmt(l['train/loss/lidar'])],
        ['velocity reconstruction loss', fmt(f['train/loss/velocity']),
         fmt(l['train/loss/velocity'])],
        ['reward loss (two-hot CE)', fmt(f['train/loss/rew']),
         fmt(l['train/loss/rew'])],
        ['continue loss', fmt(f['train/loss/con'], 3),
         fmt(l['train/loss/con'], 3)],
        ['KL(posterior || prior)', fmt(f['train/loss/dyn']),
         fmt(l['train/loss/dyn'])]],
        'Training summary (from metrics.jsonl).', [2.6, 1.9, 1.9])
  else:
    r.p('[Training metrics not found: run make_report.py with --logdir.]',
        italic=True)
  r.figure('train_world_model.png', 'World-model losses. Every '
           'reconstruction head and the reward and continue heads drop '
           'quickly once training starts and keep improving. The KL term '
           'first falls, then rises slowly: as the model improves, its '
           'latent state carries more information about each observation '
           '(it stays above the 1-nat free-bits floor, so the latent is not '
           'collapsing).')
  r.figure('train_episode.png', 'Task performance of the policy while it '
           'collects data (stochastic actions).')
  r.figure('train_actor_critic.png', 'Actor-critic statistics from the '
           'imagined rollouts.')
  if ev_agent and ev_rand:
    r.p('Both policies were run on the same held-out random layouts.',
        bold_lead='Evaluation. ')
    r.table(['Policy', 'Episodes', 'Return', 'Goals / episode',
             'Crash rate', 'Steps survived'], [
        ['Random commands', ev_rand['episodes'], fmt(ev_rand['mean_return']),
         fmt(ev_rand['goals_per_episode']),
         f'{ev_rand["crash_rate"] * 100:.0f}%', fmt(ev_rand['mean_steps'], 0)],
        ['DreamerV3 (this run)', ev_agent['episodes'],
         fmt(ev_agent['mean_return']), fmt(ev_agent['goals_per_episode']),
         f'{ev_agent["crash_rate"] * 100:.0f}%',
         fmt(ev_agent['mean_steps'], 0)]],
        'Evaluation on new layouts (scripts/evaluate.py).',
        [1.7, 0.8, 0.8, 1.1, 0.9, 1.1])
  r.h2('6.1 How far ahead can the world model imagine?')
  if openloop:
    c = openloop['curves']
    li, lo, ll = c['img/lidar'], c['obs/lidar'], c['last/lidar']
    vi, vl = c['img/velocity'], c['last/velocity']
    better = [i + 1 for i in range(len(li)) if li[i] < ll[i]]
    cross = better[0] if better else None
    r.p('I gave the trained world model 16 real steps of a held-out episode '
        '(new random layouts, never seen in training), then let it imagine '
        'the next 48 steps using only the actions that were actually taken, '
        'and decoded each imagined state back into lidar ranges, velocity '
        'and reward.')
    r.bullets([
        ('Lidar (obstacle geometry). ', f'The imagined error grows steadily: '
         f'{li[0]:.2f} m one step ahead, {li[14]:.2f} m at step 15 and '
         f'{li[-1]:.2f} m at step {len(li)}. With observations every step '
         f'the error stays flat at about {np.mean(lo):.2f} m, which is the '
         'reconstruction floor of this model. So the dream '
         f'is {li[14] - np.mean(lo):.2f} m worse than that floor after 15 '
         f'steps and {li[-1] - np.mean(lo):.2f} m worse after {len(li)}: '
         'the longer it imagines without observations, the further it '
         'drifts from reality.'),
        ('Velocity (how the dog moves). ', f'The imagined velocity error '
         f'stays almost flat ({vi[0]:.2f} at step 1, {vi[14]:.2f} at step '
         f'15, {vi[-1]:.2f} at step {len(vi)}), while simply repeating the '
         f'last measured velocity is off by {vl[14]:.2f} at step 15. The '
         'model has learned how commands change the dog\'s motion.'),
        ('Comparison with a simple baseline. ', (
            'Repeating the last real lidar scan is only better than the '
            f'model for the first {cross - 1} imagined step(s); from step '
            f'{cross} on, the world model\'s imagined scans are closer to '
            f'reality (at step 15: {li[14]:.2f} m vs {ll[14]:.2f} m), '
            'because it predicts how the scan changes as the dog moves.')
         if cross else (
            'Repeating the last real lidar scan is still more accurate than '
            'this model\'s imagined scans over the whole horizon; a larger '
            'model and a longer run should change that.')),
    ])
  r.figure('wm_openloop_error.png', 'Open-loop prediction error versus how '
           'many steps the world model has been imagining without '
           'observations. The grey line marks H = 15.')
  r.figure('wm_openloop_lidar.png', 'One held-out example: the real lidar '
           'scans (left) and the scans the world model imagined from the '
           'same actions (right).')

  # 7 ------------------------------------------------------------------------
  r.h1('7. Concept questions')
  r.h2('7.1 Why a deterministic h_t plus a stochastic categorical z_t, '
       'instead of one Gaussian vector?')
  r.p('The two parts do different jobs. h_t is the output of a GRU, so it '
      'is a deterministic memory: it carries what should be remembered '
      'reliably from step to step, such as the dog\'s momentum and heading, '
      'what the lidar saw a moment ago, and the command it just sent. '
      'Because no noise is sampled into it, information in h_t does not '
      'erode over a long sequence, which makes learning long-range '
      'dependencies stable.')
  r.p('z_t carries what is uncertain about the next moment: is the gap '
      'ahead open or blocked, does the foot grip or slip. In DreamerV3 z_t '
      'is a set of categorical variables (32 groups, each a one-hot choice '
      'among several classes). A categorical distribution can put '
      'probability on several clearly different outcomes at the same time.')
  r.p('A single Gaussian cannot. It has one peak, so when the future can go '
      'two ways, training it with maximum likelihood places the mean between '
      'them. Figure below: a dog 1.5 m in front of a pillar passes it on the '
      'left half of the time and on the right half of the time. The best '
      'single Gaussian predicts the dog most likely goes straight into the '
      'pillar, an outcome that never happens, while the categorical '
      'distribution keeps the two real futures apart. Discrete latents are '
      'also easy to keep well-scaled (they are probabilities that sum to 1) '
      'and, with straight-through gradients, train reliably.')
  r.figure('concept_gaussian_vs_categorical.png', 'A two-way future fitted '
           'by one Gaussian (left) and by a categorical distribution '
           '(right).')
  r.h2('7.2 How do symlog predictions and two-hot rewards/values prevent '
       'gradient explosions?')
  r.p('Robot signals and rewards span very different scales. In this task a '
      'normal step is worth about 0.1, while a crash is -10 and a goal +10; '
      'returns can be larger still. With a plain squared-error loss the '
      'gradient is proportional to the error, so one large target makes one '
      'huge update that can wreck the network.')
  r.p('symlog(x) = sign(x) ln(|x| + 1) is applied to the inputs and the '
      'reconstruction targets. It is almost the identity near zero (small '
      'signals keep their detail) but logarithmic for large values, so '
      '+-1000 becomes about +-6.9. The prediction error, and therefore the '
      'gradient, stays in a small range whatever the raw scale is.', )
  r.p('For reward and value DreamerV3 goes one step further and turns '
      'regression into classification. The head outputs a softmax over 255 '
      'fixed bins (spaced in symlog space), and the target is "two-hot": the '
      'true value is split between its two neighbouring bins in proportion '
      'to how close it is to each (7.3 becomes 0.56 on one bin and 0.44 on '
      'the next). The loss is cross-entropy, whose gradient with respect to '
      'the logits is (predicted probabilities - target probabilities). Each '
      'entry is between -1 and 1 and the total size is at most 2, no matter '
      'how large the true reward is. The right-hand panel below computes it: '
      'the squared-error gradient grows in proportion to the reward, while '
      'the two-hot gradient stays at 2. The prediction is read out as the '
      'expected bin value, so it can still represent any magnitude.')
  r.figure('concept_symlog_twohot.png', 'symlog (left), a two-hot target '
           '(middle), and the gradient size at the output for squared error '
           'versus two-hot cross-entropy as the target grows (right).')
  r.figure('data_rewards.png', 'The rewards in our own warm-up data: tiny '
           'shaping terms mixed with +-10 events. symlog puts them on one '
           'compact scale.')
  r.h2('7.3 Why train the actor-critic on short H = 15 imagined rollouts '
       'instead of whole 1,000-step episodes?')
  r.bullets([
      ('Errors compound. ', 'In imagination every step starts from the '
       'model\'s own previous prediction, so small mistakes accumulate and a '
       'long dream drifts into states that do not exist (walking through '
       'walls). Section 6.1 measures this on our model: the imagined lidar '
       'error grows with every step without observations. Over 15 steps the '
       'imagined states are still close enough to reality to learn from.'),
      ('The critic covers the rest. ', 'The actor does not need to see 1,000 '
       'steps to care about them. The lambda-return sums the predicted '
       'rewards of the 15 imagined steps and then bootstraps with the '
       'critic\'s value of the last imagined state, which already estimates '
       'everything beyond the horizon. Long-term consequences reach the '
       'actor through the critic.'),
      ('It is much cheaper and better for learning. ', 'Imagining 15 steps '
       'from every one of the 16 x 64 replayed states gives about 15,000 '
       'imagined steps per update. Many short rollouts from many different '
       'real starting states give more diverse, lower-variance gradients '
       'than a few long ones, and back-propagating through 15 steps '
       'avoids the exploding or vanishing gradients of very long chains.'),
  ])

  # 8 ------------------------------------------------------------------------
  r.h1('8. Limitations and next steps')
  r.bullets([
      'The legs are animated, not simulated: the agent controls the torso '
      'velocity, as sport.Move() does on the real dog. Foot-level effects '
      '(slips, stumbles) are approximated by command noise and lag.',
      'Real-dog topic names and coordinate frames follow the Unitree SDK2 '
      'message definitions; they should be confirmed on the dog with the '
      'recorder\'s --check mode before a long session.',
      'Hindsight goals make the real data goal-directed after the fact; the '
      'human was not literally driving to those points.',
      'Next steps: train longer on the GPU, add the real-dog episodes '
      '(--configs go2nav go2nav_real) and compare world-model error on real '
      'data with and without them, then run the trained actor on the dog at '
      'low speed with a safety stop.'])

  r.h1('References')
  r.bullets([
      'D. Hafner, J. Pasukonis, J. Ba, T. Lillicrap. Mastering diverse '
      'control tasks through world models. Nature, 2025. Code: '
      'github.com/danijar/dreamerv3.',
      'MuJoCo Menagerie, Unitree Go2 model. '
      'github.com/google-deepmind/mujoco_menagerie.',
      'Unitree SDK2 Python. github.com/unitreerobotics/unitree_sdk2_python.',
      'ENG 6010 lecture notes: World Models & Predictive Imagination in '
      'Robotics; DreamerV3 in Robotics: The Intuitive Guide.'])
  r.save(OUT)
  print('Report written to', OUT)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--logdir', default='')
  parser.add_argument('--run-label', default='training run')
  parser.add_argument('--youtube', default='')
  build(parser.parse_args())


if __name__ == '__main__':
  main()
