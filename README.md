# DreamerV3 World Model for the Unitree Go2 (MuJoCo)

ENG 6010 AI in Robotics, Final Exam, Question 1.

This repo trains a **DreamerV3 world model** (the official
[danijar/dreamerv3](https://github.com/danijar/dreamerv3) code, unmodified)
for **high-level obstacle-avoiding navigation** of a **Unitree Go2** robot dog in
the **MuJoCo** simulator, and includes the tools to add **real Go2 teleop data**
to the same replay buffer.

The agent looks at a 36-ray lidar scan, the goal position, and its own
velocity, and outputs a velocity command `sport.Move(vx, vy, wz)` 10 times per
second. DreamerV3 learns a model of how the world responds to those commands,
then trains its actor and critic inside that model's imagination.

| Simulated Go2 (chase camera + top view) | Domain randomization |
|---|---|
| ![sim](docs/figures/sim_frame.png) | ![layouts](docs/figures/data_layouts.png) |

**Video (simulation and real dog):** <!-- YOUTUBE --> https://youtu.be/H2q9p0UJQcE https://youtube.com/shorts/YnQRqNSSNUA <!-- /YOUTUBE -->

**Write-up:** [`docs/Go2_DreamerV3_World_Model_Report.docx`](docs/Go2_DreamerV3_World_Model_Report.docx)

---

## Contents

1. [What is in the repo](#what-is-in-the-repo)
2. [Setup (Windows + WSL2 + NVIDIA GPU)](#setup-windows--wsl2--nvidia-gpu)
3. [Run everything](#run-everything)
4. [The task: observations, actions, reward](#the-task-observations-actions-reward)
5. [How each exam requirement is implemented](#how-each-exam-requirement-is-implemented)
6. [Results](#results)
7. [Concept questions](#concept-questions)
8. [Design choices and limitations](#design-choices-and-limitations)
9. [Credits and licenses](#credits-and-licenses)

## What is in the repo

```
go2wm/                      the environment (read the files in this order)
  constants.py              every number that defines the task
  scene.py                  builds the MuJoCo model from the official Go2 model
  obstacles.py              domain randomization: boxes, cylinders, corridors, goals
  gait.py                   trot animation for the legs (visual only)
  reward.py                 reward function shared by sim AND real-dog data
  env.py                    Go2NavEnv: reset() / step() / render()
  dreamer_env.py            adapter to DreamerV3's environment interface
  episodes.py               the .npz replay-episode format
  random_policy.py          random warm-up velocity commands
  assets/unitree_go2/       official Go2 MJCF + meshes from mujoco_menagerie
scripts/
  collect_prefill.py        random warm-up: 5,000 steps -> data/sim_prefill
  train.py                  DreamerV3 training (official code + our env + prefill)
  evaluate.py               evaluate a checkpoint / random baseline, record videos
  openloop_eval.py          how well the world model predicts the future
  plot_data.py              figures of the training data
  plot_training.py          training curves
  make_report.py            builds the Word document in docs/
real_dog/
  record_teleop.py          record handheld-controller driving on the real Go2
  convert_teleop_to_replay.py  raw logs -> DreamerV3 replay episodes
  README.md                 step-by-step real-dog data collection guide
configs/go2nav.yaml         DreamerV3 settings for this task
data/                       the collected training data (see data/README.md)
docs/                       Word report, figures, results, videos
runs/gpu_run/               logs + config of the main GPU run
runs/cpu_demo/              logs + final checkpoint of the CPU demo run
tests/                      tests for the env, data format and converter
third_party/dreamerv3       official DreamerV3, pinned git submodule
```

## Setup (Windows + WSL2 + NVIDIA GPU)

The official DreamerV3 code uses JAX, which runs on NVIDIA GPUs under Linux.
On Windows that means WSL2 (Ubuntu inside Windows), which can use your GPU
directly.

1. Update your normal **Windows** NVIDIA driver. Do not install a Linux driver
   inside WSL.
2. In PowerShell: `wsl --install -d Ubuntu-24.04`, then open Ubuntu.
3. In Ubuntu, check the GPU is visible: `nvidia-smi`.
4. Clone and set up:

```bash
git clone --recursive https://github.com/Rooks-Donorin/go2-dreamerv3-world-model.git
cd go2-dreamerv3-world-model
bash setup_wsl.sh            # Python 3.11 venv, CUDA JAX, MuJoCo, runs the tests
source .venv/bin/activate
```

If you have ROS sourced in `~/.bashrc` (e.g. ROS 2 Jazzy), run `unset PYTHONPATH`
in the terminal before using this repo; ROS's Python packages otherwise leak
into the venv (symptom: `No module named 'lark'` from a launch_testing pytest plugin).

No GPU? Install `jax==0.4.33` instead of `jax[cuda12]` and add the
`go2nav_cpu` config block (smaller networks).

Videos are rendered off-screen with `MUJOCO_GL=egl`. If that fails inside WSL,
use `export MUJOCO_GL=osmesa` (slower, but works everywhere).

## Run everything

```bash
# 1. Random warm-up data (already in the repo; this regenerates it, ~10 s)
python scripts/collect_prefill.py

# 2. Train DreamerV3 (GPU). Resumes automatically if run again.
#    --run.duration 14400 stops it by itself after 4 hours of wall-clock time.
python scripts/train.py --configs go2nav --logdir logdir/go2nav_run1 --run.duration 14400
#    ...then evaluate + plot + copy results into the repo + push, in one go:
bash scripts/finish_gpu_run.sh logdir/go2nav_run1
#    ...with real-dog data mixed in:
python scripts/train.py --configs go2nav go2nav_real --logdir logdir/go2nav_real
#    ...on CPU (tiny model):
python scripts/train.py --configs go2nav go2nav_cpu --logdir logdir/cpu

# 3. Watch training live in the browser (optional)
python -m scope.viewer --basedir logdir --port 8000

# 4. Evaluate and make videos for YouTube
#    (try it right away on the included demo checkpoint: --logdir runs/cpu_demo)
python scripts/evaluate.py --logdir logdir/go2nav_run1 --episodes 20 --video docs/videos/trained.mp4
python scripts/evaluate.py --random --episodes 20 --video docs/videos/random.mp4

# 5. Figures and the Word report
python scripts/plot_data.py
python scripts/plot_training.py --logdir logdir/go2nav_run1 --label "GPU run"
python scripts/openloop_eval.py --logdir logdir/go2nav_run1
python scripts/make_report.py
```

Only a Windows laptop without a GPU? It can still record and convert real-dog
data and build the Word report: see "Windows laptop setup" in
`real_dog/README.md` (`requirements-laptop.txt`, no WSL needed).

How long does training take? A full 300,000-step run is about 8 hours of
simulated driving. With `size12m` and `train_ratio 512` that is roughly 150,000
gradient updates; on a single recent NVIDIA card expect several hours. You can
stop at any time (Ctrl+C) and evaluate the latest checkpoint; checkpoints are
written every 15 minutes.

## The task: observations, actions, reward

These follow the input/output tables in the exam.

**Observation `x_t`** (a dictionary, all in the dog's own frame):

| key | size | meaning | real Go2 source |
|---|---|---|---|
| `lidar` | 36 | ranges in m, one ray every 10 deg, max 4 m | L1 lidar point cloud, binned |
| `goal` | 2 | goal (dx, dy) in m, +x ahead, +y left | odometry + chosen waypoint |
| `velocity` | 3 | measured vx, vy, wz | `SportModeState` velocity, yaw_speed |
| `prev_action` | 3 | last command sent | what we sent |

**Action `a_t`**: three numbers in [-1, 1], scaled to the Go2 high-level API:

| action | variable | range | mapping |
|---|---|---|---|
| 0 | vx forward | 0 to 0.8 m/s | (a0 + 1) x 0.4, forward only so it never backs blindly into things |
| 1 | vy sideways | -0.3 to 0.3 m/s | 0.3 x a1 |
| 2 | wz turn | -1 to 1 rad/s | 1.0 x a2 |

**Reward** (`go2wm/reward.py`, identical for sim and real data): +5 per metre of
progress toward the goal, +10 for reaching it (then a new waypoint appears),
up to -0.5 per step for being closer than 0.5 m to an obstacle, -10 for a
collision, which also ends the episode (`is_terminal = True`). Episodes
otherwise end after 500 steps (50 s; `is_last = True`, `is_terminal = False`).

**Simulation.** One step = 0.1 s = 20 MuJoCo physics steps. The Go2 torso moves
in the plane (x, y, yaw) and tracks the commanded velocity with a first-order
lag, like the real dog's built-in locomotion controller does under
`sport.Move`. Collisions with obstacles are real MuJoCo contacts against a
bumper box around the dog. The legs play a trot animation so the videos look
right (see [Design choices](#design-choices-and-limitations)).

## How each exam requirement is implemented

| Exam requirement | Where |
|---|---|
| Train a world model based on DreamerV3 | `scripts/train.py` runs the official DreamerV3 agent (RSSM world model + actor-critic) on our env |
| Random warm-up, prefill = 5,000 steps, random (vx, vy, w) commands | `scripts/collect_prefill.py` + `go2wm/random_policy.py`; at 10 Hz 5,000 steps is 500 s, the exam's "~8 minutes". `train.py` loads it and tops up live if anything is missing; no gradient updates happen before it is complete |
| Replay buffer logs (obs, action, reward, is_first, is_terminal) | `go2wm/dreamer_env.py` emits exactly these fields every step; DreamerV3 stores them; saved episodes use the same fields (`go2wm/episodes.py`) |
| Every `train_ratio` env steps, sample 64-step sequences and train world model + actor-critic | `configs/go2nav.yaml`: `batch_length: 64`, `batch_size: 16`, `train_ratio: 512` -> one update per 2 env steps (16 x 64 = 1,024 replayed steps per update / 512) |
| Domain randomization in `reset()`: boxes, cylinders, corridors, goal waypoints | `go2wm/obstacles.py`, called from `Go2NavEnv.reset()`; also randomizes velocity lag, command noise and lidar noise |
| Real-dog teleop data -> replay episodes | `real_dog/record_teleop.py` and `real_dog/convert_teleop_to_replay.py`, guide in `real_dog/README.md` |
| Collected training data in a folder | `data/` (sim prefill: 64 episodes, 5,000 steps; real Go2 teleop: 1 recording of 5.5 min, converted to 7 replay episodes, 1,305 steps) |
| Training code | `scripts/train.py`, `configs/go2nav.yaml`, `go2wm/` |
| Detailed README | this file |
| Word document with charts | `docs/Go2_DreamerV3_World_Model_Report.docx` |
| Video (sim + real dog) | YouTube link at the top; sim clips from `scripts/evaluate.py --video` |

## Results

<!-- RESULTS -->
**Main run (GPU):** `--configs go2nav` (size12m world model) on an NVIDIA GPU
under WSL2: **300,000 environment steps** (8.3 hours of simulated driving),
about **148,000 gradient updates**, under 4 hours of wall-clock time. Logs and
config are in `runs/gpu_run/` (the 100 MB+ checkpoint is not in git).
A short CPU demo run (`go2nav_cpu`, 60,000 steps) is kept in `runs/cpu_demo/`
for comparison and includes its checkpoint.

**Evaluation on 30 new random layouts** (`scripts/evaluate.py`, deterministic actions):

| Policy | Return | Goals / episode | Crash rate | Steps survived (max 500) |
|---|---|---|---|---|
| Random commands | -14.2 | 0.00 | 100% | 53 |
| DreamerV3, CPU demo run (60k steps) | 43.4 | 1.23 | 60% | 308 |
| **DreamerV3, GPU run (300k steps)** | **116.8** | **3.33** | **17%** | **452** |

**Training curves.** Episode return, goals and survival time rise steadily
once the warm-up ends; every world-model loss drops quickly and keeps
improving.

![training](docs/figures/train_episode.png)
![world model](docs/figures/train_world_model.png)

**How far ahead can the world model imagine?** (`scripts/openloop_eval.py`)
After observing 16 real steps, the model imagines 48 more using only the real
actions. Lidar error with observations every step is about 0.27 m; imagined
open loop it grows from 0.29 m (1 step) to 0.42 m at step 15 and 0.65 m at
step 48. Velocity error stays flat (about 0.05) the whole time, while just
repeating the last measurement drifts to 0.34. From step 4 on the imagined
lidar beats "repeat the last scan". The growing error over long horizons is
why Dreamer keeps imagination short (H = 15).

![openloop](docs/figures/wm_openloop_error.png)

**Videos:** `docs/videos/dreamerv3_gpu_run.mp4` (trained agent) and
`docs/videos/sim_demo.mp4` (random baseline, then the CPU demo agent).
<!-- /RESULTS -->

## Concept questions

Short versions; the Word document explains each with figures.

**Why a deterministic recurrent state h_t plus a stochastic discrete z_t,
instead of one Gaussian vector?** h_t (a GRU) is the dog's reliable memory: it
carries momentum, heading and what was seen a few steps ago from one step to
the next without noise. z_t is the part that captures what is uncertain about
the next moment. Because z_t is categorical (32 groups of classes in DreamerV3),
it can put probability on several clearly different futures at once, e.g. "the
gap is open" vs "the obstacle blocks it", or "foot grips" vs "foot slips". A
single Gaussian has one peak, so when the future could go two ways it predicts
the blurry average of both, which is a state that never happens.

**How do symlog predictions and two-hot rewards/values prevent gradient
explosions?** symlog(x) = sign(x) ln(|x| + 1) squashes big targets (a -10
crash, large returns) while staying almost linear near zero, so the
reconstruction error and its gradient cannot blow up when an input or target
is large. For reward and value, DreamerV3 goes further: it predicts a
probability over 255 fixed bins (in symlog space) and trains with
cross-entropy against a "two-hot" target that splits the true value between
its two nearest bins. The gradient of a softmax cross-entropy is
(predicted probs - target probs), which is always between -1 and 1 per bin, no
matter how big the true reward is. So a rare +10 or -10 event cannot produce
a giant update the way a squared error would.

**Why does the actor-critic train on short H = 15 imagined rollouts instead of
whole 1,000-step episodes?** Each imagined step feeds the model's own
prediction back in, so small errors compound and a long dream drifts into
states that never happen (our measurement of this is in
`docs/figures/wm_openloop_error.png`). The critic covers everything after
the horizon: the λ-return bootstraps from the critic's value at the end of
the 15 steps, so the actor still optimizes long-term return without
imagining it step by step. Short rollouts are also far cheaper, so many
thousands of them can start from every replayed state, giving more diverse,
lower-variance gradients per update.

## Design choices and limitations

* **High-level commands, not joint torques.** The exam's action space is the
  Go2's velocity API, so the agent controls the torso velocity. In MuJoCo the
  torso moves on planar joints driven by velocity actuators (a first-order
  lag), standing in for Unitree's onboard locomotion controller. The legs are
  animated with a trot pattern for visual realism but do not carry the body.
  This keeps the simulated dynamics close to what `sport.Move` gives on the
  real robot, which is what matters for sim-to-real at this level.
* **Collisions** are detected with an invisible bumper box (0.72 x 0.36 m)
  around the dog, so "crash" is unambiguous.
* **Lidar** is 36 MuJoCo rays at 0.30 m height from the head, tested against
  exact geometry to within 5 mm (`tests/test_pipeline.py`). The real L1
  point cloud is binned into the same 36 sectors by `record_teleop.py`.
* **Real-dog goals** come from hindsight relabeling (see `real_dog/README.md`),
  because a human driver has no explicit waypoint.
* **Real-dog topic names and frames** match the Unitree SDK2 Python message
  definitions but must be checked on your firmware with `--check`.
* `replay_context` is set to 0 so stored replay data is plain observations,
  which lets random, simulated and real episodes share one format.

## Credits and licenses

* DreamerV3: Hafner et al., *Mastering diverse control tasks through world
  models*, Nature 2025; code [danijar/dreamerv3](https://github.com/danijar/dreamerv3) (MIT), used as a submodule.
* Unitree Go2 MuJoCo model: [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (BSD-3-Clause, Unitree Robotics); license in `go2wm/assets/unitree_go2/LICENSE`.
* MuJoCo: Google DeepMind (Apache-2.0).
* Everything else in this repo: MIT (see `LICENSE`).
