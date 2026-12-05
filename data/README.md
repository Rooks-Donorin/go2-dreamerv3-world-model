# Training data

| Folder | What | How it was made |
|---|---|---|
| `sim_prefill/` | 64 episodes, **5,000 steps** (500 s of simulated time at 10 Hz) of random-command driving in 64 randomized layouts | `python scripts/collect_prefill.py` |
| `sim_prefill/summary.csv` | one row per episode: length, return, goals, crash, layout type, randomized dynamics | same |
| `real_dog/raw/` | raw teleop logs from the real Go2 (empty until you record) | `real_dog/record_teleop.py` |
| `real_dog/replay/` | real-dog logs converted to replay episodes | `real_dog/convert_teleop_to_replay.py` |

Every `.npz` episode has the same keys (full description in `go2wm/episodes.py`):

| key | shape | meaning |
|---|---|---|
| `lidar` | (T, 36) | lidar ranges in metres, ray 0 = straight ahead, counter-clockwise |
| `goal` | (T, 2) | goal position in the dog's frame (dx forward, dy left) |
| `velocity` | (T, 3) | measured vx, vy (m/s), wz (rad/s) in the body frame |
| `prev_action` | (T, 3) | previous action |
| `action` | (T, 3) | normalized action in [-1, 1] taken after this observation |
| `reward` | (T,) | reward for arriving at this observation |
| `is_first` | (T,) | True on the first row |
| `is_last` | (T,) | True on the last row |
| `is_terminal` | (T,) | True on the last row if the episode ended in a collision |

Load one in Python:

```python
from go2wm.episodes import load_episode
ep, meta = load_episode('data/sim_prefill/episode_0000.npz')
print(ep['lidar'].shape, meta['layout'])
```

Figures of this data are in `docs/figures/data_*.png` (`python scripts/plot_data.py`).
