# Real Go2 data: teleop recording and conversion

The exam asks for "human-teleoperated trajectories using the Unitree handheld
controller, converted into DreamerV3 replay episodes". This folder has the two
scripts for that.

```
drive the Go2 with the handheld controller
        |  record_teleop.py   (laptop on the dog's Ethernet, listens only)
        v
data/real_dog/raw/teleop_YYYYMMDD_HHMMSS.npz      raw 10 Hz log
        |  convert_teleop_to_replay.py
        v
data/real_dog/replay/*.npz                        DreamerV3 replay episodes
        |  train.py --configs go2nav go2nav_real
        v
mixed into the replay buffer with the simulated data
```

## 0. Windows laptop setup (no WSL, no GPU)

Everything in this folder, plus `scripts/make_report.py`, runs on plain
Windows. In PowerShell:

```powershell
# Python 3.10 from python.org (per-user install, tick "Add python.exe to PATH")
git clone https://github.com/Rooks-Donorin/go2-dreamerv3-world-model.git
cd go2-dreamerv3-world-model
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements-laptop.txt
pip install --no-deps git+https://github.com/unitreerobotics/unitree_sdk2_python.git
Get-NetAdapter                       # note the wired adapter's Name, e.g. "Ethernet"
```

Give the wired adapter the static IP `192.168.123.222`, mask `255.255.255.0`
(Settings > Network > Ethernet > IP assignment > Manual), plug into the dog,
and check `ping 192.168.123.161`. Then use `--iface Ethernet` (your adapter's
name) in the commands below, with `python real_dog\record_teleop.py ...`.
If nothing arrives in `--check`, Windows Firewall may be blocking the DDS
traffic: allow Python on Private/Public networks when Windows asks, or try
from Linux.

## 1. Before you record

1. Install the SDK on the laptop: <https://github.com/unitreerobotics/unitree_sdk2_python>
   (`pip install unitree_sdk2py`, or build from source as their README says).
2. Connect the laptop to the Go2 with Ethernet and set the laptop's IP to
   `192.168.123.xxx` (the usual Unitree setup). Find the interface name with
   `ip a` (for example `enp3s0`).
3. Make sure the L1 lidar is on (the SDK example
   `example/go2/high_level/go2_utlidar_switch.py` turns it on).
4. Run the check mode, which prints 10 s of decoded data and a text "radar"
   of the 36 lidar ranges, and saves nothing:

   ```bash
   python real_dog/record_teleop.py --iface enp3s0 --check
   ```

   Hold a box in front of the dog. The radar string starts with the FRONT
   sector and goes counter-clockwise (left, back, right). The box should show
   up at the start of the string. If it shows up in the wrong place, or moves
   when the dog turns in place, try `--cloud-frame body`. If the topic names
   differ on your firmware, set `--state-topic`, `--stick-topic`,
   `--cloud-topic`.

## 2. Record

```bash
python real_dog/record_teleop.py --iface enp3s0
```

Drive normally with the handheld controller. Tips that make the data useful:

* Drive **forward** and turn; the policy's action space has `vx >= 0`, so
  backing up gets clipped to zero.
* Stay under about 0.8 m/s, the top speed of the simulated action range.
* Drive toward and around real obstacles (boxes, chairs, corridors, door
  frames) the way you would want the policy to: approach, slow down, steer
  around. Do not hit things; the converter marks anything closer than
  0.15 m as a "crash" and ends the episode there.
* 5 to 15 minutes in total is plenty for a first dataset. Press Ctrl+C to
  save. Each run makes one raw file.

Record a phone video of the dog at the same time for the YouTube video.

## 3. Convert

```bash
python real_dog/convert_teleop_to_replay.py
```

What the converter does (details in the script's docstring):

* cuts out the idle parts and splits long drives into 500-step episodes
* **hindsight goals:** the goal for every 4-second chunk is wherever the dog
  actually was at the end of that chunk, so the dataset has the same
  "reach the next waypoint" structure as the simulator
* computes rewards with the *same* `go2wm/reward.py` function as the simulator
* turns the joystick into the normalized action in [-1, 1]
  (`--stick-scale vx vy wz` sets the speeds at full stick; use
  `--action-source velocity` to label actions from the measured velocity
  instead)

The converter also accepts a CSV with columns
`t,x,y,yaw,vx,vy,wz,lx,ly,rx,ry,lidar_0,...,lidar_35`, in case you log the dog
another way (for example with ROS 2).

## 4. Train with it

```bash
python scripts/train.py --configs go2nav go2nav_real --logdir logdir/go2nav_real
python scripts/plot_data.py     # the data figures now include the real-dog rewards
```

## Things to check on your dog

These are the assumptions the recorder makes. They match the Unitree SDK2 Python
message definitions, but check them on your firmware with `--check`:

| What | Assumed | Flag |
|---|---|---|
| state topic | `rt/sportmodestate` (`SportModeState_`) | `--state-topic` |
| joystick topic | `rt/wirelesscontroller` (`WirelessController_`) | `--stick-topic` |
| lidar topic | `rt/utlidar/cloud` (`PointCloud2_`) | `--cloud-topic` |
| point cloud frame | odometry frame | `--cloud-frame` |
| `SportModeState.velocity` frame | odometry frame | `--velocity-frame` |
| joystick signs | left stick up = forward, right = strafe right, right stick right = turn right | edit `stick_to_command` |
