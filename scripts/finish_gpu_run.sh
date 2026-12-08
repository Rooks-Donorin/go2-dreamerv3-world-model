#!/usr/bin/env bash
# Run this on the GPU PC (inside WSL, with .venv active) after training stops.
# It evaluates the agent, makes the figures and video, copies the small result
# files into the repo (runs/gpu_run/), and pushes them to GitHub so the
# laptop can build the Word report with a plain `git pull`.
#
#   bash scripts/finish_gpu_run.sh logdir/go2nav_run1
set -euo pipefail
unset PYTHONPATH   # ignore a sourced ROS environment (see setup_wsl.sh)
LOGDIR=${1:-logdir/go2nav_run1}
export MUJOCO_GL=${MUJOCO_GL:-egl}

echo '== 1/5 evaluating the trained agent (30 new layouts + video)'
python scripts/evaluate.py --logdir "$LOGDIR" --episodes 30 \
    --video docs/videos/dreamerv3_gpu_run.mp4 --video-episodes 3

echo '== 2/5 world-model imagination test'
python scripts/openloop_eval.py --logdir "$LOGDIR"

echo '== 3/5 training curves'
STEPS=$(tail -n 1 "$LOGDIR/metrics.jsonl" | python -c "import json,sys; print(json.load(sys.stdin)['step'])")
python scripts/plot_training.py --logdir "$LOGDIR" --label "GPU run, ${STEPS} steps"

echo '== 4/5 copying results into runs/gpu_run/'
mkdir -p runs/gpu_run
cp "$LOGDIR"/config.yaml "$LOGDIR"/metrics.jsonl "$LOGDIR"/scores.jsonl runs/gpu_run/
CKPT=$(cat "$LOGDIR/ckpt/latest")
mkdir -p "runs/gpu_run/ckpt/$CKPT"
cp "$LOGDIR/ckpt/$CKPT"/{agent.pkl,step.pkl,done} "runs/gpu_run/ckpt/$CKPT/"
cp "$LOGDIR/ckpt/latest" runs/gpu_run/ckpt/
sed -i "s|^logdir: .*|logdir: runs/gpu_run|" runs/gpu_run/config.yaml
# Shrink the video so it fits comfortably in git (YouTube gets this one too).
ffmpeg -loglevel error -y -i docs/videos/dreamerv3_gpu_run.mp4 -vf scale=1120:-2 \
    -c:v libx264 -crf 28 -pix_fmt yuv420p docs/videos/dreamerv3_gpu_run_small.mp4
mv docs/videos/dreamerv3_gpu_run_small.mp4 docs/videos/dreamerv3_gpu_run.mp4

echo '== 5/5 pushing to GitHub'
git add runs/gpu_run docs/figures docs/results docs/videos
git -c user.name="${GIT_NAME:-Rooks-Donorin}" -c user.email="${GIT_EMAIL:-47398250+Rooks-Donorin@users.noreply.github.com}" commit -m "GPU run results (${STEPS} steps)"
if git push; then
  echo 'Pushed. On the laptop: git pull, then build the report.'
else
  ZIP=/mnt/c/Users/Public/gpu_run_results.zip
  echo "git push failed (run 'gh auth login' to fix). Making $ZIP instead."
  rm -f "$ZIP"
  python - "$ZIP" <<'PY'
import sys, zipfile, pathlib
with zipfile.ZipFile(sys.argv[1], 'w', zipfile.ZIP_DEFLATED) as z:
  for folder in ('runs/gpu_run', 'docs/figures', 'docs/results', 'docs/videos'):
    for p in pathlib.Path(folder).rglob('*'):
      if p.is_file():
        z.write(p)
PY
  echo "Copy C:\\Users\\Public\\gpu_run_results.zip to the laptop (USB/OneDrive)"
  echo 'and unzip it into the repo folder there, replacing files.'
fi
