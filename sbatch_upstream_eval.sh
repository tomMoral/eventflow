#!/bin/bash
#SBATCH --job-name=ef_upstream_eval
#SBATCH --account=mind
#SBATCH --partition=gpu-best
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.log
#
# Eval-only rerun. Job 492572 trained BOTH nets successfully (COND_RC=0,
# NPOINT_RC=0, 31 min) but my checkpoint glob missed the dataset subdirectory
# their scripts insert (save_dir/<dataset>/lightning_logs/...), so the eval got
# an empty path and opened the cwd -> IsADirectoryError. Training is reused.
#
# ⚠️ Two candidate checkpoints, and which one the paper used is ambiguous:
#   final.ckpt              -- epoch 1000, saved explicitly at the end
#   epoch=749-step=3000.ckpt -- ModelCheckpoint(save_top_k=1, monitor='w1 val')
# With check_epochs=750 inside a 1000-epoch run there is exactly ONE validation,
# so "best" is simply epoch 750. Run both; if they differ materially that is
# itself worth knowing before quoting a number against 3.2 +/- 0.1.
set -x
source /etc/profile.d/lmod.sh
module purge
module load margaret-custom pytorch/2.10-cu126

# ⚠️ TWO roots, deliberately distinct: `R` used to mean the workspace root in
# one script and the repo root in another, which silently relocated 1.5 GB of
# checkpoints out of the repo. Never reintroduce a single ambiguous `R`.
WS=/data/parietal/store3/work/thmoreau/claude-sandbox/workspace          # workspace root (venv lives here)
REPO=$WS/event_matching                 # repo root (outputs/ is gitignored)
PY=$WS/venv-margaret-tpp/bin/python
cd $REPO/benchmark/methods/eventflow
OUT=$REPO/outputs/upstream_taxi_margaret

for TAG in final best; do
  if [ "$TAG" = "final" ]; then
    FLOW=$OUT/cond/taxi/lightning_logs/version_0/checkpoints/final.ckpt
    NP=$OUT/npoint/taxi/lightning_logs/version_0/checkpoints/final.ckpt
  else
    FLOW=$(ls -t $OUT/cond/taxi/lightning_logs/version_*/checkpoints/epoch=*.ckpt | head -1)
    NP=$(ls -t $OUT/npoint/taxi/lightning_logs/version_*/checkpoints/epoch=*.ckpt | head -1)
  fi
  echo "=== EVAL[$TAG] flow=$FLOW npoint=$NP ==="
  $PY eval_shortrange.py --dataset taxi --save_dir $OUT/eval_$TAG \
      --flow_paths "$FLOW" --n_point_paths "$NP" --n_steps 25
  echo "EVAL_${TAG}_RC=$?"
done
echo "UPSTREAM_EVAL_FINISHED_RC=0"
