#!/bin/bash
#SBATCH --job-name=ef_upstream_seeds
#SBATCH --account=mind
#SBATCH --partition=gpu-best
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --array=1-4
#SBATCH --output=%x_%A_%a.log
#
# Seeds 1-4 of EventFlow's OWN pipeline on taxi (seed 0 already done, job
# 492572/492640). Gives a 5-seed set to put against their Table 20 figure of
# 3.2 +/- 0.1, which is itself a 5-seed mean.
#
# Two things this measures, and the second matters as much as the first:
#   1. our 5-seed mean vs their published 3.2
#   2. OUR seed spread -- seed 0 alone gave w1_test 3.62 (best ckpt) / 3.94
#      (final ckpt), a 9% swing from checkpoint choice ALONE. If seed spread is
#      of that order too, then +-0.1 is not a credible error bar for this setup
#      and the whole comparison needs restating.
#
# Each task is fully independent: its own OUT dir, its own seed. ~36 min each
# (31 min train + 5 min eval), so the array finishes in roughly one task's time
# if 4 GPUs are free.
#
# ⚠️ Their code needs three env patches to run at all (kept as *.orig backups),
# all cosmetic: pytorch_lightning -> lightning.pytorch; TensorBoardLogger ->
# CSVLogger (tensorboard pulls a broken protobuf); torch.load weights_only=False
# (torch>=2.6 default rejects their nn.Module hyperparameters).
set -x
source /etc/profile.d/lmod.sh
module purge
module load margaret-custom pytorch/2.10-cu126

# TWO roots, deliberately distinct -- a single ambiguous `R` previously
# relocated 1.5 GB of checkpoints out of the repo.
WS=/data/parietal/store3/work/thmoreau/claude-sandbox/workspace
REPO=$WS/event_matching
PY=$WS/venv-margaret-tpp/bin/python
cd $REPO/benchmark/methods/eventflow

SEED=$SLURM_ARRAY_TASK_ID
OUT=$REPO/outputs/upstream_taxi_margaret_seed$SEED
mkdir -p $OUT

nvidia-smi --query-gpu=name --format=csv,noheader
echo "=== SEED $SEED ==="

$PY train_conditional.py --dataset taxi --save_dir $OUT/cond \
    --learning_rate 5e-4 --dropout 0.1 --seed $SEED
echo "COND_RC=$?"

$PY train_npoint.py --dataset taxi --save_dir $OUT/npoint \
    --learning_rate 1e-3 --dropout 0.2 --alpha 1000.0 --seed $SEED
echo "NPOINT_RC=$?"

# Note the dataset subdir their scripts insert (save_dir/<dataset>/...) -- the
# glob that omitted it is what broke the first eval attempt.
for TAG in final best; do
  if [ "$TAG" = "final" ]; then
    FLOW=$OUT/cond/taxi/lightning_logs/version_0/checkpoints/final.ckpt
    NP=$OUT/npoint/taxi/lightning_logs/version_0/checkpoints/final.ckpt
  else
    FLOW=$(ls -t $OUT/cond/taxi/lightning_logs/version_*/checkpoints/epoch=*.ckpt | head -1)
    NP=$(ls -t $OUT/npoint/taxi/lightning_logs/version_*/checkpoints/epoch=*.ckpt | head -1)
  fi
  echo "=== SEED $SEED EVAL[$TAG] ==="
  $PY eval_shortrange.py --dataset taxi --save_dir $OUT/eval_$TAG \
      --flow_paths "$FLOW" --n_point_paths "$NP" --n_steps 25
  echo "EVAL_${TAG}_RC=$?"
done
echo "SEED_${SEED}_FINISHED_RC=0"
