#!/bin/bash
#SBATCH --job-name=ef_upstream_taxi
#SBATCH --account=mind
#SBATCH --partition=gpu-best
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
#
# GROUND TRUTH: EventFlow's OWN pipeline on taxi -- their training scripts,
# their DataModule and 60/20/20 split, their metrics (calc_forecast_w1 / mape /
# crps). None of our benchmark harness is involved. This is the run that never
# completed on drago5 (Lightning/protobuf incompatibilities, then the node
# wedged), NOT a repeat of our own campaign_repl_taxi from yesterday.
#
# Our taxi.pkl is identical to their Table 4 (n=182, mean 98.4, std 20.0,
# range [12,140], t_max 24.00), so the data is not a variable.
#
# Hyperparameters = taxi's row of Tables 6 and 7:
#   conditional flow : lr 5e-4, dropout 0.1
#   count predictor  : lr 1e-3, dropout 0.2, alpha 1000.0
#
# Target (Table 20, 5 seeds): sequence distance 3.2 +/- 0.1, MARE 0.28.
#   near 3.2 -> their code reaches it; the fault is in OUR harness
#   near 3.8 -> not reachable on this stack; compare against our own
#               reproduction and stop treating 3.2 as the target
#
# ⚠️ Their scripts carry two env patches (kept as *.orig backups), both cosmetic:
#   pytorch_lightning -> lightning.pytorch  (their model classes use the latter)
#   TensorBoardLogger -> CSVLogger          (tensorboard pulls a broken protobuf)
set -x
source /etc/profile.d/lmod.sh
module purge
module load margaret-custom pytorch/2.10-cu126

# ⚠️ TWO roots, deliberately distinct: `R` used to mean the workspace root in
# one script and the repo root in another, which silently relocated 1.5 GB of
# checkpoints out of the repo. Never reintroduce a single ambiguous `R`.
WS=/data/parietal/store3/work/thmoreau/claude-sandbox/workspace          # workspace root (venv lives here)
REPO=$WS/event_matching                 # repo root (outputs/ is gitignored)
PY=$WS/venv-margaret-tpp/bin/python          # module torch via .pth + lightning/einops
cd $REPO/benchmark/methods/eventflow

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -c 'import torch; print("torch", torch.__version__, "| cuda avail", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))'

OUT=$REPO/outputs/upstream_taxi_margaret
mkdir -p $OUT

$PY train_conditional.py --dataset taxi --save_dir $OUT/cond \
    --learning_rate 5e-4 --dropout 0.1 --seed 0
echo "COND_RC=$?"

$PY train_npoint.py --dataset taxi --save_dir $OUT/npoint \
    --learning_rate 1e-3 --dropout 0.2 --alpha 1000.0 --seed 0
echo "NPOINT_RC=$?"

FLOW=$(ls -t $OUT/cond/lightning_logs/version_*/checkpoints/*.ckpt 2>/dev/null | head -1)
NP=$(ls -t $OUT/npoint/lightning_logs/version_*/checkpoints/*.ckpt 2>/dev/null | head -1)
echo "FLOW=$FLOW"; echo "NP=$NP"

$PY eval_shortrange.py --dataset taxi --save_dir $OUT/eval \
    --flow_paths "$FLOW" --n_point_paths "$NP" --n_steps 25
echo "UPSTREAM_FINISHED_RC=$?"
