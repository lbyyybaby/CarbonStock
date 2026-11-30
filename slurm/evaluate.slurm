#!/bin/bash
#SBATCH --job-name=carbonstock-eval
#SBATCH --partition=gpu
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"
run_dir="$1"
python_bin="${CARBONSTOCK_PYTHON:-$HOME/envs/carbonstock/bin/python}"
if [ ! -x "$python_bin" ]; then
  printf 'Python not found: %s. Set CARBONSTOCK_PYTHON before submission.\n' "$python_bin" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false

"$python_bin" -u -m analysis.evaluate_checkpoint \
  --run-dir "$run_dir" \
  --splits test \
  --output-dir "$run_dir/evaluation-test" \
  --device cuda \
  --num-workers 4 \
  --cpu-threads 4
