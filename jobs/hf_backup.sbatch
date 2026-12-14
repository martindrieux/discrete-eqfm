#!/bin/bash
#SBATCH -p preempt --qos=preempt_qos --gres=gpu:1 -c 4 --mem=32G --time=24:00:00 --requeue
#SBATCH -J hfbackup -o logs/%x-%j.out
# Weights-only backup of every run to Hugging Face (scripts/hf_backup.py). Resumable: safe under preemption and requeue.
cd ~/discrete-eqfm && source jobs/env.sh
export HF_TOKEN=$(cat ~/.cache/huggingface/token) HF_HUB_DISABLE_XET=0
export STAGE_DIR=/tmp; [ -d /scratch ] && mkdir -p /scratch/$USER && export STAGE_DIR=/scratch/$USER
echo "host=$(hostname) stage=$STAGE_DIR"; df -h $STAGE_DIR | tail -1
for try in 1 2 3 4 5; do
  $PY -u scripts/hf_backup.py "$@" && exit 0
  echo "attempt $try failed"; sleep 120
done
exit 1
