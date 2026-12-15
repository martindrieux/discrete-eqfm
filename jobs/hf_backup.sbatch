#!/bin/bash
#SBATCH -p preempt --qos=preempt_qos --gres=gpu:1 -c 4 --mem=32G --time=6:00:00 --requeue
#SBATCH -J hfbackup -o logs/%x-%j.out
# On-demand weights-only upload of chosen runs to Hugging Face (scripts/hf_backup.py). Runs must be named:
#   sbatch jobs/hf_backup.sbatch TS_fmlmplus_port                       # one run, default repo mdrieux/discrete-eqfm-checkpoints
#   sbatch jobs/hf_backup.sbatch 'TS_*' --repo <owner>/<name>            # a glob (quoted), another repo
#   sbatch jobs/hf_backup.sbatch 'L1_*' --dry                            # list only
# Resumable: safe under preemption and requeue. Exit code 2 (bad run name, storage limit) is not retried.
# /data is only mounted on compute nodes, hence a job; preempt requires --gres=gpu although no GPU is used.
[ $# -ge 1 ] || { echo "name at least one run or glob"; exit 2; }
cd ~/discrete-eqfm && source jobs/env.sh
export HF_HOME=${HF_HOME_OVERRIDE:-$HF_HOME}; export HF_TOKEN=$(cat ~/.cache/huggingface/token) HF_HUB_DISABLE_XET=0
export STAGE_DIR=/tmp; [ -d /scratch ] && mkdir -p /scratch/$USER && export STAGE_DIR=/scratch/$USER
echo "host=$(hostname) stage=$STAGE_DIR args=$*"; df -h $STAGE_DIR | tail -1
for try in 1 2 3 4 5; do
  $PY -u scripts/hf_backup.py "$@"; rc=$?
  [ $rc -eq 0 ] && exit 0
  [ $rc -eq 2 ] && { echo "permanent failure, not retrying"; exit 2; }
  echo "attempt $try failed (exit $rc)"; sleep 120
done
exit 1
