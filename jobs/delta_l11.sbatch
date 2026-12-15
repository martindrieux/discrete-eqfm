#!/bin/bash
#SBATCH -A biqs-dtai-gh -p ghx4 --gres=gpu:1 -N 1 -n 1 -c 16 --mem=100G -t 10:00:00 -o logs/%x-%j.out
# DeltaAI runner for one task of jobs/tasks_l11.tsv / tasks_l12.tsv:  sbatch -J NAME jobs/delta_l11.sbatch TASKS NAME
# Trains (train.max_minutes = walltime - 90), resubmits itself if the time budget stopped it (at most 4 chunks), then runs
# the run's evaluation (EVAL script, default jobs/eval_l11.sh) on this GPU and records the run in the nb tracker.
cd /u/mdrieux/discrete-eqfm-ppf && source jobs/env_delta.sh
TASKS=$1; NAME=$2; EVAL=${EVAL:-jobs/eval_l11.sh}
mkdir -p runs/$NAME logs $DEQ_ROOT/runs/$NAME
LIMIT=$(squeue -h -j $SLURM_JOB_ID -o %l); IFS=: read -r h m s <<< "$(echo $LIMIT | awk -F- '{print ($2?$2:$1)}')"
[ -z "$s" ] && { s=$m; m=$h; h=0; }
TRAIN_MIN=$(( 10#$h * 60 + 10#$m - 90 ))
args=$(awk -F'\t' -v n=$NAME '$1==n{print $4}' $TASKS); script=$(awk -F'\t' -v n=$NAME '$1==n{print $3}' $TASKS)
args=$(eval echo "\"$args\"")
echo "host=$(hostname) job=$SLURM_JOB_ID train<=${TRAIN_MIN}m $NAME"
if [ ! -f runs/$NAME/DONE ]; then
  $PY -u scripts/$script $args data.path=$DEQ_ROOT/data/lm1b_train.bin train.save_every=1000 out_dir=runs/$NAME ckpt_dir=$DEQ_ROOT/runs/$NAME \
      train.max_minutes=$TRAIN_MIN >> runs/$NAME/train.log 2>&1
  rc=$?; [ -f runs/$NAME/INTERRUPTED ] && rc=3
  if [ $rc = 3 ]; then
    c=$(( $(cat runs/$NAME/CHUNKS 2>/dev/null || echo 0) + 1 )); echo $c > runs/$NAME/CHUNKS
    [ $c -lt 4 ] && sbatch -J $NAME jobs/delta_l11.sbatch $TASKS $NAME; exit 0
  fi
  [ $rc = 0 ] || { echo "train failed rc=$rc"; exit 1; }
  rm -f runs/$NAME/INTERRUPTED; touch runs/$NAME/DONE
fi
NAMES=$NAME ENV=env_delta.sh bash $EVAL; echo "eval exit $?"
$PY scripts/nb_record.py $NAME >> runs/$NAME/record.log 2>&1; echo "record exit $?"
