#!/bin/bash
#SBATCH -A biqs-dtai-gh -p ghx4 --gres=gpu:1 -N 1 -n 1 -c 16 --mem=100G -o logs/%x-%j.out
# DeltaAI runner for jobs/tasks_conf.tsv-style files (name <tab> per_gpu <tab> train cmd <tab> eval cmd).
#   sbatch -J NAME -t HH:MM:SS jobs/delta_task.sbatch TASKS_FILE NAME [NAME ...]   (several names share the one GPU)
# Each run trains with train.max_minutes = walltime - EVAL_MIN - 5, then evaluates and touches runs/NAME/DONE.
# RECORD=script.py: records each finished run in the nb tracker (e.g. scripts/nb_record_conf.py).
# A run stopped by its time budget (exit 3) is resubmitted as the same job; at most MAX_CHUNKS chunks per run.
# 1 GPU, <= 72 CPUs, <= 110 GB bills the same (PriorityFlags=MAX_TRES); small walltimes backfill into partly used nodes.
cd /u/mdrieux/discrete-eqfm
source jobs/env_delta.sh
TASKS=$1; shift
EVAL_MIN=${EVAL_MIN:-20}; MAX_CHUNKS=${MAX_CHUNKS:-4}
LIMIT=$(squeue -h -j $SLURM_JOB_ID -o %l); IFS=: read -r h m s <<< "$(echo $LIMIT | awk -F- '{print ($2?$2:$1)}')"
[ -z "$s" ] && { s=$m; m=$h; h=0; }
WALL=$((10#$h * 60 + 10#$m)); TRAIN_MIN=$((WALL - EVAL_MIN - 5))
echo "host=$(hostname) job=$SLURM_JOB_ID wall=${WALL}m train<=${TRAIN_MIN}m tasks=$*"
again=()
run_one() {
  local name=$1 line train ev rc; line=$(awk -F'\t' -v n=$name '$1==n' $TASKS)
  [ -z "$line" ] && { echo "$name: not in $TASKS"; return 1; }
  [ -f runs/$name/DONE ] && { echo "$name: already done"; return 0; }
  mkdir -p runs/$name
  train=$(echo "$line" | cut -f3 | sed "s#jobs/env_fal.sh#jobs/env_delta.sh#; s# > {run}/train.log# train.max_minutes=$TRAIN_MIN >> {run}/train.log#; s#{run}#runs/$name#g")
  ev=$(echo "$line" | cut -f4 | sed "s#jobs/env_fal.sh#jobs/env_delta.sh#; s#{run}#runs/$name#g")
  eval "$train"; rc=$?
  echo "$name: train exit $rc"
  if [ $rc = 3 ]; then return 3; fi
  [ $rc = 0 ] || { echo "$rc $SLURM_JOB_ID" >> runs/$name/FAILED; return $rc; }
  eval "$ev" && touch runs/$name/DONE; echo "$name: eval exit $? DONE=$([ -f runs/$name/DONE ] && echo yes || echo no)"
  [ -n "$RECORD" ] && [ -f runs/$name/DONE ] && $PY $RECORD runs/$name >> runs/$name/record.log 2>&1
}
pids=(); for n in "$@"; do run_one $n & pids+=($!); done
i=0; for n in "$@"; do wait ${pids[$i]}; [ $? = 3 ] && again+=($n); i=$((i+1)); done
if [ ${#again[@]} -gt 0 ]; then
  c=$(( $(cat runs/${again[0]}/CHUNKS 2>/dev/null || echo 0) + 1 )); echo $c > runs/${again[0]}/CHUNKS
  if [ $c -lt $MAX_CHUNKS ]; then
    sbatch --parsable -J $SLURM_JOB_NAME -t $LIMIT ${SBATCH_EXTRA} jobs/delta_task.sbatch $TASKS "${again[@]}"
  else echo "chunk limit $MAX_CHUNKS reached for ${again[*]}"; fi
fi
