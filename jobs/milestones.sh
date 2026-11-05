#!/bin/bash
# Login-node loop: submits eval_at_step.sh for each run and milestone once the run is within 2,400 steps of it.
#   bash jobs/milestones.sh "RUN1 RUN2" "40000 60000 80000"
cd ~/discrete-eqfm; sent=""
while true; do left=0
  for n in $1; do for M in $2; do k="$n@$M"; case " $sent " in *" $k "*) continue;; esac
    s=$(tail -1 runs/$n/log.jsonl 2>/dev/null | grep -oE '"step": [0-9]+' | grep -oE '[0-9]+$'); s=${s:-0}
    if [ $s -ge $((M - 2400)) ] && [ $s -lt $M ]; then sbatch -J matched --time=06:00:00 jobs/gpu.sbatch "bash jobs/eval_at_step.sh $n $M"; sent="$sent $k"
    elif [ $s -ge $M ]; then sent="$sent $k"; else left=1; fi
  done; done
  [ $left = 0 ] && exit 0; sleep 300
done
