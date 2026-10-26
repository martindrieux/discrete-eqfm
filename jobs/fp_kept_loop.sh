#!/bin/bash
# Login-node loop: once a ported-FMLM+ run passes each kept step, submits eval_fp_kept.sh for it.   bash jobs/fp_kept_loop.sh NAME
cd ~/discrete-eqfm; n=$1; sent=""
while [ $(echo $sent | wc -w) -lt 4 ]; do
  s=$(tail -1 runs/$n/log.jsonl 2>/dev/null | grep -oE '"step": [0-9]+' | grep -oE '[0-9]+$')
  for M in 20000 40000 60000 80000; do case " $sent " in *" $M "*) continue;; esac
    [ "${s:-0}" -gt $((M + 100)) ] && { sbatch -J matched --time=04:00:00 jobs/gpu.sbatch "bash jobs/eval_fp_kept.sh $n $M"; sent="$sent $M"; }
  done; sleep 900; done
