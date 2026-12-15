#!/bin/bash
#SBATCH -p preempt --qos=preempt_qos --gres=gpu:1 -c 6 --mem=40G --time=2:00:00 -J isopilot -o logs/isopilot-%j.out
# Pilot of the logit-temperature sweep: entropy range reached by T on 3 model/sampler pairs, 512 samples each.
cd ~/discrete-eqfm && source jobs/env.sh
O=runs/_iso_pilot; mkdir -p $O; F=$DEQ_ROOT/runs/L1_denoiser_context/last.pt; M=$DEQ_ROOT/runs/L4_lagrangian_sgwhole_long/last.pt
for T in 0.7 0.85 1.0 1.2 1.5; do
  $PY -u scripts/eval_lm.py $F out=$O/field_uniform_T$T.json logit_temp=$T eval.num=512 'eval.steps=[128]' | grep "steps |"
  $PY -u scripts/eval_lm.py $F out=$O/field_commit_T$T.json logit_temp=$T eval.num=512 sampler=adaptive threshold=0.3 when=post flow_map=false 'eval.steps=[128]' | grep "steps |"
  $PY -u scripts/eval_lm.py $M out=$O/map_jumps_T$T.json logit_temp=$T eval.num=512 'eval.steps=[1,8]' | grep "steps |"
done
