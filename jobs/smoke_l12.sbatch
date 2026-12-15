#!/bin/bash
#SBATCH -p preempt --qos=preempt_qos --gres=gpu:1 -c 6 --mem=40G --time=0:40:00 -J l12smoke -o logs/l12smoke-%j.out
# Smoke test of the L12 flow-map recipes (150 steps each, throwaway dirs), then the per-position sampler on one of them.
cd /home/mdrieux/discrete-eqfm && source jobs/env.sh
for t in L12_A_lagrangian L12_B_semigroup L12_B_lagrangian; do
  args=$(awk -F'\t' -v n=$t '$1==n{print $4}' jobs/tasks_l12.tsv); args=$(eval echo "\"$args\"")
  S=$DEQ_ROOT/runs/_smoke_$t; rm -rf $S runs/_smoke_$t
  $PY -u scripts/train_flow_map.py $args train.steps=150 train.save_every=150 train.keep_every=0 out_dir=runs/_smoke_$t ckpt_dir=$S || exit 1
done
$PY -u scripts/eval_lm.py $DEQ_ROOT/runs/_smoke_L12_B_lagrangian/last.pt out=runs/_smoke_L12_B_lagrangian/map.json sampler=speedmap beta=16 power=2 'eval.steps=[8]' eval.num=128
rm -rf $DEQ_ROOT/runs/_smoke_L12_*
