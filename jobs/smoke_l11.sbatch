#!/bin/bash
#SBATCH -p preempt --qos=preempt_qos --gres=gpu:1 -c 6 --mem=40G --time=0:40:00 -J l11smoke -o logs/l11smoke-%j.out
# Smoke test of the frozen-speed field loss (300 steps, throwaway dir) and of the on-policy sampler (score=), 64 samples.
cd /home/mdrieux/discrete-eqfm && source jobs/env.sh
S=$DEQ_ROOT/runs/_smoke_l11; rm -rf $S runs/_smoke_l11
$PY -u scripts/train_field.py configs/lm1b.yaml train.init=$DEQ_ROOT/runs/L1_denoiser_context/last.pt train.steps=300 train.lr=1e-4 \
  train.warmup=100 train.save_every=300 loss.adaptive=speed_clock loss.adaptive_net=frozen loss.adaptive_base=1 loss.adaptive_beta=16 \
  loss.adaptive_power=2 loss.adaptive_rollout_steps=8 out_dir=runs/_smoke_l11 ckpt_dir=$S || exit 1
$PY -u scripts/train_field.py configs/lm1b.yaml train.init=$DEQ_ROOT/runs/L1_denoiser_context/last.pt train.steps=200 train.lr=1e-4 \
  train.warmup=100 train.save_every=200 loss.partial_context=true loss.freeze_context=true out_dir=runs/_smoke_l11c ckpt_dir=${S}c || exit 1
C=$DEQ_ROOT/runs/L1_denoiser_context/last.pt
$PY -u scripts/eval_lm.py $C out=runs/_smoke_l11/self.json sampler=speed base=1 beta=16 power=2 'eval.steps=[32]' eval.num=256
$PY -u scripts/eval_lm.py $C out=runs/_smoke_l11/score.json sampler=speed base=1 beta=16 power=2 score=$C 'eval.steps=[32]' eval.num=256
rm -rf $S ${S}c
