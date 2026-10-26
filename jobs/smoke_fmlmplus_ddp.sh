#!/bin/bash
# Two-GPU check of the FMLM+ port as the job pool launches it (accelerate launch), with a resume:
#   sbatch -J fp_ddp --gres=gpu:2 -c 12 --mem=80G jobs/gpu.sbatch "bash jobs/smoke_fmlmplus_ddp.sh"
set -x
cd /home/mdrieux/discrete-eqfm && source jobs/env.sh
O=runs/_smoke_fp_ddp; C=$DEQ_ROOT/runs/_smoke_fp_ddp; rm -rf $O $C
L="$PY -m accelerate.commands.launch --multi_gpu --num_processes 2 --mixed_precision no --main_process_port $((20000 + RANDOM % 20000))"
T="model.dim=128 model.depth=2 model.heads=4 train.batch_size=16 train.grad_accum=2 train.lr=1e-3 train.warmup=5 train.log_every=5 train.save_every=10 train.num_workers=2"
$L scripts/train_fmlmplus.py $T train.steps=20 out_dir=$O ckpt_dir=$C || exit 1
$L scripts/train_fmlmplus.py $T train.steps=30 out_dir=$O ckpt_dir=$C || exit 1
cat $O/log.jsonl
# full recipe size on 2 GPUs: 64 per GPU x 4 accumulation x 2 = 512
$L scripts/train_fmlmplus.py train.steps=40 train.log_every=20 train.save_every=1000 train.grad_accum=4 out_dir=${O}_full ckpt_dir=${C}_full || exit 1
rm -rf ${C}_full
