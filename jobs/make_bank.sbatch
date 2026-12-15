#!/bin/bash
#SBATCH -A biqs-dtai-gh -p ghx4 --gres=gpu:1 -N 1 -n 1 -c 16 --mem=100G -t 2:00:00 -J makebank -o logs/%x-%j.out
# Bank of 200k speed-process progress vectors from the fixed starting field (scripts/make_time_bank.py).
cd /u/mdrieux/discrete-eqfm-ppf && source jobs/env_delta.sh
mkdir -p $DEQ_ROOT/runs/_banks
$PY -u scripts/make_time_bank.py $DEQ_ROOT/runs/L1_denoiser_context/last.pt out=$DEQ_ROOT/runs/_banks/theta0_b16p2_s8.pt num=200000 data.path=$DEQ_ROOT/data/lm1b_train.bin
