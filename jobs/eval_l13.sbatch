#!/bin/bash
#SBATCH -A biqs-dtai-gh -p ghx4 --gres=gpu:1 -N 1 -n 1 -c 16 --mem=100G -t 1:30:00 -J l13eval -o logs/%x-%j.out
# Evaluates the kept checkpoints of the long map-B run that exist; resubmits itself 3 h later until the 200k one is done (max 12).
cd /u/mdrieux/discrete-eqfm-ppf
c=$(cat runs/_l13_eval_count 2>/dev/null || echo 0); echo $((c + 1)) > runs/_l13_eval_count
mkdir -p runs/L13_B_semigroup_long
ENV=env_delta.sh bash jobs/eval_l13.sh && echo "all done" || { [ $c -lt 12 ] && sbatch --begin=now+3hours jobs/eval_l13.sbatch; }
