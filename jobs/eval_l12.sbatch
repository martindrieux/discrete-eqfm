#!/bin/bash
#SBATCH -p preempt --qos=preempt_qos --gres=gpu:1 -c 6 --mem=40G --time=8:00:00 -J l12eval -o logs/l12eval-%j.out
# Runs jobs/eval_l12.sh. While outputs are missing (new runs still training, or this job preempted) it resubmits itself
# 30 min later; it stops by itself when every output exists, or after 40 submissions (counter runs/_l12_eval_count).
cd /home/mdrieux/discrete-eqfm
c=$(cat runs/_l12_eval_count 2>/dev/null || echo 0); echo $((c + 1)) > runs/_l12_eval_count
bad=$(sort -u jobs/bad_nodes.txt 2>/dev/null | paste -sd,)
resub() { [ $c -lt 40 ] && sbatch --begin=now+30minutes ${bad:+--exclude=$bad} jobs/eval_l12.sbatch; }
trap 'resub; exit 0' TERM
bash jobs/eval_l12.sh && echo "all evaluations done" || resub
