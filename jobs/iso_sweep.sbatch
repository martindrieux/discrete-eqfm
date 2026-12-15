#!/bin/bash
#SBATCH -p preempt --qos=preempt_qos --gres=gpu:1 -c 6 --mem=40G --time=8:00:00 -o logs/iso-%x-%j.out
# sbatch -J NAME jobs/iso_sweep.sbatch NAME CKPT field|map ; resubmits itself when preempted or when points are missing
# (at most 6 times, counter runs/NAME/iso/COUNT).
cd ~/discrete-eqfm; mkdir -p runs/$1/iso
c=$(cat runs/$1/iso/COUNT 2>/dev/null || echo 0); echo $((c + 1)) > runs/$1/iso/COUNT
bad=$(sort -u jobs/bad_nodes.txt 2>/dev/null | paste -sd,)
resub() { [ $c -lt 6 ] && sbatch -J $1 ${bad:+--exclude=$bad} jobs/iso_sweep.sbatch "$@"; }
trap "resub $*; exit 0" TERM
bash jobs/iso_sweep.sh "$@" && echo "all points done" || resub "$@"
