# Sourced by every job. Picks the cluster from DEQ_CLUSTER if set, else from the host name (orchard-* = Orchard).
if [ -z "${DEQ_CLUSTER:-}" ]; then
  case "$(hostname)" in
    orchard-*) DEQ_CLUSTER=orchard ;;
    *) DEQ_CLUSTER=babel ;;
  esac
fi
if [ "$DEQ_CLUSTER" = orchard ]; then
  # Orchard (CMU GPU cloud): everything lives in home; venv ~/venvs/eqfm; compute-node internet not assumed,
  # so Hugging Face reads the cache filled from the login node (Xet off: the legacy id gpt2-large fails with Xet).
  # Home is NFS and reads at a few MB/s on compute nodes (import torch took 255 s), so inside a job the venv and
  # the GPT-2 judge cache are unpacked once per node from ~/stage/*.tar to node-local disk and used from there.
  export DEQ_ROOT=$HOME/deqfm
  export HF_HOME=$HOME/.cache/huggingface HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=1
  export PY=$HOME/venvs/eqfm/bin/python
  DEQ_VENV=$HOME/venvs/eqfm
  if [ -n "${SLURM_JOB_ID:-}" ] && [ -f $HOME/stage/venv_eqfm.tar ] && [ "${DEQ_STAGE:-1}" != 0 ]; then
    for d in ${DEQ_LOCAL:-} /mnt/localssd /tmp; do [ -d "$d" ] && [ -w "$d" ] && { DEQ_LOCAL=$d; break; }; done
    L=$DEQ_LOCAL/deqfm-stage-$USER
    mkdir -p $L
    (
      flock 9
      for t in venv_eqfm hf_judge; do
        [ -f $HOME/stage/$t.tar ] || continue
        if [ ! -f $L/$t.done ] || [ $HOME/stage/$t.tar -nt $L/$t.done ]; then
          s=$(date +%s); rm -rf $L/$t; mkdir -p $L/$t
          tar -C $L/$t -xf $HOME/stage/$t.tar && touch $L/$t.done
          echo "env.sh: unpacked $t to $L/$t in $(( $(date +%s) - s )) s" >&2
        fi
      done
    ) 9>$L/.lock
    if [ -f $L/venv_eqfm.done ]; then
      DEQ_VENV=$L/venv_eqfm/venvs/eqfm
      export PY=$DEQ_VENV/bin/python
    fi
    [ -f $L/hf_judge.done ] && export HF_HOME=$L/hf_judge   # holds hub/models--gpt2{,-large}; offline
  fi
  export VIRTUAL_ENV=$DEQ_VENV PATH=$DEQ_VENV/bin:$PATH
  export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
else
# Babel. Big files live on /data/user_data (compute nodes only); the repo and small logs live in home.
export DEQ_ROOT=/data/user_data/mdrieux/deqfm
export HF_HOME=$DEQ_ROOT/hf
export PY=/home/mdrieux/discrete-eqfm/.venv/bin/python
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
fi
