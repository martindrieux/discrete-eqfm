#!/bin/bash
# Smoke tests of fmlmplus.off_target=lagrangian, one GPU:
#   sbatch -J fp_lag_smoke --time=00:30:00 --gres=gpu:L40S:1 jobs/gpu.sbatch "bash jobs/smoke_fmlmplus_lagrangian.sh"
# 1 unit tests; 2 bf16-autocast JVP vs float32 central difference on the full-size network (trained weights of
# TS_fmlmplus_port at 20k steps if present, read only), dropout off; 3 full recipe size for 60 steps, PSD then
# Lagrangian on the same GPU (global batch 512 = 64 x 8 accumulation), time per step.
set -x
cd /home/mdrieux/discrete-eqfm && source jobs/env.sh
O=runs/_smoke_fp_lag; C=$DEQ_ROOT/runs/_smoke_fp_lag; rm -rf $O $C ${O}_psd ${C}_psd
$PY -m pytest tests/test_fmlmplus.py -q || exit 1
$PY - <<'PY' || exit 1
import os, sys, time
sys.path.insert(0, ".")
import torch
from fmlmplus.model import build_model
from fmlmplus.train import DEFAULTS, VOCAB, TinyStoriesRows, dD_dt, lagrangian_target
dev = "cuda"
ck = os.path.join(os.environ["DEQ_ROOT"], "runs/TS_fmlmplus_port/step_0020000.pt")
m = build_model(DEFAULTS["model"], VOCAB, 128)
if os.path.exists(ck):
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=False)["ema"]); print("weights:", ck)
else:
    torch.manual_seed(0); [torch.nn.init.normal_(p, std=0.02) for p in m.parameters()]; print("weights: random")
m = m.to(dev).eval()
ds = TinyStoriesRows("data/tinystories_train.bin", 128)
x1 = torch.stack([ds[i][0] for i in range(8)]).to(dev)
g = torch.Generator(device=dev).manual_seed(0)
s = (torch.rand(8, 1, device=dev, generator=g) * 0.8).expand(8, 128).clone()
t = (s + (0.95 - s) * torch.rand(8, 1, device=dev, generator=g)).expand(8, 128).clone()
ctx = torch.rand(8, 128, device=dev, generator=g) < 0.3
s[ctx], t[ctx] = 1.0, 1.0
xd = torch.nn.functional.one_hot(x1, VOCAB).float()
x = (1 - s[..., None]) * torch.randn_like(xd) + s[..., None] * xd
tan = (~ctx).float()
with torch.no_grad():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, j = dD_dt(m, x, s, t, tan, "jvp")
    _, f = dD_dt(m, x, s, t, tan, "fd")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=False):
        m.amp = False; _, j32 = dD_dt(m, x, s, t, tan, "jvp"); m.amp = True
    act = ~ctx
    rel = lambda a, b: ((a - b)[act].norm() / b[act].norm()).item()
    print(f"|dD/dt| max {f.abs().max().item():.3e}; relative L2 error: bf16 jvp vs fp32 fd {rel(j, f):.3e}, "
          f"fp32 jvp vs fp32 fd {rel(j32, f):.3e}, bf16 jvp vs fp32 jvp {rel(j, j32):.3e}")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tgt, neg = lagrangian_target(m, x, s, t)
    print(f"target: finite {torch.isfinite(tgt).all().item()}, sum-1 max err {(tgt.sum(-1) - 1).abs().max().item():.2e}, "
          f"negative mass before clamp {neg.item():.3e}")
PY
F="train.steps=60 train.log_every=20 train.save_every=60 train.keep_every=0 data.path=data/tinystories_train.bin"
$PY -u scripts/train_fmlmplus.py $F out_dir=${O}_psd ckpt_dir=${C}_psd || exit 1
$PY -u scripts/train_fmlmplus.py $F fmlmplus.off_target=lagrangian out_dir=$O ckpt_dir=$C || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv
for d in ${O}_psd $O; do echo $d; cat $d/log.jsonl; done
