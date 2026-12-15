"""Precompute a bank of per-position progress vectors of the adaptive-speed process (loss.adaptive_bank).

    python scripts/make_time_bank.py CKPT out=PATH [num=200000] [beta=16] [power=2] [base=1] [steps=8] [seed=12345]
                                     [data.path=...]

For `num` sequences y drawn at random from the training data (indices from `seed`, independent of training order):
x_1 = one-hot(y), x_0 ~ N(0, I), s = tau(t) with t by the field recipe's diag_time law (stratified), then the speed
process of losses.speed_clock_state with the network of CKPT (EMA weights, eval mode):
    u_0^l = 0,  u_{j+1}^l = min(1, u_j^l + (s / steps)(base + beta (g_j^l)^power)),  g_j^l = max_v D(x_j)^l_v.
Saves {"u": float32 [num, L] (u_steps), "cfg": the options}. No gradient; batch 128.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import torch

from deqfm.clocks import build_clock
from deqfm.data import build_dataset
from deqfm.losses import sample_diag_time, speed_clock_state
from deqfm.nets import make_fn, probs_fn
from deqfm.reparam import get_reparam
from deqfm.trainer import load_model


def main():
    path = sys.argv[1]
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    dev = "cuda"
    model, ck = load_model(path, dev)
    c = ck["cfg"]
    data_cfg = dict(c["data"]); data_cfg["path"] = opts.get("data.path", data_cfg["path"])
    ds = build_dataset(data_cfg)
    V, rep, clock = ck["vocab_size"], get_reparam(ck["vocab_size"]), build_clock(c["clock"])
    num, B = int(opts.get("num", 200000)), 128
    beta, power, base, steps = float(opts.get("beta", 16)), float(opts.get("power", 2)), float(opts.get("base", 1)), int(opts.get("steps", 8))
    g = torch.Generator().manual_seed(int(opts.get("seed", 12345)))
    idx = torch.randint(len(ds), (num,), generator=g)
    torch.manual_seed(int(opts.get("seed", 12345)))
    f = probs_fn(make_fn(model, c["model"]["cond"], clock, V))
    score = lambda y, s: f(y, s, torch.zeros_like(s))
    out = []
    with torch.no_grad():
        for i in range(0, num, B):
            tok = torch.stack([torch.as_tensor(np.asarray(ds[int(j)], dtype=np.int64)) for j in idx[i:i + B]]).long().to(dev)
            t, _ = sample_diag_time(tok.shape[0], c["loss"]["diag_time"], c["loss"]["t_eps"], dev, rep, True)
            out.append(speed_clock_state(score, tok, V, t, rep, beta, power, base, "maxprob", steps, return_u=True).float().cpu())
            if (i // B) % 100 == 0:
                print(f"{i + B}/{num}, clean share so far {torch.cat(out).ge(1).float().mean():.3f}", flush=True)
    u = torch.cat(out)
    torch.save({"u": u, "cfg": {"ckpt": path, "num": num, "beta": beta, "power": power, "base": base, "steps": steps}}, opts["out"])
    print("saved", opts["out"], tuple(u.shape), "clean share", float(u.ge(1).float().mean()))


if __name__ == "__main__":
    main()
