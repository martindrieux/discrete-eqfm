"""Training of FMLM+ on TinyStories, ported from their algo.py (FMLMPlus.loss / _loss / _sample_st_primary /
_get_split_indices / _sample_t_interval), trainer_base.py and models/ema.py, with the flags of their
scripts/train/tinystories.sh.

    python -m fmlmplus.train [config.yaml] key=value ...           (one GPU)
    accelerate launch --multi_gpu --num_processes G fmlmplus/train.py ...   or   torchrun --nproc_per_node G ...

Interface as scripts/train_flow_map.py: resume from <ckpt_dir>/last.pt, last.pt every train.save_every steps,
step_XXXXXXX.pt (EMA weights) every train.keep_every steps, log.jsonl / "step N | loss ..." lines in out_dir,
checkpoint + INTERRUPTED + exit code 3 on SIGTERM or after train.max_minutes. The job pool writes DONE after its
evaluation; standalone runs can ask for it with train.mark_done=true.
"""
import copy
import json
import math
import os
import signal
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml

from fmlmplus import nb
from fmlmplus.model import build_model

EOS = 50256          # GPT-2 <|endoftext|>: their BOS and EOS (BertProcessing post-processor with bos = eos = 50256)
PAD = 50257          # their tokenizer gets an added '[PAD]' token: id 50257, len(tokenizer) = 50258
VOCAB = 50258

DEFAULTS = {
    "seed": 0,
    "out_dir": "runs/fmlmplus",
    "ckpt_dir": None,
    "data": {"path": "data/tinystories_train.bin", "seq_len": 128},
    "model": {"dim": 512, "depth": 8, "heads": 8, "cond_dim": 128, "dropout": 0.1, "softcap": 50.0, "logit_cap": 30.0},
    "fmlmplus": {"sample_clean": "uniform", "time_sampling": "uniform_diff", "diagonal_fraction": 0.5,
                 "add_boundary": True, "boundary_prob": 32, "p_distill": 0.0, "distillation_method": "PSD",
                 "antithetic": True, "t_min": 0.0, "t_max": 1.0, "off_target": "psd"},
    "train": {"steps": 100000, "batch_size": 64, "grad_accum": 8, "lr": 3.0e-4, "warmup": 2500,
              "betas": [0.9, 0.999], "eps": 1.0e-8, "weight_decay": 0.0, "grad_clip": 1.0, "ema": 0.9999,
              "precision": "bf16", "num_workers": 4, "log_every": 100, "save_every": 2500, "keep_every": 20000,
              "resume": True, "max_minutes": 0, "mark_done": False},
}


# ---------------------------------------------------------------- config
def _merge(base, new):
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def parse_cli(argv):
    cfg = copy.deepcopy(DEFAULTS)
    if argv and "=" not in argv[0]:
        with open(argv[0]) as f:
            _merge(cfg, yaml.safe_load(f) or {})
        argv = argv[1:]
    for item in argv:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        v = yaml.safe_load(value)
        if isinstance(v, str):
            try:
                v = float(v)
            except ValueError:
                pass
        node[leaf] = v
    return cfg


# ---------------------------------------------------------------- data
class TinyStoriesRows(torch.utils.data.Dataset):
    """Rows of data/tinystories_train.bin (scripts/prepare_tinystories.py): <eos> story <eos> then <eos> padding, 128
    GPT-2 tokens, story truncated to 126 tokens. Their rows (dataloader.py, wrap=False): tokenizer(text,
    max_length=128, padding='max_length', truncation=True) with BOS = EOS = 50256 added around the story and the added
    [PAD] = 50257 after it; attention_mask = 1 on BOS, story, EOS and 0 on the padding. Here the padding after the
    closing <eos> is turned back into [PAD] and valid = attention_mask, so both rows are identical."""

    def __init__(self, path, seq_len):
        self.path, self.seq_len = path, seq_len
        shape = np.load(path, mmap_mode="r").shape
        assert shape[1] == seq_len
        self.n, self._data = shape[0], None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self._data is None:
            self._data = np.load(self.path, mmap_mode="r")
        x = torch.from_numpy(self._data[i].astype(np.int64))
        return to_their_row(x)


def to_their_row(x):
    """x [L] with <eos> padding -> (ids with [PAD] padding, valid mask = their attention_mask)."""
    L = x.shape[-1]
    eos = (x[1:] == EOS).nonzero()
    close = int(eos[0]) + 1 if len(eos) else L - 1
    pos = torch.arange(L)
    ids = torch.where(pos > close, torch.full_like(x, PAD), x)
    return ids, (pos <= close).long()


# ---------------------------------------------------------------- their batch-level draws
class Dist:
    """Rank / world / accumulation layout, for the draws that their code makes over the global batch."""

    def __init__(self, rank, world, accum, global_batch, device):
        self.rank, self.world, self.accum, self.global_batch, self.device = rank, world, accum, global_batch, device


def sample_t_interval(n, accum_step, layout, gen, antithetic, t_min=0.0, t_max=1.0):
    """Their _sample_t_interval in training: global_batch values, stratified (antithetic) and permuted, then this
    rank's and this accumulation step's chunk. `gen` is identical on every rank (their ranks share the seed)."""
    N = layout.global_batch
    eps = torch.rand(N, device=layout.device, generator=gen)
    if antithetic:
        offset = torch.arange(N, device=layout.device) / N
        eps = (eps / N + offset) % 1
        eps = eps[torch.randperm(N, device=layout.device, generator=gen)]
    t = (t_max - t_min) * eps + t_min
    return t.chunk(layout.world)[layout.rank].chunk(layout.accum)[accum_step][:n]


def get_split_indices(n, accum_step, ratios, layout, global_step):
    """Their _get_split_indices: exact global counts per category spread over the (rank, accumulation) chunks, then a
    permutation seeded by global_step * chunks + chunk index. Returns one index tensor per category (len(ratios) + 1)."""
    n_total, total_chunks = layout.global_batch, layout.world * layout.accum
    chunk_idx = layout.rank * layout.accum + accum_step
    counts, net, prev = [0] * (len(ratios) + 1), 0, 0
    for i, r in enumerate(ratios):
        net += r
        num = int(n_total * net)
        counts[i], prev = num - prev, num
    counts[-1] = n_total - prev
    local = []
    for cnt in counts:
        base, rem = divmod(cnt, total_chunks)
        local.append(base + (1 if chunk_idx < rem else 0))
    assign = torch.empty(sum(local), device=layout.device, dtype=torch.long)
    off = 0
    for i, cnt in enumerate(local):
        assign[off:off + cnt] = i
        off += cnt
    g = torch.Generator(device=layout.device)
    g.manual_seed(global_step * total_chunks + chunk_idx)
    assign = assign[torch.randperm(len(assign), device=layout.device, generator=g)][:n]
    return [(assign == i).nonzero(as_tuple=True)[0] for i in range(len(counts))]


# ---------------------------------------------------------------- loss
@nb.core
def sample_st(B, L, accum_step, layout, gen, F_):
    """Their _sample_st_primary (no prompt): per-row s, t from (s_n, d_n) by time_sampling, per-token clean context
    with probability f ~ U[0, 1] (antithetic over the global batch), context tokens get s = t = t_max."""
    t_min, t_max, span = F_["t_min"], F_["t_max"], F_["t_max"] - F_["t_min"]
    s_n = sample_t_interval(B, accum_step, layout, gen, F_["antithetic"], t_min, t_max)
    d_n = sample_t_interval(B, accum_step, layout, gen, F_["antithetic"], t_min, t_max)
    s_n, d_n = (s_n - t_min) / max(span, 1e-8), (d_n - t_min) / max(span, 1e-8)
    if F_["time_sampling"] == "uniform_diff":
        s = t_min + span * (s_n * (1.0 - d_n))
        t = t_min + span * (s_n * (1.0 - d_n) + d_n)
    elif F_["time_sampling"] == "uniform":
        s, t = t_min + span * s_n, t_min + span * d_n
        s, t = torch.minimum(s, t), torch.maximum(s, t)
    else:
        raise ValueError(F_["time_sampling"])
    if F_["sample_clean"] == "uniform":
        f = sample_t_interval(B, accum_step, layout, gen, F_["antithetic"], 0.0, 1.0)
        is_context = torch.rand(B, L, device=layout.device) < f.unsqueeze(1)
    elif F_["sample_clean"] == "none":
        is_context = torch.zeros(B, L, device=layout.device, dtype=torch.bool)
    else:
        raise ValueError(F_["sample_clean"])
    s = s.unsqueeze(1).expand(B, L).clone()
    t = t.unsqueeze(1).expand(B, L).clone()
    s[is_context] = t_max
    t[is_context] = t_max
    return s, t


@nb.core
def psd_target(target_model, x, s, t):
    """Their PSD off-diagonal target (linear clock): u = (s + t) / 2, D_1 = D_{s,u}(x), x' = flow map s -> u,
    D_2 = D_{u,t}(x'), lambda D_1 + (1 - lambda) D_2. Call under no_grad."""
    u = (s + t) / 2.0
    cs, cu, ct = s.unsqueeze(-1), u.unsqueeze(-1), t.unsqueeze(-1)
    D_su = target_model(x, s, u).exp()
    X_su = (1 - cu + 1e-8) / (1 - cs + 1e-8) * x + (cu - cs) / (1 - cs + 1e-8) * D_su
    D_ut = target_model(X_su, u, t).exp()
    lam = (1 - ct) * (cu - cs) / ((1 - cu) * (ct - cs) + 1e-8)
    return lam * D_su + (1 - lam) * D_ut


def clip_renorm_probs(p, eps=1e-8):
    """Their FMLMPlus._clip_renorm_probs: clamp at eps, renormalise each token's distribution to sum 1."""
    p = p.clamp_min(eps)
    return p / p.sum(dim=-1, keepdim=True).clamp_min(eps)


def dD_dt(target_model, x, s, t, tangent, method="jvp", fd_eps=1e-3):
    """(D_{s,t}(x), d/dt D_{s,t}(x) along `tangent` on the per-token t input), D = softmax probabilities.
    jvp: forward-mode AD (torch.func.jvp) through the network, in the caller's autocast state.
    fd: central difference (D(t + eps tan) - D(t - eps tan)) / (2 eps) in float32 with autocast off; the three calls
    share one dropout mask (same RNG state), so that the difference is not dropout noise."""
    if method == "jvp":
        return torch.func.jvp(lambda tt: target_model(x, s, tt).exp(), (t,), (tangent,))
    if method != "fd":
        raise ValueError(method)
    devices = [x.device] if x.device.type == "cuda" else []
    seed = int(torch.randint(0, 2 ** 62, (1,)))
    outs = []
    for tt in (t, t + fd_eps * tangent, t - fd_eps * tangent):
        with torch.random.fork_rng(devices=devices), \
                torch.autocast(device_type=x.device.type, enabled=False):
            torch.manual_seed(seed)
            amp, target_model.amp = getattr(target_model, "amp", False), False
            try:
                outs.append(target_model(x.float(), s.float(), tt.float()).exp())
            finally:
                target_model.amp = amp
    return outs[0], (outs[1] - outs[2]) / (2 * fd_eps)


@nb.core
def lagrangian_target(target_model, x, s, t, t_max=1.0, method="jvp"):
    """EqFM Lagrangian off-diagonal target in their (s, t) parameterisation, linear clock c = tau, per token:
    X = x + a (D_{s,t}(x) - x), a = (c_t - c_s) / (1 - c_s); the condition d/dt X_{s,t}(x) = v_t(X_{s,t}(x)) with
    v_t(y) = (D_{t,t}(y) - y) / (1 - c_t) gives  D_{s,t}(x) = D_{t,t}(X) - a (1 - c_t) d/dt D_{s,t}(x),  so the target is
    sg[ D_{t,t}(X) - a (1 - c_t) d/dt D_{s,t}(x) ], clamped and renormalised (it can go slightly negative).
    Same network, train mode, under no_grad as their PSD target. Context tokens (s = t = t_max) stay unmoved (a = 0)
    and get tangent 0. Not for tokens with t = 1 (degenerate there: the caller keeps PSD).
    Returns (target probabilities, mean negative mass per active token before the clamp)."""
    active = s < t_max - 1e-7
    cs, ct = s.unsqueeze(-1), t.unsqueeze(-1)
    D_st, dD = dD_dt(target_model, x, s, t, active.to(t.dtype), method)
    D_st, dD = D_st.float(), dD.float()
    X = (1 - ct + 1e-8) / (1 - cs + 1e-8) * x + (ct - cs) / (1 - cs + 1e-8) * D_st
    D_tt = target_model(X, t, t).exp()
    a = (ct - cs) / (1 - cs + 1e-8)
    raw = D_tt - a * (1 - ct) * dD
    neg = (raw.clamp(max=0).sum(-1).neg() * active).sum() / active.sum().clamp(min=1)
    return clip_renorm_probs(raw), neg


@nb.core
def fmlm_plus_loss(model, target_model, x1, valid, accum_step, layout, gen, global_step, F_, V):
    """Their FMLMPlus.loss (distillation_method = PSD, linear clock c = tau; fmlmplus.off_target = lagrangian swaps the
    off-diagonal target for `lagrangian_target`, except on rows with t = 1) and FMLMPlus._loss (sum over valid tokens
    divided by the number of active tokens). `model` gets the gradient; `target_model` (same weights, no DDP wrapper,
    still in train mode as theirs: dropout on) builds the off-diagonal targets under no_grad.
    Returns (scalar loss, logs)."""
    B, L = x1.shape
    s, t = sample_st(B, L, accum_step, layout, gen, F_)
    p_distill = 0.0              # no MDLM teacher in the TinyStories recipe (p_distill = 0)
    boundary_ratio = 0.0
    if F_["add_boundary"]:
        boundary_ratio = (1 - p_distill) * (1.0 - F_["diagonal_fraction"]) * (1.0 / F_["boundary_prob"])
    _, idx_diag, idx_bndry, idx_off = get_split_indices(
        B, accum_step, (p_distill, (1 - p_distill) * F_["diagonal_fraction"], boundary_ratio), layout, global_step)
    active = s < F_["t_max"] - 1e-7
    if idx_diag.numel() > 0:                      # diagonal rows: s = t = (t - s) on the noisy tokens
        if F_["time_sampling"] == "uniform_diff":
            delta = t[idx_diag] - s[idx_diag]
            s[idx_diag] = torch.where(active[idx_diag], delta, s[idx_diag])
            t[idx_diag] = torch.where(active[idx_diag], delta, t[idx_diag])
        else:
            u = s[idx_diag] / (t[idx_diag] + 1e-8)
            s[idx_diag] = torch.where(active[idx_diag], u, s[idx_diag])
            t[idx_diag] = torch.where(active[idx_diag], u, t[idx_diag])
    bndry = torch.zeros_like(active)
    if idx_bndry.numel() > 0:                     # boundary rows: the whole jump s = 0 -> t = 1 on the noisy tokens
        bndry[idx_bndry] = active[idx_bndry]
    s[bndry] = 0.0
    t[bndry] = 1.0
    s, t = s.clamp(0.0, 1.0), t.clamp(0.0, 1.0)
    idx_off = torch.cat([idx_off, idx_bndry])
    c_s, c_t = s, t                               # skip_time_reparam: linear clock

    target_data = F.one_hot(x1, V).float()        # their corrupt_continuous (self.dtype = float32)
    noise = torch.randn_like(target_data)
    x_s = (1 - c_s.unsqueeze(-1)) * noise + c_s.unsqueeze(-1) * target_data
    log_D = model(x_s, s, t)

    loss = torch.zeros(B, L, device=x1.device)
    logs = {}
    if idx_diag.numel() > 0:
        diag = -(target_data[idx_diag] * log_D[idx_diag]).sum(-1) * active[idx_diag]
        loss[idx_diag] = diag
        logs["diag"] = diag.mean().item()
    if idx_off.numel() > 0:
        with torch.no_grad():
            x_od, s_od, t_od = x_s[idx_off], s[idx_off], t[idx_off]
            off_target = F_.get("off_target", "psd")
            if off_target == "psd":
                target = psd_target(target_model, x_od, s_od, t_od)
            elif off_target == "lagrangian":
                # rows with (1 - c_t) = 0 on a noisy token (the boundary rows s = 0, t = 1, and any t = 1) keep PSD
                whole = torch.zeros(len(idx_off), dtype=torch.bool, device=x1.device)
                whole[len(idx_off) - idx_bndry.numel():] = True
                whole |= (active[idx_off] & (t_od >= 1.0 - 1e-7)).any(-1)
                target = torch.empty_like(x_od)
                if whole.any():
                    target[whole] = psd_target(target_model, x_od[whole], s_od[whole], t_od[whole])
                if (~whole).any():
                    target[~whole], neg = lagrangian_target(target_model, x_od[~whole], s_od[~whole], t_od[~whole],
                                                            F_["t_max"])
                    logs["lag_neg_mass"] = neg.item()
            else:
                raise ValueError(off_target)
        off = -(target * log_D[idx_off]).sum(-1) * active[idx_off]
        loss[idx_off] = off
        logs["off"] = off.mean().item()
    nlls = (loss * valid).sum()
    denom = (valid.bool() & (loss > 0)).sum().clamp(min=1)
    out = nlls / denom
    logs["loss"] = out.item()
    return out, logs


# ---------------------------------------------------------------- EMA (their models/ema.py)
class EMA:
    def __init__(self, params, decay):
        self.decay, self.num_updates = decay, 0
        self.shadow = [p.clone().detach() for p in params if p.requires_grad]

    @torch.no_grad()
    def update(self, params):
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        for s, p in zip(self.shadow, [p for p in params if p.requires_grad]):
            s.sub_((1.0 - decay) * (s - p))

    def state_dict(self, model):
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        return {"decay": self.decay, "num_updates": self.num_updates,
                "shadow": {n: s.detach().cpu() for n, s in zip(names, self.shadow)}}

    def load_state_dict(self, sd, model):
        self.decay, self.num_updates = sd["decay"], sd["num_updates"]
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        dev = next(model.parameters()).device
        self.shadow = [sd["shadow"][n].to(dev) for n in names]

    def weights(self, model):
        """A full state dict of `model` with the averaged parameters (buffers from the model)."""
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        sd.update({n: s.detach().cpu().clone() for n, s in
                   zip([n for n, p in model.named_parameters() if p.requires_grad], self.shadow)})
        return sd


def lr_at(step, cfg):
    """transformers.get_constant_schedule_with_warmup(num_warmup_steps): lr * min(1, k / warmup) at optimizer step k
    (k = 0 for the first update, as a LambdaLR stepped after each update)."""
    w = cfg["train"]["warmup"]
    return cfg["train"]["lr"] * (float(step) / max(1.0, w) if step < w else 1.0)


def load_ema_model(path, device="cpu"):
    """The network of a checkpoint written by `train`, with its EMA weights, in eval mode. Returns (model, ckpt)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    model = build_model(cfg["model"], ckpt["vocab_size"], ckpt["seq_len"])
    model.load_state_dict(ckpt["ema"])
    return model.to(device).eval().requires_grad_(False), ckpt


# ---------------------------------------------------------------- loop
def _save(state, path):
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def main(argv=None):
    cfg = parse_cli(sys.argv[1:] if argv is None else argv)
    T, F_ = cfg["train"], cfg["fmlmplus"]
    assert F_["distillation_method"] == "PSD" and float(F_["p_distill"]) == 0.0, "only the TinyStories recipe is ported"
    started = time.time()
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True      # their main.py
    torch.backends.cudnn.allow_tf32 = True
    is_main = rank == 0
    ckpt_dir = cfg["ckpt_dir"] or cfg["out_dir"]
    if is_main:
        os.makedirs(cfg["out_dir"], exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        with open(os.path.join(cfg["out_dir"], "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
    accum = int(T["grad_accum"])
    layout = Dist(rank, world, accum, int(T["batch_size"]) * world * accum, device)

    torch.manual_seed(cfg["seed"])          # same initial weights on every rank
    model = build_model(cfg["model"], VOCAB, cfg["data"]["seq_len"]).to(device)
    if T["precision"] != "bf16":
        model.amp = False
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], betas=tuple(T["betas"]), eps=T["eps"],
                            weight_decay=T["weight_decay"])
    ema = EMA(model.parameters(), T["ema"])
    step, last = 0, os.path.join(ckpt_dir, "last.pt")
    if T["resume"] and os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        ema.load_state_dict(ck["ema_state"], model)
        step = ck["step"]
        del ck
        if is_main:
            print(f"resumed from {last} at step {step}", flush=True)
    # per-rank stream (noise, context Bernoulli, dropout, data order); a resumed run draws new values
    torch.manual_seed(cfg["seed"] * 1000 + rank + 7919 * step)
    gen = torch.Generator(device=device)    # identical on all ranks: the global-batch draws of their code

    dataset = TinyStoriesRows(cfg["data"]["path"], cfg["data"]["seq_len"])
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                                  seed=cfg["seed"], drop_last=True)
    epoch = step               # a new permutation for each (re)start
    sampler.set_epoch(epoch)
    loader = torch.utils.data.DataLoader(dataset, batch_size=T["batch_size"], sampler=sampler, drop_last=True,
                                         num_workers=T["num_workers"], pin_memory=True,
                                         persistent_workers=T["num_workers"] > 0)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank]) if world > 1 else model

    stop = {"signal": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("signal", True))

    def save(name, full=True):
        state = {"ema": ema.weights(model), "step": step, "cfg": cfg, "kind": "fmlm-plus", "vocab_size": VOCAB,
                 "seq_len": cfg["data"]["seq_len"]}
        if full:
            state.update(model=model.state_dict(), opt=opt.state_dict(), ema_state=ema.state_dict(model))
        _save(state, os.path.join(ckpt_dir, name))

    if is_main:
        n = sum(p.numel() for p in model.parameters())
        print(f"fmlm-plus: {n / 1e6:.2f}M parameters, vocab {VOCAB}, length {cfg['data']['seq_len']}, "
              f"{world} process(es) x {T['batch_size']} x {accum} accumulation = global batch {layout.global_batch}",
              flush=True)
    model.train()
    data = iter(loader)
    tic, sums, nlog = time.time(), {}, 0
    while step < T["steps"]:
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        for a in range(accum):
            try:
                ids, valid = next(data)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                data = iter(loader)
                ids, valid = next(data)
            ids, valid = ids.to(device, non_blocking=True), valid.to(device, non_blocking=True)
            gen.manual_seed((cfg["seed"] * 1_000_003 + step * accum + a) % (2 ** 63))
            sync = a == accum - 1 or world == 1
            ctx = ddp.no_sync() if (world > 1 and not sync) else _null()
            with ctx:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=T["precision"] == "bf16"):
                    loss, logs = fmlm_plus_loss(ddp, model, ids, valid, a, layout, gen, step, F_, VOCAB)
                (loss / accum).backward()           # Lightning divides by accumulate_grad_batches
            for k, v in logs.items():
                sums[k] = sums.get(k, 0.0) + v / accum
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), T["grad_clip"]) if T["grad_clip"] else None
        opt.step()
        opt.zero_grad(set_to_none=True)
        ema.update(model.parameters())
        step += 1
        nlog += 1
        if gnorm is not None:
            sums["grad_norm"] = sums.get("grad_norm", 0.0) + float(gnorm)
        want_stop = stop["signal"] or (is_main and T["max_minutes"] and time.time() - started > 60 * T["max_minutes"])
        if world > 1:
            flag = torch.tensor([1.0 if want_stop else 0.0], device=device)
            dist.all_reduce(flag)
            want_stop = flag.item() > 0
        if want_stop and step < T["steps"]:
            if is_main:
                save("last.pt")
                open(os.path.join(cfg["out_dir"], "INTERRUPTED"), "w").close()
                print(f"interrupted at step {step}: checkpoint written, exiting with code 3", flush=True)
            if world > 1:
                dist.barrier()
            sys.exit(3)
        if not is_main:
            continue
        if step % T["log_every"] == 0 or step == T["steps"]:
            avg = {k: v / nlog for k, v in sums.items()}
            rate = nlog / (time.time() - tic)
            print(f"step {step:>8d} | " + " | ".join(f"{k} {v:.4f}" for k, v in avg.items())
                  + f" | lr {lr:.2e} | {rate:.2f} it/s", flush=True)
            with open(os.path.join(cfg["out_dir"], "log.jsonl"), "a") as f:
                f.write(json.dumps({"step": step, "lr": lr, "sec_per_step": 1.0 / rate, **avg}) + "\n")
            tic, sums, nlog = time.time(), {}, 0
        if step % T["save_every"] == 0 or step == T["steps"]:
            save("last.pt")
        if T["keep_every"] and step % T["keep_every"] == 0 and step < T["steps"]:
            save(f"step_{step:07d}.pt", full=False)
    if world > 1:
        dist.barrier()
    if is_main and T["mark_done"]:
        open(os.path.join(cfg["out_dir"], "DONE"), "w").close()
    if world > 1:
        dist.destroy_process_group()


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
