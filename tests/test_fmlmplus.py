"""CPU checks of the FMLM+ port (fmlmplus/).   python -m pytest tests/test_fmlmplus.py -q"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from fmlmplus.model import DiTFMLMPlus, apply_rotary, softcap_attention
from fmlmplus.sample import sample_block_diffusion, sample_refinement
from fmlmplus.train import (DEFAULTS, EMA, EOS, PAD, Dist, dD_dt, fmlm_plus_loss, get_split_indices,
                            lagrangian_target, lr_at, sample_t_interval, to_their_row)


def tiny(V=50, L=16):
    torch.manual_seed(0)
    return DiTFMLMPlus(V, L, dim=32, depth=2, heads=4, cond_dim=16, dropout=0.1, amp=False)


def test_shapes_and_init():
    m = tiny()
    x = torch.randn(3, 16, 50)
    s, t = torch.rand(3, 16), torch.rand(3, 16)
    out = m(x, s, t)
    assert out.shape == (3, 16, 50) and out.dtype == torch.float32
    # zero-initialised output layer: uniform log-probabilities at init
    assert torch.allclose(out, torch.full_like(out, -math.log(50)), atol=1e-5)
    names = set(dict(m.named_parameters()))
    for n in ("vocab_embed.embedding", "sigma_map.mlp.0.weight", "sigma_map_prime.mlp.2.bias",
              "blocks.0.adaLN_modulation.weight", "blocks.1.attn_qkv.weight", "output_layer.linear.weight",
              "output_layer.adaLN_modulation.weight"):
        assert n in names, n
    assert "rotary_emb.inv_freq" in m.state_dict()


def test_per_token_times_matter():
    m = tiny()
    for p in m.parameters():                 # leave the zero init, so that the time inputs reach the output
        torch.nn.init.normal_(p, std=0.05)
    x = torch.randn(1, 16, 50)
    s = torch.zeros(1, 16)
    t = torch.ones(1, 16)
    t2 = t.clone()
    t2[0, 3] = 0.5
    a, b = m(x, s, t), m(x, s, t2)
    assert (a - b).abs().amax() > 1e-4


def _their_rotary(x, cos, sin):         # their non-flash path (use_flash=False), x [B, L, H, D]
    def rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
    c = torch.cat([cos, cos], -1)[None, :, None, :]
    s = torch.cat([sin, sin], -1)[None, :, None, :]
    return x * c + rotate_half(x) * s


def test_rotary_matches_theirs():
    x = torch.randn(2, 10, 4, 8)
    inv = 1.0 / (10000 ** (torch.arange(0, 8, 2).float() / 8))
    f = torch.outer(torch.arange(10).float(), inv)
    assert torch.allclose(apply_rotary(x, f.cos(), f.sin()), _their_rotary(x, f.cos(), f.sin()), atol=1e-6)


def test_attention_matches_their_custom_sdpa():
    q, k, v = (torch.randn(2, 10, 4, 8) * 6 for _ in range(3))
    out = softcap_attention(q, k, v, 50.0)
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    w = torch.einsum("bhid,bhjd->bhij", qt / 8 ** 0.5, kt)
    w = 50 * torch.tanh(w / 50)
    ref = torch.einsum("bhij,bhjd->bhid", w.softmax(-1), vt).transpose(1, 2)
    assert torch.allclose(out, ref, atol=1e-5)


def test_rows():
    x = torch.tensor([EOS, 5, 6, 7, EOS, EOS, EOS, EOS])
    ids, valid = to_their_row(x)
    assert ids.tolist() == [EOS, 5, 6, 7, EOS, PAD, PAD, PAD]
    assert valid.tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
    full = torch.tensor([EOS, 1, 2, 3, 4, 5, 6, EOS])
    ids, valid = to_their_row(full)
    assert ids.tolist() == full.tolist() and valid.all()


def test_split_counts_over_global_batch():
    F_ = DEFAULTS["fmlmplus"]
    bratio = (1 - F_["diagonal_fraction"]) / F_["boundary_prob"]
    tot = [0, 0, 0, 0]
    for world, accum in ((1, 8), (4, 2), (8, 1)):
        tot = [0, 0, 0, 0]
        for r in range(world):
            for a in range(accum):
                lay = Dist(r, world, accum, 512, "cpu")
                parts = get_split_indices(512 // (world * accum), a, (0.0, 0.5, bratio), lay, global_step=7)
                assert sum(len(p) for p in parts) == 512 // (world * accum)
                for i, p in enumerate(parts):
                    tot[i] += len(p)
        assert tot == [0, 256, 8, 248], tot


def test_antithetic_draw_partitions_global_vector():
    world, accum, n = 2, 4, 8
    g = torch.Generator()
    chunks = []
    for r in range(world):
        for a in range(accum):
            g.manual_seed(123)                   # same draw on every rank and step: the chunks tile one vector
            chunks.append(sample_t_interval(n, a, Dist(r, world, accum, 64, "cpu"), g, True))
    v = torch.cat(chunks).sort().values
    bins = (v * 64).floor().long()
    assert bins.tolist() == list(range(64))      # one value per stratum


def test_loss_runs_and_backprops():
    m = tiny(V=50, L=16)
    m.train()
    x1 = torch.randint(0, 50, (8, 16))
    valid = torch.ones(8, 16, dtype=torch.long)
    lay = Dist(0, 1, 1, 8, "cpu")
    g = torch.Generator().manual_seed(0)
    loss, logs = fmlm_plus_loss(m, m, x1, valid, 0, lay, g, 0, DEFAULTS["fmlmplus"], 50)
    loss.backward()
    assert torch.isfinite(loss) and "diag" in logs and "off" in logs
    assert m.vocab_embed.embedding.grad is not None


def test_ema_and_lr():
    p = torch.nn.Parameter(torch.zeros(3))
    e = EMA([p], 0.9999)
    with torch.no_grad():
        p.fill_(1.0)
    e.update([p])
    d = min(0.9999, 2 / 11)
    assert torch.allclose(e.shadow[0], torch.full((3,), 1 - d))
    cfg = {"train": {"lr": 3e-4, "warmup": 2500}}
    assert lr_at(0, cfg) == 0.0 and abs(lr_at(1250, cfg) - 1.5e-4) < 1e-12 and lr_at(9999, cfg) == 3e-4


def test_samplers_end_to_end():
    m = tiny(V=50, L=16).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    x = sample_refinement(m, 3, 16, 50, rounds=4, flow_steps=8, threshold=0.999, device="cpu")
    assert x.shape == (3, 16) and x.max() < 50
    x = sample_refinement(m, 3, 16, 50, rounds=3, flow_steps=1, threshold=0.9, device="cpu")
    assert x.shape == (3, 16)
    x = sample_block_diffusion(m, 2, 16, 50, block_length=16, steps_per_block=4, device="cpu")
    assert x.shape == (2, 16)


def _random_tiny(dropout=0.1, std=0.05):
    torch.manual_seed(0)
    m = DiTFMLMPlus(50, 16, dim=32, depth=2, heads=4, cond_dim=16, dropout=dropout, amp=False)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=std)
    return m


def _loss(off_target=None):
    m = _random_tiny().train()
    torch.manual_seed(1)
    x1 = torch.randint(0, 50, (32, 16))
    valid = torch.ones(32, 16, dtype=torch.long)
    g = torch.Generator().manual_seed(0)
    F_ = dict(DEFAULTS["fmlmplus"])
    if off_target is not None:
        F_["off_target"] = off_target
    loss, logs = fmlm_plus_loss(m, m, x1, valid, 0, Dist(0, 1, 1, 32, "cpu"), g, 3, F_, 50)
    loss.backward()
    return loss, logs, m


def test_default_psd_path_unchanged():
    # value computed with fmlmplus/train.py before fmlmplus.off_target existed (same seed, same tiny model)
    loss, logs, _ = _loss()
    assert abs(loss.item() - 3.9103057384490967) < 1e-5, loss.item()
    assert "lag_neg_mass" not in logs
    assert _loss("psd")[0].item() == loss.item()


def _st(B=6, L=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.rand(B, L, generator=g) * 0.8
    t = s + (0.95 - s) * torch.rand(B, L, generator=g)
    s, t = s[:, :1].expand(B, L).clone(), t[:, :1].expand(B, L).clone()   # one (s, t) per row
    ctx = torch.rand(B, L, generator=g) < 0.3
    s[ctx], t[ctx] = 1.0, 1.0
    return s, t, ctx


def test_lagrangian_target_properties():
    m = _random_tiny().eval()
    s, t, ctx = _st()
    x = torch.randn(6, 16, 50)
    with torch.no_grad():
        tgt, neg = lagrangian_target(m, x, s, t)
        assert torch.isfinite(tgt).all() and (tgt > 0).all() and math.isfinite(neg.item())
        assert torch.allclose(tgt.sum(-1), torch.ones(6, 16), atol=1e-5)
        # s = t: a = 0, X = x, the target is the denoiser D_{t,t}(x)
        tgt_d, _ = lagrangian_target(m, x, t, t)
        assert torch.allclose(tgt_d, m(x, t, t).exp(), atol=1e-6)
        # unrenormalised target from its parts: D_{t,t}(X) - a (1 - c_t) dD/dt
        act = (~ctx).float()
        D, dD = dD_dt(m, x, s, t, act, "fd")
        cs, ct = s.unsqueeze(-1), t.unsqueeze(-1)
        a = torch.where(ctx, 0.0, (t - s) / (1 - s).clamp_min(1e-6)).unsqueeze(-1)
        X = x + a * (D - x)
        raw = m(X, t, t).exp() - a * (1 - ct) * dD
        assert torch.allclose(tgt, raw.clamp_min(1e-8) / raw.clamp_min(1e-8).sum(-1, keepdim=True), atol=1e-4)


def test_lagrangian_loss_runs_and_backprops():
    loss, logs, m = _loss("lagrangian")
    assert torch.isfinite(loss) and "off" in logs and "lag_neg_mass" in logs
    assert m.vocab_embed.embedding.grad is not None


def test_jvp_matches_finite_difference():
    m = _random_tiny(dropout=0.0, std=0.3).train()      # larger weights: the output depends visibly on t
    s, t, ctx = _st(seed=1)
    x = torch.randn(6, 16, 50)
    tan = (~ctx).float()
    with torch.no_grad():
        D_j, dD_j = dD_dt(m, x, s, t, tan, "jvp")
        D_f, dD_f = dD_dt(m, x, s, t, tan, "fd")
    assert torch.allclose(D_j, D_f, atol=1e-6)
    scale = dD_j.abs().max()
    assert scale > 1e-4                              # the time input does move the output
    # float32 central difference at eps = 1e-3 is round-off limited (~1e-6 / eps): measured 1.4e-3 x scale here,
    # falling to 3e-4 x scale at eps = 4e-3, so the gap is the difference's error, not the JVP's
    assert (dD_j - dD_f).abs().max() < 3e-3 * scale, ((dD_j - dD_f).abs().max(), scale)
    assert dD_j[ctx].abs().max() < scale             # context tokens' own times are held (tangent 0)
