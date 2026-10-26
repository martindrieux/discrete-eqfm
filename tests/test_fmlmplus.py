"""CPU checks of the FMLM+ port (fmlmplus/).   python -m pytest tests/test_fmlmplus.py -q"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from fmlmplus.model import DiTFMLMPlus, apply_rotary, softcap_attention
from fmlmplus.sample import sample_block_diffusion, sample_refinement
from fmlmplus.train import (DEFAULTS, EMA, EOS, PAD, Dist, fmlm_plus_loss, get_split_indices, lr_at,
                            sample_t_interval, to_their_row)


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
