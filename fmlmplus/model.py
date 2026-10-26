"""The DiT of FMLM+ as trained on TinyStories (their models/dit.py + models/dit_fmlm_plus.py, model=mini, algo=fmlm_plus).

    model(x, s, t) -> log-probabilities [B, L, V] (float32)

x is a continuous state [B, L, V] (noise / one-hot interpolation; their `vocab_lookup` path: x @ E), s and t are
per-token times [B, L] (their double_temb: sigma_map(s) + sigma_map_prime(t), embedded per token and fed to adaLN per
token). Parameter names are theirs, so a state dict of their backbone loads with `load_state_dict`.

Numerics follow their mixed precision: token embedding and time embeddings in float32 (their forward runs the backbone
under autocast(float32)); transformer blocks and the output layer under bf16 autocast with a float32 residual stream
(LayerNorm returns float32, the bf16 branch outputs are added to it); logits are capped by 30 tanh(logits / 30) in the
logit dtype and turned into float32 log-probabilities (their `_process_model_output`).

Differences from their code, none of which changes the function computed:
  * flash_attn.flash_attn_qkvpacked_func(softcap=50) is replaced by an explicit attention with the same tanh soft-cap
    on the scores (torch SDPA has no soft-cap): scores and softmax in float32 from the bf16 q, k (flash also
    accumulates the scores in float32), probabilities cast to bf16 for the product with v (as flash does).
  * flash_attn.layers.rotary.apply_rotary_emb_qkv_ (non-interleaved) is replaced by the same rotation in torch:
    halves (x1, x2) -> (x1 cos - x2 sin, x1 sin + x2 cos) on q and k, cos/sin cast to the bf16 dtype first as theirs.
  * `scale_by_sigma` and `vocab_lookup` are read by nothing in their DiT forward (vocab_lookup appears only in the
    config); the continuous input always goes through the einsum with the embedding matrix, as here.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = F.layer_norm(x.float(), [self.dim])
        return x * self.weight[None, None, :]


def modulate(x, shift, scale):
    return x * (1 + scale) + shift


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size, bias=True), nn.SiLU(),
                                 nn.Linear(hidden_size, hidden_size, bias=True))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32,
                                                                device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


class Rotary(nn.Module):
    """cos, sin [L, head_dim / 2] in float32 (their Rotary keeps the duplicated halves; only the first half is used)."""

    def __init__(self, dim, base=10_000):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)))

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq.clone())
        return freqs.cos(), freqs.sin()


def apply_rotary(x, cos, sin):
    """x [B, L, H, D]; cos, sin [L, D/2] already in x.dtype. Non-interleaved rotation (flash_attn rotary, interleaved=False),
    computed in float32 and returned in x.dtype as the flash kernel does."""
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d].float(), x[..., d:].float()
    c, s = cos.float()[None, :, None, :], sin.float()[None, :, None, :]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(x.dtype)


def softcap_attention(q, k, v, softcap):
    """q, k, v [B, L, H, D] (bf16). Non-causal attention with tanh soft-cap on the scores, as
    flash_attn_qkvpacked_func(qkv, 0.0, causal=False, softcap=softcap). Returns [B, L, H, D] in v.dtype."""
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    with torch.autocast(device_type=q.device.type, enabled=False):
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        if softcap > 0:
            scores = softcap * torch.tanh(scores / softcap)
        p = scores.softmax(dim=-1)
        out = torch.matmul(p.to(v.dtype), v)
    return out.transpose(1, 2)


class DDiTBlock(nn.Module):
    """Their DDiTBlockFLM_PLUS: adaLN conditioning per token (c [B, L, cond_dim]) or per sequence (c [B, cond_dim])."""

    def __init__(self, dim, n_heads, cond_dim, mlp_ratio=4, dropout=0.1, softcap=50.0):
        super().__init__()
        self.n_heads, self.softcap, self.dropout = n_heads, softcap, dropout
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim, bias=True), nn.GELU(approximate="tanh"),
                                 nn.Linear(mlp_ratio * dim, dim, bias=True))
        self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x, cos, sin, c):
        B, L, _ = x.shape
        x_skip = x
        x = self.norm1(x)
        mod = self.adaLN_modulation(c)
        if c.ndim == 2:
            mod = mod[:, None]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=2)
        x = modulate(x, shift_msa, scale_msa)
        qkv = self.attn_qkv(x).view(B, L, 3, self.n_heads, -1)
        q, k, v = qkv.unbind(dim=2)
        with torch.autocast(device_type=x.device.type, enabled=False):
            q = apply_rotary(q, cos.to(q.dtype), sin.to(q.dtype))
            k = apply_rotary(k, cos.to(k.dtype), sin.to(k.dtype))
        x = softcap_attention(q, k, v, self.softcap).reshape(B, L, -1)
        x = x_skip + gate_msa * F.dropout(self.attn_out(x), p=self.dropout, training=self.training)
        x = x + gate_mlp * F.dropout(self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)), p=self.dropout,
                                     training=self.training)
        return x


class EmbeddingLayer(nn.Module):
    def __init__(self, dim, vocab_dim):
        super().__init__()
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        torch.nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x):
        if x.ndim == 2:
            return self.embedding[x]
        return torch.einsum("blv,ve->ble", x.float(), self.embedding.float()).to(x.dtype)


class DDiTFinalLayer(nn.Module):
    def __init__(self, hidden_size, out_channels, cond_dim):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()
        self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
        self.adaLN_modulation.weight.data.zero_()
        self.adaLN_modulation.bias.data.zero_()

    def forward(self, x, c):
        x = self.norm_final(x)
        mod = self.adaLN_modulation(c)
        if mod.ndim == 2:
            mod = mod[:, None]
        shift, scale = mod.chunk(2, dim=-1)
        return self.linear(modulate(x, shift, scale))


class DiTFMLMPlus(nn.Module):
    """Their DIT_FMLM_PLUS with model=mini (hidden 512, 8 blocks, 8 heads, cond_dim 128, dropout 0.1, softcap 50),
    algo double_temb=True (sigma_map_prime), parameterization mean, time_conditioning True, no causal attention,
    no position embedding (rotary only), no label embedding, no learnable loss weighting."""

    def __init__(self, vocab_size, seq_len=128, dim=512, depth=8, heads=8, cond_dim=128, dropout=0.1, softcap=50.0,
                 logit_cap=30.0, amp=True):
        super().__init__()
        self.vocab_size, self.seq_len, self.dim, self.heads = vocab_size, seq_len, dim, heads
        self.logit_cap, self.amp = logit_cap, amp
        self.vocab_embed = EmbeddingLayer(dim, vocab_size)
        self.sigma_map = TimestepEmbedder(cond_dim)
        self.sigma_map_prime = TimestepEmbedder(cond_dim)
        self.rotary_emb = Rotary(dim // heads)
        self.blocks = nn.ModuleList(DDiTBlock(dim, heads, cond_dim, dropout=dropout, softcap=softcap)
                                    for _ in range(depth))
        self.output_layer = DDiTFinalLayer(dim, vocab_size, cond_dim)

    def backbone(self, x, sigma, sigma_prime):
        """Their DIT_FMLM_PLUS.forward: logits [B, L, V] in the autocast dtype (bf16 when amp)."""
        with torch.autocast(device_type=x.device.type, enabled=False):      # their autocast(float32) region
            h = self.vocab_embed(x)
            if sigma.ndim == 2:
                B, L = sigma.shape
                t_emb = self.sigma_map(sigma.reshape(B * L)).reshape(B, L, -1)
            else:
                t_emb = self.sigma_map(sigma)
            if sigma_prime is not None:
                if sigma_prime.ndim == 2:
                    B, L = sigma_prime.shape
                    t_emb = t_emb + self.sigma_map_prime(sigma_prime.reshape(B * L)).reshape(B, L, -1)
                else:
                    t_emb = t_emb + self.sigma_map_prime(sigma_prime)
            c = F.silu(t_emb)
            cos, sin = self.rotary_emb(h.shape[1], h.device)
        with torch.autocast(device_type=h.device.type, dtype=torch.bfloat16, enabled=self.amp):
            for block in self.blocks:
                h = block(h, cos, sin, c)
            return self.output_layer(h, c)

    def forward(self, x, sigma, sigma_prime=None):
        """Their FMLMPlus.forward: per-token sigma passed unchanged, then `_process_model_output` (cap 30, log_softmax)."""
        out = self.backbone(x, sigma, sigma_prime)
        cap = self.logit_cap
        out = cap * torch.tanh(out / cap)
        return out.float().log_softmax(dim=-1)


def build_model(mcfg, vocab_size, seq_len):
    return DiTFMLMPlus(vocab_size, seq_len, dim=mcfg["dim"], depth=mcfg["depth"], heads=mcfg["heads"],
                       cond_dim=mcfg["cond_dim"], dropout=mcfg["dropout"], softcap=mcfg["softcap"],
                       logit_cap=mcfg["logit_cap"])
