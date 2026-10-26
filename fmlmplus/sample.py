"""Samplers of FMLM+ (their algo.py: FMLMPlus.sample_refinement and FMLMPlus.sample_block_diffusion), unconditional.

The network is called as model(z, t_in, t_out) -> log D_{t_in, t_out}(z), per-token times [B, L]. With the linear clock
of the TinyStories recipe (skip_time_reparam=True) c(tau) = tau. Sampling runs in float32 states, as theirs
(self.dtype of a bf16-mixed Lightning module is float32). One difference: their log-probabilities at sampling time come
out of log_softmax in bf16 (no autocast outside training); here they are float32. Probabilities are exp(float) in both.
"""
import torch
import torch.nn.functional as F

from . import nb


@nb.core
@torch.no_grad()
def sample_refinement(model, B, L, V, rounds=4, flow_steps=8, threshold=0.999, top_k="uniform_budget",
                      fresh_noise=True, device="cuda", generator=None):
    """Posterior Refinement: each round predicts the clean sequence (one jump if flow_steps = 1, else flow_steps jumps on
    the grid k/N for the positions not committed), commits positions whose probability is >= threshold plus the
    uniform_budget (ceil(left / rounds_left) most confident), and renoises the rest. Returns token ids [B, L]."""
    p = float(threshold) if threshold >= 0 else float("inf")
    dtype = torch.float32
    y = torch.zeros((B, L), device=device, dtype=torch.long)
    clue_mask = torch.zeros((B, L), device=device, dtype=torch.bool)
    noise = torch.randn(B, L, V, device=device, dtype=dtype, generator=generator)
    x_state = torch.where(clue_mask.unsqueeze(-1), F.one_hot(y, V).to(dtype), noise)
    s = torch.zeros((B, L), device=device, dtype=dtype)
    t = torch.ones((B, L), device=device, dtype=dtype)
    full_pred = y.clone()
    for round_idx in range(rounds):
        was_unfrozen = (s < 0.5) & (~clue_mask)
        N = int(flow_steps)
        if N > 1:
            ones = torch.ones((B, L), device=device, dtype=dtype)
            clean_pos = ~was_unfrozen
            z = x_state
            for k in range(N):
                t_in = torch.where(clean_pos, ones, torch.full((B, L), k / N, device=device, dtype=dtype))
                t_out = torch.where(clean_pos, ones, torch.full((B, L), (k + 1) / N, device=device, dtype=dtype))
                c_in, c_out = t_in, t_out                       # linear clock
                D_st = model(z, t_in, t_out).float().exp()
                if (k + 1) / N >= 1.0 - 1e-7:
                    break
                denom = (1.0 - c_in).unsqueeze(-1) + 1e-8
                z_new = (1.0 - c_out).unsqueeze(-1) / denom * z + (c_out - c_in).unsqueeze(-1) / denom * D_st.to(dtype)
                z = torch.where(clean_pos.unsqueeze(-1), z, z_new)
        else:
            D_st = model(x_state, s, t).float().exp()
        pred = D_st.argmax(dim=-1)
        selected = D_st.gather(-1, pred.unsqueeze(-1)).squeeze(-1)
        locked = ~was_unfrozen
        pred = torch.where(locked, x_state.argmax(dim=-1), pred)
        full_pred = torch.where(clue_mask, y, pred)
        already_frozen = (~was_unfrozen) & (~clue_mask)
        new_commits = (selected >= p) & was_unfrozen
        if top_k == "uniform_budget":
            k_row = torch.ceil(was_unfrozen.sum(dim=1).float() / (rounds - round_idx)).long()
            order = selected.float().masked_fill(~was_unfrozen, float("-inf")).argsort(dim=1, descending=True)
            ranks = torch.empty_like(order)
            ranks.scatter_(1, order, torch.arange(L, device=device).unsqueeze(0).expand(B, L))
            new_commits = new_commits | ((ranks < k_row.unsqueeze(1)) & was_unfrozen)
        elif int(top_k) > 0:
            _, idx = selected.float().masked_fill(~was_unfrozen, float("-inf")).topk(min(int(top_k), L), dim=1)
            topk_mask = torch.zeros_like(new_commits).scatter_(1, idx, True)
            new_commits = new_commits | (topk_mask & was_unfrozen)
        accept = new_commits | already_frozen
        if round_idx == rounds - 1:
            break
        renoise = (~accept) & (~clue_mask)
        x_state = torch.where(accept.unsqueeze(-1), F.one_hot(pred, V).to(dtype), x_state)
        if fresh_noise:
            x_state = torch.where(renoise.unsqueeze(-1), torch.randn(x_state.shape, device=device, dtype=dtype,
                                                                     generator=generator), x_state)
        s = torch.where(accept, torch.ones_like(s), s)
        s = torch.where(renoise, torch.zeros_like(s), s)
    return full_pred


@nb.core
@torch.no_grad()
def sample_block_diffusion(model, B, L, V, block_length=128, steps_per_block=128, device="cuda", generator=None):
    """Their plain sampler: blocks of block_length positions, each integrated by steps_per_block jumps
    z <- (1 - c_out)/(1 - c_in) z + (c_out - c_in)/(1 - c_in) D_{t_in, t_out}(z); the last jump lands on the one-hot
    argmax. With one block of L positions this is the plain N-step flow-map sampler (N = steps_per_block)."""
    dtype = torch.float32
    num_blocks = -(-L // block_length)
    z = torch.randn((B, L, V), device=device, dtype=dtype, generator=generator)
    z_init = z.clone()
    for b in range(num_blocks):
        start, end = b * block_length, min((b + 1) * block_length, L)
        for step in range(steps_per_block):
            t_val_in, t_val_out = step / steps_per_block, (step + 1) / steps_per_block
            t_in = torch.ones(B, L, device=device, dtype=dtype)
            t_out = torch.ones(B, L, device=device, dtype=dtype)
            t_in[:, start:] = t_val_in
            t_out[:, start:] = t_val_out
            active = t_out > t_in
            if not active.any():
                continue
            c_in, c_out = t_in, t_out
            D = model(z, t_in, t_out).exp()
            if t_val_out >= 1.0 - 1e-7:
                z_new = D
            else:
                z_new = ((1.0 - c_out.unsqueeze(-1)) / (1.0 - c_in.unsqueeze(-1) + 1e-8) * z
                         + (c_out.unsqueeze(-1) - c_in.unsqueeze(-1)) / (1.0 - c_in.unsqueeze(-1) + 1e-8) * D)
            final_now = active & (t_out >= 1.0 - 1e-7)
            ode_now = active & ~final_now
            x1 = torch.zeros_like(z_new).scatter_(-1, z_new.argmax(dim=-1, keepdim=True), 1.0)
            z = torch.where(final_now.unsqueeze(-1), x1, torch.where(ode_now.unsqueeze(-1), z_new, z))
        if end < L:
            z[:, end:, :] = z_init[:, end:, :]
    return z.argmax(dim=-1)
