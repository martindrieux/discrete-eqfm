# Autonomous field trained with one time per position (LM1B), 2026-12-14

## Setting
- Field: time-free denoiser $\hat D(x)$, $x \in \mathbb{R}^{L \times V}$ ($L = 128$, $V = 30522$), 12-layer DiT (width 768) of FLM.
  Autonomous ODE $dx/d\sigma = b(x) = \hat D(x) - x$, $\sigma = -\log(1 - t)$.
- Decoding-error clock of FLM/FMLM: $u = \tau(t)$, $\tau$ increasing $[0,1] \to [0,1]$ (`deqfm/reparam.py`). "Uniform in the FMLM parametrisation" = $u \sim \mathcal U[0,1]$, $t = \tau^{-1}(u)$.
- Interpolant per position: $I^l = (1 - t^l) x_0^l + t^l x_1^l$, $x_0 \sim \mathcal N(0, I)$, $x_1$ one-hot data.
- Loss: $\mathcal L = \mathbb E\, \frac1L \sum_l w^l\, \mathrm{CE}(x_1^l, \hat D^l(I))$, $w^l = 1$.

## Arms (each 20k steps from `F_field_timefree`, batch 128, lr 1e-4, warmup 1000, 2 seeds)
| Run | Law of the state times | Role |
|---|---|---|
| `L1_denoiser_control`, `_s1` (exist) | $u \sim \mathcal U[0,1]$ per sequence, $t^l = \tau^{-1}(u)$ for all $l$ | one-change baseline |
| `L10_denoiser_indep`, `_s1` (new) | $u^l \sim \mathcal U[0,1]$ i.i.d. per position, $t^l = \tau^{-1}(u^l)$ | the change (`loss.independent_times=true`) |
| `L1_denoiser_context`, `_s1` (exist) | shared $t$, then $t^l = 1$ w.p. $f$, $f \sim \mathcal U[0,1]$ | best field recipe so far (reference) |
| `F_field_timefree` (exists) | start point, no fine-tune | reference |

## Samplers (identical on every field: 1024 samples, same seed, GPT-2 Large perplexity + entropy)
Per position progress $u^l$, $K$ steps, $p = \hat D(x)$, $g^l = \max_v p^l_v$:
$u^l \leftarrow \min(1, u^l + \psi(g^l)/K)$, $t'^l = \tau^{-1}(u^l)$, $x^l \leftarrow x^l + \kappa^l (p^l - x^l)$, $\kappa^l = (t'^l - t^l)/(1 - t^l)$; one-hot at $u^l = 1$.
This is the exponential-Euler step of $dx^l/ds = \psi(g^l(x))\, \sigma'(u^l)\, b^l(x)$ with $\sigma(u) = -\log(1 - \tau^{-1}(u))$: the uniform sampler is $\psi = 1$, and the adaptive one is $\dot x = a(x)\, b(x)$ with $a^l = \psi(g^l)$ relative to the uniform decoding-clock speed.
- uniform: $\psi = 1$ ($K$ = 8, 32, 128, 1024) = Euler on the field on the decoding-clock grid
- speed: $\psi = 1 + \beta g$, $\beta \in \{1,2,4,8\}$; $1 + 16 g^2$; $0.75 + 4g$; $0.75 + 1024 g^{16}$ ($K$ = 8, 32, 128)
- commit: $\psi = 1 + \infty\cdot 1[g > h]$, $h \in \{0.3, 0.5, 0.7\}$ ($K$ = 8, 32, 128)
Comparison at matched entropy (interpolation in $\beta$ per seed, as tracker note B209).

## Files (branch `per-position-field`)
`jobs/tasks_l10.tsv`, `jobs/eval_l10.sh` (outputs `runs/<name>/l10_*.json`), `jobs/eval_l10.sbatch` (self-resubmitting, stops when done or after 20 submissions).
Launch: `TASKS=jobs/tasks_l10.tsv N=2 GPUS=1 HOURS=4 bash jobs/submit_pool.sh` and `sbatch jobs/eval_l10.sbatch`.

## Cost
Training 2 x 20k steps at ~2.9 it/s = ~4 GPU-h. Evaluation ~1.2 GPU-h per field x 7 = ~8 GPU-h. Total ~12-15 GPU-h, Babel preempt.
