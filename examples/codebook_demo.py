"""CPU demo of the SW-LM activation codebook (no GPU, no LLM download; a few seconds).

    python examples/codebook_demo.py

Per-token dynamic quantisation maps every token x_t to u = (x - lo_t) / (hi_t - lo_t) in [0, 1] and rounds u to
K = 2^bits levels. The error in x-space of a token is (hi_t - lo_t)^2 times its error in u-space, so a few tokens
with a large range (massive activations) dominate the total error. SW-LM fits the levels by Lloyd-Max with each
element weighted by (hi_t - lo_t)^2, which minimises the exact activation MSE; the unweighted Lloyd-Max codebook
ignores this and can be worse than the uniform grid.

The demo builds synthetic rotated activations (Gaussian rows whose scales vary from token to token, plus 1% of
"massive" tokens), fits the three quantisers on calibration rows and reports the MSE on held-out rows.
The unweighted codebook fits the 99% ordinary tokens (at 3 bits it is worse than the uniform grid); SW-LM is best.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # not needed after `pip install -e .`
from swlm.quant import ActQ  # noqa: E402

torch.manual_seed(0)


def activations(n_tok, d=1024, massive=0.01):
    """Ordinary tokens: Gaussian rows with log-normal scales. Massive tokens (1%): one huge channel, which the
    Hadamard rotation spreads into +-a on every coordinate, so their normalised values sit near 0 and 1."""
    x = torch.randn(n_tok, d) * torch.exp(0.3 * torch.randn(n_tok, 1))
    big = torch.rand(n_tok) < massive
    signs = torch.randint(0, 2, (int(big.sum()), d)).float() * 2 - 1
    x[big] = 60.0 * signs + torch.randn(int(big.sum()), d)
    return x


X_cal, X_test = activations(2048), activations(2048)
print(f"{'quantiser':<34}{'4-bit MSE':>12}{'3-bit MSE':>12}")
for label, cb in [("uniform grid (QuaRot)", None), ("unweighted Lloyd-Max", "lloyd"), ("SW-LM (range^2-weighted)", "wlloyd")]:
    errs = []
    for bits in (4, 3):
        q = ActQ(bits, "minmax", cb)
        q.fit(X_cal)
        errs.append((q(X_test) - X_test).pow(2).mean().item())
    print(f"{label:<34}{errs[0]:>12.4f}{errs[1]:>12.4f}")
