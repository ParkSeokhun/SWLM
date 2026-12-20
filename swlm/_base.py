"""Small numerical building blocks (ported from the ViT version of the method)."""
import torch


def lloyd1d(x, K, init, iters=30, nsamp=2_000_000):
    """Unweighted 1-D Lloyd-Max quantiser with K levels."""
    if x.numel() > nsamp:
        x = x[torch.randint(0, x.numel(), (nsamp,), device=x.device)]
    c = init.clone().float()
    for _ in range(iters):
        c, _ = c.sort()
        idx = torch.bucketize(x, (c[1:] + c[:-1]) / 2)
        s = torch.zeros(K, device=x.device).index_add_(0, idx, x)
        n = torch.zeros(K, device=x.device).index_add_(0, idx, torch.ones_like(x))
        c = torch.where(n > 0, s / n.clamp(min=1), c)
    return c.sort()[0]


def h12():
    """Hadamard matrix of order 12 (Paley construction I, q = 11)."""
    q = 11
    qr = {(i * i) % q for i in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in qr else -1)
    Qm = torch.tensor([[chi(j - i) for j in range(q)] for i in range(q)], dtype=torch.float64)
    S = torch.zeros(12, 12, dtype=torch.float64)
    S[0, 1:] = 1; S[1:, 0] = -1; S[1:, 1:] = Qm
    H = S + torch.eye(12, dtype=torch.float64)
    assert torch.allclose(H @ H.T, 12 * torch.eye(12, dtype=torch.float64))
    return H


def hinv(H, tries=4):
    """Upper Cholesky factor of H^-1; on failure (ill-conditioned H) add 10x more diagonal damping and retry."""
    for k in range(tries + 1):
        try:
            return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
        except torch._C._LinAlgError:
            if k == tries:
                raise
            H = H + 0.01 * 10 ** k * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], device=H.device)


class WeightQ:
    """Per-output-channel symmetric uniform weight quantiser; the clip ratio of every row is chosen by MSE
    over 100 log-spaced ratios in [10^-2.3, 1]."""

    def __init__(self, bits):
        self.bits = bits

    def _q(self, x, s, z):
        lo, hi = -(2 ** (self.bits - 1)), 2 ** (self.bits - 1) - 1
        return torch.clamp(torch.round(x / s), lo, hi) * s

    @torch.no_grad()
    def calibrate(self, W):
        W = W.detach().float()
        amax0 = torch.maximum(W.amin(1).abs(), W.amax(1).abs())
        best_err, best = None, None
        for r in [float(r) for r in torch.logspace(0, -2.3, 100)]:
            s = (amax0 * r / (2 ** (self.bits - 1) - 0.5)).clamp(min=1e-8)
            e = (self._q(W, s.view(-1, 1), 0) - W).pow(2).mean(1)
            if best_err is None:
                best_err, best = e, s
            else:
                m = e < best_err
                best_err, best = torch.where(m, e, best_err), torch.where(m, s, best)
        self.scale, self.zero = best, torch.zeros_like(best)
