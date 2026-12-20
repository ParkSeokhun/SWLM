"""Fake-quant W/A PTQ for HF decoder LLMs (Qwen3 / Llama style), ported from the ViT version of the method.

Quantised: every linear in the decoder layers (q,k,v,o,gate,up,down): weight + input activation.
Kept in BF16: embeddings, lm_head, norms, attention (QK^T, softmax, AV) and the KV cache (W*A*KV16 setting).

Per linear, the online transform is  x -> x / s (SmoothQuant, optional) -> x R (randomised Hadamard, optional)
-> Q_a(.) (dynamic per-token, asymmetric, clip ratio by MSE; ACB = per-layer Lloyd-Max codebook in per-token
normalised coordinates) and the weight is Q_w((W * s) R) (per-output-channel symmetric, MSE clip; RTN or GPTQ).

Calibration is sequential (GPTQ style): layer by layer, and within a layer group by group
(qkv -> o -> gate/up -> down); each group sees the outputs of the already-quantised upstream model.
"""
import math, os, torch, torch.nn as nn, torch.nn.functional as F

from ._base import WeightQ, h12, hinv, lloyd1d

# Optional resource-guard hooks (see scripts/guard.py): check() is called inside long loops, status() is logged.
_HOOKS = {'check': lambda: None, 'status': lambda: ''}


def set_guard(check=None, status=None):
    """Install callbacks that are called during calibration (e.g. GPU temperature / memory checks)."""
    if check is not None:
        _HOOKS['check'] = check
    if status is not None:
        _HOOKS['status'] = status


# ---------------------------------------------------------------- rotation
def sylvester(n):
    H = torch.ones(1, 1, dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H


def paley2(q):
    """Hadamard matrix of order 2(q+1) from Paley construction II (q prime, q = 1 mod 4): symmetric conference
    matrix C of order q+1, then 0 -> [[1,-1],[-1,-1]] and +-1 -> +-[[1,1],[1,-1]]."""
    assert q % 4 == 1
    qr = {(i * i) % q for i in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in qr else -1)
    C = torch.zeros(q + 1, q + 1, dtype=torch.float64)
    C[0, 1:] = 1; C[1:, 0] = 1
    C[1:, 1:] = torch.tensor([[chi(j - i) for j in range(q)] for i in range(q)], dtype=torch.float64)
    A0 = torch.tensor([[1., -1.], [-1., -1.]], dtype=torch.float64)
    A1 = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64)
    H = torch.kron(C, A1) + torch.kron((C == 0).double(), A0)
    n = 2 * (q + 1)
    assert torch.allclose(H @ H.T, n * torch.eye(n, dtype=torch.float64)), q
    return H


SMALL_H = {3: (12, h12), 7: (28, lambda: paley2(13)), 37: (148, lambda: paley2(73))}  # odd part -> (order, H)


class Rot:
    """x -> x R with R = diag(sgn) (A kron B) / sqrt(d), applied as A^T X B on x viewed as an (a, b) matrix.
    d = 2^k (A, B Sylvester), or (odd part 3 / 7 / 37) A = H12 / H28 / H148 (Paley), B Sylvester."""

    def __init__(self, d, dev, seed):
        k = d & (-d)
        if d // k == 1:
            a = 2 ** (int(math.log2(d)) // 2)
            A = sylvester(a)
        elif d // k in SMALL_H and k % 4 == 0:
            a, f = SMALL_H[d // k]
            A = f()
        else:
            raise ValueError(f'no Hadamard for d={d}')
        self.a, self.b, self.d = a, d // a, d
        self.A = A.float().to(dev).T.contiguous()
        self.B = sylvester(self.b).float().to(dev)
        g = torch.Generator().manual_seed(seed)
        self.sgn = (torch.randint(0, 2, (d,), generator=g) * 2 - 1).float().to(dev)

    def __call__(self, x):
        sh, dt = x.shape, x.dtype
        y = (x.float() * self.sgn).reshape(-1, self.a, self.b)
        if self.a > 1:
            y = torch.matmul(self.A, y)
        y = torch.matmul(y, self.B) / math.sqrt(self.d)
        return y.reshape(sh).to(dt)

    def inv(self, x):
        """x -> x R^T"""
        sh, dt = x.shape, x.dtype
        y = x.float().reshape(-1, self.a, self.b)
        if self.a > 1:
            y = torch.matmul(self.A.T, y)
        y = torch.matmul(y, self.B.T) / math.sqrt(self.d)
        return (y.reshape(sh) * self.sgn).to(dt)


# ---------------------------------------------------------------- KV-cache quantisation
class KVState:
    """Per-attention-module KV quantisation state. K (after RoPE) and V are quantised per (token, head) over
    head_dim, asymmetric (QuaRot-style KV4), optionally after a Hadamard rotation of head_dim that is also applied
    to Q (scores invariant) and undone on the attention output."""

    def __init__(self, bits, head_dim, rot, cb, dev, seed):
        self.on, self.capture = False, None
        self.m, self.pe, self.msum = None, None, None  # key centering: pre-RoPE channel mean, (cos, sin), accumulator
        self.rot = Rot(head_dim, dev, seed) if rot else None
        self.kq, self.vq = ActQ(bits, 'minmax', cb), ActQ(bits, 'minmax', cb)


def _rope(m, cos, sin):
    """Apply RoPE to a fixed per-(kv head, channel) vector m [Hkv, hd] at every position: -> [B, Hkv, T, hd]."""
    m = m[None, :, None, :]
    cos, sin = cos.unsqueeze(1).float(), sin.unsqueeze(1).float()
    h = m.shape[-1] // 2
    return m * cos + torch.cat((-m[..., h:], m[..., :h]), -1) * sin


def kvq_attention(module, query, key, value, attention_mask, **kw):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    st = getattr(module, 'kvstate', None)
    if st is not None and (st.on or st.capture is not None):
        c = None
        if st.m is not None:  # key centering: predictable component R_p m of the key at position p
            c = _rope(st.m, *st.pe).to(key.dtype)
        if st.rot is not None:
            query, key, value = st.rot(query), st.rot(key), st.rot(value)
            c = st.rot(c) if c is not None else None
        if st.capture is not None:
            kc = key - c if c is not None else key
            for t, buf in ((kc, st.capture[0]), (value, st.capture[1])):
                r = t.reshape(-1, t.shape[-1])
                buf.append(r[torch.randint(0, r.shape[0], (min(r.shape[0], 32768),), device=r.device)].float())
        else:
            only = os.environ.get('KVQ_ONLY')  # diagnostics: quantise only 'k' or only 'v'
            if only != 'v':
                key = st.kq(key - c) + c if c is not None else st.kq(key)
            if only != 'k':
                value = st.vq(value)
        out, w = sdpa_attention_forward(module, query, key, value, attention_mask, **kw)
        if st.rot is not None:
            out = st.rot.inv(out)
        return out, w
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kw)


def register_kvq():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    AttentionInterface.register('kvq', kvq_attention)
    AttentionMaskInterface.register('kvq', sdpa_mask)


# ---------------------------------------------------------------- activation quantiser
@torch.no_grad()
def wlloyd(x, w, init, iters=40, nsamp=4_000_000, gen=None):
    """Weighted 1-D Lloyd-Max: minimises sum_i w_i (x_i - Q(x_i))^2 over K levels."""
    if x.numel() > nsamp:
        sel = torch.randint(0, x.numel(), (nsamp,), device=x.device, generator=gen)
        x, w = x[sel], w[sel]
    c, K = init.clone().float(), init.numel()
    for _ in range(iters):
        c = c.sort()[0]
        idx = torch.bucketize(x, (c[1:] + c[:-1]) / 2)
        s = torch.zeros(K, device=x.device).index_add_(0, idx, x * w)
        n = torch.zeros(K, device=x.device).index_add_(0, idx, w)
        c = torch.where(n > 0, s / n.clamp(min=1e-30), c)
    return c.sort()[0]


class ActQ:
    """Dynamic per-token activation quantiser.
    scale='minmax': asymmetric, range = r * [min, max] per token (r = static clip ratio by MSE).
        cb='lloyd'  : ACB of the ViT paper - Lloyd-Max levels in u = (x - lo)/(hi - lo), unweighted.
        cb='wlloyd' : same, but each element weighted by (hi - lo)^2 so the fit minimises the x-space MSE.
    scale='std': z = (x - mean) / std per token (location-scale standardisation; std is a far more efficient
        scale estimate than the sample range, which is an extreme-value statistic).
        cb=None: uniform levels r * linspace(-1, 1, K) (r in std units, by MSE);
        cb='wlloyd': Lloyd-Max levels for the pooled standardised distribution, weights std^2 (exact x-MSE)."""
    GRID = [1 - 0.02 * i for i in range(40)]
    ZGRID = [1.0 + 0.125 * i for i in range(48)]  # clip in std units: 1 .. 6.9

    def __init__(self, bits, scale='minmax', cb=None):
        self.bits, self.scale, self.cbmode = bits, scale, cb
        self.ratio, self.cb = 1.0, None

    def _stats(self, x):
        mu = x.mean(-1, keepdim=True)
        return mu, x.std(-1, keepdim=True).clamp(min=1e-8)

    def __call__(self, x, r=None):
        if self.bits >= 16:
            return x
        r = self.ratio if r is None else r
        dt, x = x.dtype, x.float()
        K = 2 ** self.bits
        if self.scale == 'std':
            mu, sd = self._stats(x)
            lv = self.cb if (self.cb is not None and r == self.ratio) else torch.linspace(-r, r, K, device=x.device)
            z = (x - mu) / sd
            return (mu + lv[torch.bucketize(z, (lv[1:] + lv[:-1]) / 2)] * sd).to(dt)
        lo, hi = x.amin(-1, keepdim=True) * r, x.amax(-1, keepdim=True) * r
        if self.cb is not None:
            rng = (hi - lo).clamp(min=1e-8)
            u = ((x - lo) / rng).clamp_(0, 1)
            return (lo + self.cb[torch.bucketize(u, self.mid)] * rng).to(dt)
        n = K - 1
        s = ((hi - lo) / n).clamp(min=1e-8); z = torch.round(-lo / s)
        return ((torch.clamp(torch.round(x / s) + z, 0, n) - z) * s).to(dt)

    def _search(self, X):
        grid = self.ZGRID if self.scale == 'std' else self.GRID
        errs = [((self(X, r) - X).pow(2).mean().item(), r) for r in grid]
        self.ratio = min(errs)[1]

    @torch.no_grad()
    def fit(self, X):
        """X: [N, C] float32 calibration rows (already smoothed/rotated)."""
        if self.bits >= 16:
            return
        K = 2 ** self.bits
        self._search(X)
        if self.scale == 'std':
            if self.cbmode:
                mu, sd = self._stats(X)
                z = ((X - mu) / sd).flatten()
                w = (sd ** 2).expand_as(X).flatten()
                self.cb = wlloyd(z, w, torch.linspace(-self.ratio, self.ratio, K, device=X.device))
            return
        if self.cbmode:
            for _ in range(2):
                lo, hi = X.amin(-1, keepdim=True) * self.ratio, X.amax(-1, keepdim=True) * self.ratio
                rng = (hi - lo).clamp(min=1e-8)
                u = ((X - lo) / rng).clamp(0, 1).flatten()
                init = torch.linspace(0, 1, K, device=u.device)
                if self.cbmode == 'wlloyd':
                    self.cb = wlloyd(u, (rng ** 2).expand_as(X).flatten(), init)
                else:
                    self.cb = lloyd1d(u, K, init=init)
                self.mid = (self.cb[1:] + self.cb[:-1]) / 2
                self._search(X)


class StratQ:
    """Stratified Lloyd-Max (acbg:G): tokens are split into G strata by the shape statistic t = (max - min) / std
    (cheap, per token; large t = peaky/heavy-tailed token, small t = bulk/bimodal token). Each stratum has its own
    clip ratio and range^2-weighted Lloyd-Max codebook in u = (x - lo)/(hi - lo) coordinates, i.e. the conditional
    MSE-optimal quantiser given the stratum. Stratum boundaries = calibration quantiles of t."""

    def __init__(self, bits, G):
        self.bits, self.G = bits, G
        self.sub = [ActQ(bits, 'minmax', 'wlloyd') for _ in range(G)]

    @staticmethod
    def _t(x):
        return (x.amax(-1) - x.amin(-1)) / x.std(-1).clamp(min=1e-8)

    @torch.no_grad()
    def fit(self, X):
        if self.bits >= 16:
            return
        t = self._t(X)
        self.bounds = torch.quantile(t, torch.linspace(0, 1, self.G + 1, device=X.device)[1:-1])
        g = torch.bucketize(t, self.bounds)
        for k, q in enumerate(self.sub):
            q.fit(X[g == k])
        K = 2 ** self.bits
        self.ratios = torch.tensor([q.ratio for q in self.sub], device=X.device)
        self.cbs = torch.stack([q.cb for q in self.sub])                                  # [G, K]
        self.allmid = torch.cat([q.mid + 2 * k for k, q in enumerate(self.sub)])          # shifted, sorted
        self.K = K

    def __call__(self, x):
        if self.bits >= 16:
            return x
        dt, x = x.dtype, x.float()
        g = torch.bucketize(self._t(x), self.bounds)[..., None]                          # [..., 1]
        r = self.ratios[g]
        lo, hi = x.amin(-1, keepdim=True) * r, x.amax(-1, keepdim=True) * r
        rng = (hi - lo).clamp(min=1e-8)
        u = ((x - lo) / rng).clamp_(0, 1) + 2 * g
        idx = torch.bucketize(u, self.allmid) + g                                         # (K-1) mids per stratum -> +g
        return (lo + self.cbs.flatten()[idx] * rng).to(dt)


class WCodebookQ:
    """Per-output-channel weight quantiser with a fitted non-uniform codebook (drop-in for UniformQ in GPTQ):
    row scale s = std of the row, levels = weighted Lloyd-Max on W/s (weights s^2 -> exact weight-space MSE),
    initialised from the MSE-best uniform clip."""

    def __init__(self, bits):
        self.bits = bits

    @torch.no_grad()
    def calibrate(self, W):
        K = 2 ** self.bits
        self.scale = W.std(1).clamp(min=1e-8)
        self.zero = torch.zeros_like(self.scale)
        Z = W / self.scale[:, None]
        best = None
        for r in [1.0 + 0.125 * i for i in range(40)]:
            lv = torch.linspace(-r, r, K, device=W.device)
            e = ((lv[torch.bucketize(Z, (lv[1:] + lv[:-1]) / 2)] - Z).pow(2) * self.scale[:, None] ** 2).mean().item()
            if best is None or e < best[0]:
                best = (e, lv)
        self.lv = wlloyd(Z.flatten(), (self.scale[:, None] ** 2).expand_as(Z).flatten(), best[1])
        self.mid = (self.lv[1:] + self.lv[:-1]) / 2

    def _q(self, w, s, z):
        return self.lv[torch.bucketize(w / s, self.mid)] * s


# ---------------------------------------------------------------- linear
class QLin(nn.Module):
    def __init__(self, lin: nn.Linear, wbits, abits, rot=None, a_scale='minmax', a_cb=None, w_cb=False):
        super().__init__()
        self.weight, self.bias = lin.weight, lin.bias
        self.in_features, self.out_features = lin.in_features, lin.out_features
        self.wbits, self.rot, self.smooth, self.w_cb = wbits, rot, None, w_cb
        self.aq = StratQ(abits, int(a_cb[1:])) if (a_cb or '').startswith('g') else ActQ(abits, a_scale, a_cb)
        self.quant = False      # False: original BF16 linear; True: quantised path
        self.hook = None        # callable(self, x) for calibration capture

    def transform(self, x):
        if self.smooth is not None:
            x = x / self.smooth.to(x.dtype)
        if self.rot is not None:
            x = self.rot(x)
        return x

    def forward(self, x):
        if self.hook is not None:
            self.hook(self, x)
        if not self.quant:
            return F.linear(x, self.weight, self.bias)
        return F.linear(self.aq(self.transform(x)), self.wq, self.bias)

    @torch.no_grad()
    def finalize(self, H=None, gptq=False, actorder=False):
        """Quantise the (smoothed, rotated) weight; H = E[x_q x_q^T] of the quantised inputs (needed for GPTQ)."""
        W = self.weight.float()
        if self.smooth is not None:
            W = W * self.smooth[None, :]
        if self.rot is not None:
            W = self.rot(W)
        if self.wbits < 16:
            wq = WCodebookQ(self.wbits) if self.w_cb else WeightQ(self.wbits)
            wq.calibrate(W)
            W = gptq_h(W, H, wq, actorder) if gptq else wq._q(W, wq.scale.view(-1, 1), wq.zero.view(-1, 1))
        self.wq = W.to(self.weight.dtype)
        del self.weight
        self.quant = True


@torch.no_grad()
def gptq_h(W, H, wq, actorder=False, blocksize=128, percdamp=0.01):
    """GPTQ from a precomputed second-moment matrix H."""
    W, H = W.clone(), H.clone()
    n_in = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1; W[:, dead] = 0
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(n_in, device=W.device)
    perm = None
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
    Hinv = hinv(H)
    s, z = wq.scale.view(-1, 1), wq.zero.view(-1, 1)
    Q = torch.zeros_like(W)
    for i1 in range(0, n_in, blocksize):
        i2 = min(i1 + blocksize, n_in)
        W1, Hinv1 = W[:, i1:i2].clone(), Hinv[i1:i2, i1:i2]
        Q1, Err1 = torch.zeros_like(W1), torch.zeros_like(W1)
        for i in range(i2 - i1):
            w, d = W1[:, i:i + 1], Hinv1[i, i]
            q = wq._q(w, s, z)
            Q1[:, i:i + 1] = q
            err = (w - q) / d
            W1[:, i:] -= err @ Hinv1[i:i + 1, i:]
            Err1[:, i:i + 1] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    if perm is not None:
        Q = Q[:, torch.argsort(perm)]
    return Q


# ---------------------------------------------------------------- model wrapping / calibration
GROUPS = [('self_attn', ['q_proj', 'k_proj', 'v_proj']), ('self_attn', ['o_proj']),
          ('mlp', ['gate_proj', 'up_proj']), ('mlp', ['down_proj'])]


def wrap(model, cfg):
    dev = next(model.parameters()).device
    for li, layer in enumerate(model.model.layers):
        for parent, names in GROUPS:
            p = getattr(layer, parent)
            for j, n in enumerate(names):
                lin = getattr(p, n)
                rot = Rot(lin.in_features, dev, seed=1000 * li + 10 * GROUPS.index((parent, names)) + j) if cfg['rot'] else None
                setattr(p, n, QLin(lin, cfg['w'], cfg['a'], rot, cfg['a_scale'], cfg['a_cb'], cfg['w_cb']))
        if cfg.get('kv', 16) < 16:
            hd = layer.self_attn.head_dim
            kvcb = cfg.get('kv_cb')
            st = layer.self_attn.kvstate = KVState(cfg['kv'], hd, cfg['rot'], kvcb, dev, seed=777 + li)
            if cfg.get('kv_center'):
                attn = layer.self_attn
                attn.register_forward_pre_hook(
                    lambda mod, args, kwargs: setattr(mod.kvstate, 'pe', kwargs.get('position_embeddings', args[1] if len(args) > 1 else None)),
                    with_kwargs=True)
                src = attn.k_norm if hasattr(attn, 'k_norm') else attn.k_proj  # pre-RoPE key (after Qwen3 k_norm)

                def kacc(mod, inp, out, st=st, hd=hd):
                    if st.msum is not None:
                        o = out.detach().float().reshape(-1, out.shape[-1] if out.shape[-1] != hd else out.shape[-2] * hd)
                        o = o.reshape(o.shape[0], -1, hd)
                        st.msum[0] += o.sum(0); st.msum[1] += o.shape[0]
                src.register_forward_hook(kacc)
    if cfg.get('kv', 16) < 16:
        register_kvq()
        model.set_attn_implementation('kvq')
    return model


@torch.no_grad()
def calibrate(model, calib, cfg, bs=8, n_fit_seq=16, fit_tok_per_seq=512, log=print):
    """calib: LongTensor [n, seqlen] on GPU. Quantises every wrapped linear in place."""
    layers = model.model.layers
    store = {}

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__(); self.m = m

        def __getattr__(self, name):  # expose attributes of the wrapped layer (e.g. attention_type)
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self._modules['m'], name)

        def forward(self, x, **kw):
            store.setdefault('x', []).append(x); store['kw'] = kw
            raise ValueError

    layers[0] = Catcher(layers[0])
    for i in range(0, len(calib), bs):
        try:
            model(calib[i:i + bs], use_cache=False)
        except ValueError:
            pass
    layers[0] = layers[0].m
    inps, kw = torch.cat(store['x']), store['kw']
    kw = {k: v for k, v in kw.items() if k not in ('past_key_values', 'past_key_value', 'use_cache')}
    del store
    g = torch.Generator(device=inps.device).manual_seed(cfg['seed'])

    def run(layer, x, upto=None):
        out = []
        for i in range(0, len(x) if upto is None else min(upto, len(x)), bs):
            _HOOKS['check']()
            y = layer(x[i:i + bs], **kw)
            out.append(y[0] if isinstance(y, tuple) else y)
        return torch.cat(out)

    need_h = cfg['gptq'] and cfg['w'] < 16
    for li, layer in enumerate(layers):
        for parent, names in GROUPS:
            mods = [getattr(getattr(layer, parent), n) for n in names]
            # pass 1: token sample for the activation quantiser (and SmoothQuant channel absmax)
            if cfg['a'] < 16 or cfg['smooth']:
                buf = {m: [] for m in mods}

                def cap(m, x):
                    x = x.reshape(-1, x.shape[-1])
                    idx = torch.randint(0, x.shape[0], (fit_tok_per_seq * (x.shape[0] // kw_seqlen),), device=x.device, generator=g)
                    buf[m].append(x[idx].float())
                kw_seqlen = calib.shape[1]
                for m in mods:
                    m.hook = cap
                run(layer, inps, upto=n_fit_seq)
                for m in mods:
                    m.hook = None
                    X = torch.cat(buf[m]); buf[m] = None
                    if cfg['smooth']:
                        a = cfg['smooth_alpha']
                        xmax = X.abs().amax(0).clamp(min=1e-5)
                        wmax = m.weight.float().abs().amax(0).clamp(min=1e-5)
                        m.smooth = (xmax.pow(a) / wmax.pow(1 - a)).clamp(min=1e-5)
                    m.aq.fit(m.transform(X))
                    del X
            # pass 2: Hessian of the quantised (transformed) inputs, over all calibration tokens
            Hs = {}
            if need_h:
                for m in mods:
                    Hs[m] = [torch.zeros(m.in_features, m.in_features, device=inps.device), 0]

                def acc(m, x):
                    t = m.aq(m.transform(x)).reshape(-1, x.shape[-1]).float()
                    Hs[m][0].addmm_(t.T, t); Hs[m][1] += t.shape[0]
                for m in mods:
                    m.hook = acc
                run(layer, inps)
                for m in mods:
                    m.hook = None
            for m in mods:
                H = Hs[m][0] / Hs[m][1] if need_h else None
                m.finalize(H, gptq=cfg['gptq'], actorder=cfg['ao'])
            del Hs
            st = getattr(layer.self_attn, 'kvstate', None)
            if st is not None and names[0] == 'q_proj':  # fit KV quantisers once q/k/v are quantised, before o_proj
                if cfg.get('kv_center'):  # estimate the pre-RoPE key channel mean first
                    st.msum = [0., 0]
                    run(layer, inps, upto=n_fit_seq)
                    st.m, st.msum = st.msum[0] / st.msum[1], None
                st.capture = ([], [])
                run(layer, inps, upto=n_fit_seq)
                K, V = torch.cat(st.capture[0]), torch.cat(st.capture[1])
                st.capture = None
                st.kq.fit(K); st.vq.fit(V); st.on = True
                del K, V
        inps = run(layer, inps)  # fully quantised layer -> inputs of the next layer
        if li % 4 == 0 or li == len(layers) - 1:
            log(f'  layer {li + 1}/{len(layers)} done | {_HOOKS["status"]()}')
    torch.cuda.empty_cache()
