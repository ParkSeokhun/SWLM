"""End-to-end helpers: method strings, calibration / evaluation data, quantisation, perplexity, zero-shot."""
import random

import torch

from . import quant

MODELS = {'qwen3-8b': 'Qwen/Qwen3-8B', 'qwen2.5-7b': 'Qwen/Qwen2.5-7B', 'mistral-7b': 'mistralai/Mistral-7B-v0.1'}
TASKS = ['arc_challenge', 'arc_easy', 'boolq', 'hellaswag', 'lambada_openai', 'openbookqa', 'piqa', 'winogrande']
BASES = ('fp', 'rtn', 'smoothquant', 'gptq', 'quarot', 'quarot_rtn')


def parse_method(m):
    """'base+opt+...' -> (base, cfg).  See README for the list of bases and options."""
    base, *opts = m.split('+')
    assert base in BASES, f'unknown base method {base!r}, choose from {BASES}'
    cfg = dict(rot=base in ('quarot', 'quarot_rtn'), gptq=base in ('gptq', 'quarot'), smooth=base == 'smoothquant',
               smooth_alpha=0.5, ao='ao' in opts,
               a_scale='std' if 'astd' in opts else 'minmax',                             # astd: per-token mean/std
               a_cb='wlloyd' if 'acbw' in opts else ('lloyd' if 'acb' in opts else None),  # activation codebook
               w_cb='wcb' in opts,                                                         # weight codebook
               kv_cb='wlloyd' if 'kvcb' in opts else None,                                 # K/V codebook
               kv_center='kvc' in opts)                                                    # key centering
    for o in opts:
        if o.startswith('acbg:'):          # stratified codebook with G strata, e.g. acbg:4
            cfg['a_cb'] = 'g' + o[5:]
        if o.startswith('sa:'):            # SmoothQuant alpha, e.g. sa:0.6
            cfg['smooth_alpha'] = float(o[3:])
    return base, cfg


def calib_data(tok, n=128, seqlen=2048, seed=0):
    """GPTQ/QuaRot protocol: n random seqlen-token windows of the WikiText-2 train split."""
    from datasets import load_dataset
    ids = tok('\n\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='train')['text']),
              return_tensors='pt').input_ids[0]
    rng = random.Random(seed)
    starts = [rng.randint(0, len(ids) - seqlen - 1) for _ in range(n)]
    return torch.stack([ids[s:s + seqlen] for s in starts])


def ppl_data(tok, name='wikitext2', seqlen=2048):
    """Non-overlapping seqlen windows of WikiText-2 test or C4 validation (GPTQ 'c4_new': 256 x seqlen tokens)."""
    from datasets import load_dataset
    if name == 'wikitext2':
        txt = '\n\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text'])
        ids = tok(txt, return_tensors='pt').input_ids[0]
    elif name == 'c4':
        d = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
                         split='validation')
        ids = tok(' '.join(d[:1100]['text']), return_tensors='pt').input_ids[0][:256 * seqlen]
    else:
        raise ValueError(name)
    n = len(ids) // seqlen
    return ids[:n * seqlen].view(n, seqlen)


@torch.no_grad()
def perplexity(model, data, bs=2):
    """Perplexity of a causal LM on a LongTensor [n, seqlen] of token windows."""
    dev = next(model.parameters()).device
    nll, cnt = 0., 0
    for i in range(0, len(data), bs):
        quant._HOOKS['check']()
        x = data[i:i + bs].to(dev)
        logits = model(x, use_cache=False).logits[:, :-1].float()
        nll += torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                                 reduction='sum').item()
        cnt += x[:, 1:].numel()
        del logits
    return float(torch.exp(torch.tensor(nll / cnt)))


def zeroshot(model, tok, tasks=TASKS, bs=16, limit=None):
    """lm-eval-harness zero-shot accuracies (in %), acc_norm added as '<task>_norm' where available."""
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=bs, max_length=2048)
    res = lm_eval.simple_evaluate(model=lm, tasks=list(tasks), num_fewshot=0, limit=limit, log_samples=False)['results']
    out = {}
    for t in tasks:
        r = res[t]
        out[t] = round(100 * r.get('acc,none', float('nan')), 2)
        if 'acc_norm,none' in r:
            out[t + '_norm'] = round(100 * r['acc_norm,none'], 2)
    return out


def quantize_model(model, tok, method='quarot+acbw+ao', w=4, a=4, kv=16, nsamples=128, seqlen=2048, seed=0,
                   calib=None, log=print):
    """Fake-quantise a HF decoder LLM in place (Qwen / Llama / Mistral layout) and return it.

    method : 'base+opt+...' string, e.g. 'quarot' (Hadamard + GPTQ baseline) or 'quarot+acbw+ao' (ours).
    w, a, kv : weight / activation / KV-cache bits (16 = keep BF16).
    calib : optional LongTensor [n, seqlen] of calibration tokens (default: WikiText-2 train windows).
    """
    base, cfg = parse_method(method)
    if base == 'fp':
        return model
    cfg.update(w=w, a=a, kv=kv, seed=seed)
    torch.manual_seed(seed)
    model.config.use_cache = False
    quant.wrap(model, cfg)
    if calib is None:
        calib = calib_data(tok, nsamples, seqlen, seed)
    calib = calib.to(next(model.parameters()).device)
    quant.calibrate(model, calib, cfg, log=log)
    return model
