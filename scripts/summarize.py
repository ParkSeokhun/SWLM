"""Paired comparison (by seed) of ours vs QuaRot.  usage: python scripts/summarize.py [results_dir]"""
import json, os, sys, glob, statistics as st
from scipy.stats import ttest_rel
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
R = [json.loads(l) for f in glob.glob(f'{d}/*.jsonl') if 'smoke' not in f for l in open(f)]
def get(model, method, w, a, kv, metric):
    out = {}
    for r in R:
        if (r['model'], r['method'], r['w'], r['a'], r.get('kv', 16)) == (model, method, w, a, kv) and r.get(metric) is not None:
            out.setdefault(r['seed'], r[metric])   # first run per seed
    return out
CMP = [  # (model, w, a, kv, baseline, ours)
    ('qwen3-8b', 4, 4, 16, 'quarot', 'quarot+acbw+ao'),
    ('qwen3-8b', 4, 3, 16, 'quarot', 'quarot+acbw+ao'),
    ('qwen3-8b', 4, 4, 4, 'quarot', 'quarot+acbw+ao+kvcb'),
    ('mistral-7b', 4, 4, 16, 'quarot', 'quarot+acbw+ao'),
    ('qwen2.5-7b', 4, 4, 16, 'quarot', 'quarot+acbw+ao'),
    ('qwen2.5-7b', 4, 4, 4, 'quarot+kvc', 'quarot+acbw+ao+kvc'),
]
for m, w, a, kv, b, o in CMP:
    print(f'\n{m} W{w}A{a}KV{kv}: {b}  vs  {o}')
    for met in ['ppl_wikitext2', 'ppl_c4', 'zs_avg']:
        B, O = get(m, b, w, a, kv, met), get(m, o, w, a, kv, met)
        s = sorted(set(B) & set(O))
        if not s: continue
        x, y = [B[i] for i in s], [O[i] for i in s]
        p = ttest_rel(y, x).pvalue if len(s) > 1 else float('nan')
        print(f'  {met:14s} n={len(s)}  {st.mean(x):8.3f} -> {st.mean(y):8.3f}  diff {st.mean(y)-st.mean(x):+.3f}  p={p:.3f}')
