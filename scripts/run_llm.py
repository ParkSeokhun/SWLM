"""One experiment: load a model -> W/A/KV fake quantisation -> WikiText-2 / C4 perplexity -> lm-eval zero-shot.
Appends one JSON line to --out.

usage (from the repository root):
  python scripts/run_llm.py --model qwen3-8b --method quarot+acbw+ao --w 4 --a 4 --seed 0

Methods are 'base+opt+...' strings (all: per-token dynamic asymmetric activations, per-channel symmetric weights):
  fp           BF16 model
  rtn          round-to-nearest weights
  smoothquant  SmoothQuant (alpha=0.5) + RTN
  gptq         GPTQ weights, no rotation
  quarot_rtn   online randomised Hadamard on every linear input + RTN
  quarot       Hadamard + GPTQ (QuaRot-style baseline, our re-implementation)
  +acbw        ours: per-layer range^2-weighted Lloyd-Max activation codebook;  +ao  act-order GPTQ
  +kvcb        K/V codebook (with --kv 4);  +kvc  key centering
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # repository root (not needed after `pip install -e .`)
sys.path.insert(0, HERE)

p = argparse.ArgumentParser()
p.add_argument('--model', default='qwen3-8b', help='short name (qwen3-8b, qwen2.5-7b, mistral-7b) or a HF model id')
p.add_argument('--method', default='quarot')
p.add_argument('--w', type=int, default=4)
p.add_argument('--a', type=int, default=4)
p.add_argument('--kv', type=int, default=16, help='KV-cache bits (16 = BF16)')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--nsamples', type=int, default=128)
p.add_argument('--seqlen', type=int, default=2048)
p.add_argument('--tasks', default=None, help="comma-separated lm-eval tasks ('' = perplexity only)")
p.add_argument('--limit', type=int, default=None, help='lm-eval smoke tests only')
p.add_argument('--zs_bs', type=int, default=16)
p.add_argument('--tag', default='')
p.add_argument('--out', default=os.path.join(os.path.dirname(HERE), 'results', 'results.jsonl'))
p.add_argument('--no_guard', action='store_true', help='disable the GPU temperature / memory guard')
a = p.parse_args()

if not a.no_guard:
    import guard
    guard.setup()  # picks/waits for a safe GPU, caps the allocator (must run before CUDA init)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import swlm

if not a.no_guard:
    swlm.set_guard(guard.check, guard.status)
status = (lambda: guard.status()) if not a.no_guard else (lambda: '')


def main():
    tasks = swlm.TASKS if a.tasks is None else [t for t in a.tasks.split(',') if t]
    log = lambda s: print(f'[{time.strftime("%H:%M:%S")}] {s}', flush=True)
    t0 = time.time()
    name = swlm.MODELS.get(a.model, a.model)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map='cuda').eval()
    model.config.use_cache = False
    log(f'loaded {name} | {status()}')
    swlm.quantize_model(model, tok, a.method, a.w, a.a, a.kv, a.nsamples, a.seqlen, a.seed, log=log)
    t_cal = time.time() - t0
    log(f'calibrated in {t_cal / 60:.1f} min | {status()}')
    if not a.no_guard:
        model.register_forward_pre_hook(lambda m, i: guard.check())    # periodic checks during lm-eval too
    rec = dict(model=a.model, method=a.method, w=a.w, a=a.a, kv=a.kv, seed=a.seed, nsamples=a.nsamples, tag=a.tag)
    if a.method == 'fp':
        rec.update(w=16, a=16, kv=16)
    for ds in ['wikitext2', 'c4']:
        rec[f'ppl_{ds}'] = round(swlm.perplexity(model, swlm.ppl_data(tok, ds, a.seqlen)), 3)
        log(f'{ds} ppl {rec[f"ppl_{ds}"]} | {status()}')
    if tasks:
        zs = swlm.zeroshot(model, tok, tasks, a.zs_bs, a.limit)
        rec.update(zs)
        rec['zs_avg'] = round(sum(zs[t] for t in tasks) / len(tasks), 2)
        rec['zs_limit'] = a.limit
        log(f'zero-shot avg {rec["zs_avg"]} | {status()}')
    rec.update(min_calib=round(t_cal / 60, 1), min_total=round((time.time() - t0) / 60, 1),
               gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
    print(json.dumps(rec), flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'a') as f:
        f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    main()
