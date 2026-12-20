# SW-LM: Lloyd-Max activation codebooks for W4A4 LLM quantization

Post-training quantization (PTQ) of large language models to 4-bit weights and 4-bit (or 3-bit) activations.
On top of a QuaRot-style pipeline (online randomized Hadamard rotation + GPTQ weights), SW-LM replaces the
uniform grid of the **per-token dynamic activation quantizer** with a **per-layer Lloyd-Max codebook** that is fitted
on calibration activations in normalized coordinates `u = (x - lo) / (hi - lo)`, with each element weighted by
`(hi - lo)^2` so the fit minimizes the exact activation MSE.
The codebook costs nothing at inference beyond a 16-entry lookup.

## Results

Paired comparison over calibration seeds (WikiText-2 / C4 perplexity, lower is better; mean zero-shot accuracy of
8 lm-eval tasks, higher is better). QuaRot is our re-implementation with the same GPTQ and activation quantizer.

| Model / setting | WikiText-2 | C4 | 0-shot avg |
|---|---|---|---|
| Qwen3-8B W4A4 (FP: 9.73 / 15.43 / 65.42) | 10.295 → **10.245** (p=.03) | 16.45 → **16.31** (p=.005) | 64.44 → 64.25 |
| Qwen3-8B W4A3 | 11.93 → **11.46** (p=.004) | 18.86 → **18.10** (p=.002) | 59.94 → 60.84 (p=.09) |
| Qwen3-8B W4A4KV4 (+K/V codebook) | 10.36 → **10.33** (p=.03) | 16.62 → **16.49** (p=.005) | 63.77 → 63.83 |
| Mistral-7B W4A4 (FP: 5.25 / 8.38 / 67.86) | 5.52 → **5.48** (p=.003) | 8.80 → **8.75** (p<.001) | 66.30 → 66.50 |
| Qwen2.5-7B W4A4 (FP: 6.85 / 11.89 / 66.23) | 7.317 → **7.255** (p=.001) | 12.64 → **12.55** (p=.02) | 64.65 → 64.75 |
| Qwen2.5-7B W4A4KV4 (both with key centering) | 7.375 → **7.313** (p=.007) | 12.70 → **12.62** (p=.004) | 64.58 → 64.37 |

Each cell is QuaRot → SW-LM; p-values from paired t-tests over seeds. RTN, SmoothQuant and GPTQ without rotation
collapse at W4A4 (perplexity in the thousands). All raw runs are in [`results/results.jsonl`](results/results.jsonl), and
the table above is printed by `python scripts/summarize.py` ([`results/summary.txt`](results/summary.txt)).

## Installation

```bash
git clone https://github.com/ParkSeokhun/SWLM.git
cd SWLM
pip install -e .            # core: torch, transformers, datasets
pip install -e ".[eval]"    # + lm-eval for zero-shot tasks
```

Tested with Python 3.10–3.13, PyTorch 2.8–2.11 and transformers 4.57–5.x on NVIDIA GPUs.

## Quick start

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import swlm

name = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()

# W4A4 with Hadamard rotation + act-order GPTQ + per-layer activation codebooks (= SW-LM)
swlm.quantize_model(model, tok, method="quarot+acbw+ao", w=4, a=4, nsamples=128, seqlen=2048, seed=0)

print(swlm.perplexity(model, swlm.ppl_data(tok, "wikitext2", 2048)))
print(swlm.zeroshot(model, tok, ["piqa", "arc_easy"]))       # requires lm-eval
```

The model is fake-quantized in place (weights are stored dequantized in BF16, activations are quantized on the fly),
which is the standard protocol for measuring accuracy.
See [`examples/quickstart.ipynb`](examples/quickstart.ipynb) for a complete run on Qwen3-0.6B (a few minutes on one GPU)
that also plots the fitted codebooks.

## Methods

`method` is a string `base+option+...`.

| base | meaning |
|---|---|
| `fp` | BF16 model |
| `rtn` | round-to-nearest weights |
| `smoothquant` | SmoothQuant (alpha = 0.5, change with `sa:0.6`) + RTN |
| `gptq` | GPTQ weights, no rotation |
| `quarot_rtn` | online randomized Hadamard on every linear input + RTN |
| `quarot` | Hadamard + GPTQ (QuaRot-style baseline) |

| option | meaning |
|---|---|
| `acbw` | **SW-LM** activation codebook (range²-weighted Lloyd-Max, per layer) |
| `ao` | act-order GPTQ |
| `kvcb` | Lloyd-Max codebook for the K/V cache (use with `kv=4`) |
| `kvc` | key centering: subtract the RoPE-rotated per-channel key mean before K quantization (fixes Qwen2.5 KV4) |
| `acb`, `astd`, `acbg:G`, `wcb` | ablations: unweighted codebook, per-token mean/std scaling, stratified codebooks, weight codebook |

The final SW-LM configuration is `quarot+acbw+ao` (and `+kvcb` for KV4).
Hadamard sizes supported: `d = 2^k`, or `d = m * 2^k` with `m` in {3, 7, 37} (orders 12, 28, 148).
This covers Qwen3, Qwen2.5-7B, Mistral-7B and Llama-3 (not Llama-2-7B, d_ff = 11008).

## Reproducing the paper experiments

```bash
# one run (appends a JSON line to results/results.jsonl)
python scripts/run_llm.py --model qwen3-8b --method quarot+acbw+ao --w 4 --a 4 --seed 0

# a job file, one run at a time on one GPU (restartable; finished jobs are recorded in <jobfile>.done)
python scripts/jobqueue.py jobs/main.jobs

# paired comparison table
python scripts/summarize.py
```

| file | contents |
|---|---|
| `jobs/main.jobs` | main table (Qwen3-8B W4A4, baselines and SW-LM, seeds 0–2) |
| `jobs/screen1.jobs`, `jobs/screen2.jobs` | perplexity screens (error decomposition, codebook variants, other models / bit widths, KV4) |
| `scripts/guard.py`, `scripts/watchdog.sh` | resource guard for shared servers (GPU temperature / memory, host RAM); adjust the thresholds at the top of the files, or pass `--no_guard` to `run_llm.py` |

Protocol: calibration with 128 random 2048-token windows of the WikiText-2 train split; perplexity with
sequence length 2048 on WikiText-2 test and C4 (GPTQ `c4_new` split, 256 × 2048 tokens); zero-shot with
lm-eval 0.4.13 on arc_challenge, arc_easy, boolq, hellaswag, lambada_openai, openbookqa, piqa, winogrande.
Lloyd-Max uses GPU `index_add`, which is not bit-wise deterministic, so repeated runs differ by about ±0.06 perplexity.
Compare methods over several seeds, not with single runs.

## Repository layout

```
swlm/
  quant.py      Hadamard rotation, activation quantizer + codebooks, GPTQ, KV-cache quantization, calibration
  pipeline.py   method strings, calibration / evaluation data, quantize_model, perplexity, zero-shot
scripts/        experiment runner, job queue, result summary, resource guard
jobs/           job files of the reported experiments
results/        raw results (jsonl) and the summary table
examples/       quickstart notebook
```

## Citation

Citation information will be added when the paper is available.
