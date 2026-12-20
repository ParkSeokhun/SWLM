<div align="center">

# SW-LM

**Scale-Weighted Lloyd–Max Activation Codebooks for Low-Bit LLM Quantization**

[Seokhun Park](https://parkseokhun.github.io)

[![arXiv](https://img.shields.io/badge/arXiv-2612.18502-b31b1b.svg)](https://arxiv.org/abs/2612.18502)
![Python](https://img.shields.io/badge/python-%E2%89%A53.10-3776ab.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.4-ee4c2c.svg)
![W4A4](https://img.shields.io/badge/quantization-W4A4%20%7C%20W4A3%20%7C%20KV4-2e8b57.svg)

<img src="assets/motivation.png" width="820" alt="(a) SW-LM levels versus the uniform grid on the normalized activations, (b) how often each level is used, (c) per-layer error relative to the uniform grid: the unweighted codebook is worse on layers 6 and 16, SW-LM is much better">

</div>

---

Post-training quantization (PTQ) of large language models to **4-bit weights and 4-bit (or 3-bit) activations**.
On top of a QuaRot-style pipeline (online randomized Hadamard rotation + GPTQ weights), SW-LM replaces the
uniform grid of the **per-token dynamic activation quantizer** with a **per-layer Lloyd–Max codebook**.

- 🎯 **Exact objective**: for per-token quantization, the activation error equals a Lloyd–Max objective in which each normalized value is weighted by the square of its token's scale. SW-LM minimizes exactly this.
- 📉 **Never worse than uniform**: SW-LM iterations started from the uniform grid never increase the reconstruction error (proved in the paper).
- 🧮 **Free at inference**: a 16-entry lookup per layer (the paper also gives SW-LM-INT8, with levels on an 8-bit integer grid for INT8 kernels).
- ✅ **Consistent gains**: lower perplexity than QuaRot on every model and bit width tested (Qwen3, Qwen2.5, Mistral), largest at 3-bit activations.

## Why weighting matters

Per-token quantization maps each token $`x_t`$ to $`u = (x - \text{lo}_t)/(\text{hi}_t - \text{lo}_t) \in [0,1]`$ and rounds $`u`$.
The error of a token in $`x`$-space is its error in $`u`$-space times $`s_t^2 = (\text{hi}_t - \text{lo}_t)^2`$. Token scales vary
over orders of magnitude, and in some layers a handful of **massive-activation tokens** carry almost all of the error:

<p align="center"><img src="assets/token_scales.png" width="720" alt="(a) distribution of token scales, with massive tokens far to the right in layers 6 and 16; (b) in those layers a tiny fraction of tokens carries almost all of the error"></p>

An unweighted Lloyd–Max codebook fits the bulk of ordinary tokens and can be **worse than the uniform grid** in
those layers. Weighting every element by $`s_t^2`$ fixes this. The fitted levels differ most exactly where massive tokens
dominate:

<p align="center"><img src="assets/codebooks.png" width="720" alt="Fitted codebooks for four layers: uniform grid, unweighted Lloyd-Max and SW-LM levels over the activation histogram"></p>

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

**No GPU?** See the idea in a few seconds on the CPU, with synthetic activations:

```bash
python examples/codebook_demo.py
```

```text
quantiser                            4-bit MSE   3-bit MSE
uniform grid (QuaRot)                   0.0460      0.4992
unweighted Lloyd-Max                    0.0363      1.2996
SW-LM (range^2-weighted)                0.0198      0.0667
```

With 1% massive tokens, the unweighted codebook is worse than the uniform grid at 3 bits, while SW-LM cuts the
error by about 2× (4-bit) and 7× (3-bit).

**Quantize a real LLM** (one GPU):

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
examples/       CPU codebook demo and quickstart notebook
assets/         figures used in this README
```

## Citation

```bibtex
@article{park2026swlm,
  title   = {Scale-Weighted {Lloyd--Max} Activation Codebooks for Low-Bit {LLM} Quantization},
  author  = {Park, Seokhun},
  journal = {arXiv preprint arXiv:2612.18502},
  year    = {2026}
}
```
