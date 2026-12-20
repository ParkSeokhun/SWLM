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

- 🎯 **Exact objective**: for per-token quantization, the activation reconstruction error equals a Lloyd–Max objective in which each normalized value is weighted by the squared scale $`s_t^2`$ of its token (Proposition 3.1). SW-LM minimizes exactly this.
- 📉 **Never worse than uniform on the calibration data**: the weighted Lloyd iterations, started from the uniform grid, never increase the reconstruction error, so the returned codebook has no larger calibration error than the uniform grid (Proposition 3.2, assuming no clipping, $`r = 1`$).
- 🧮 **Same quantizer, new levels**: per-token scales and zero points are unchanged; the only extra memory is the $`L = 2^b`$ levels of each layer (16 at 4 bits). Current GPUs have no fast matmul for learned levels, so the paper reports accuracy only. The paper also proposes SW-LM-INT8 (levels on the 8-bit integer grid, found exactly by dynamic programming); it is not part of this repository.
- ✅ **Consistent gains**: on four LLMs (Qwen3-8B, Qwen3-14B, Mistral-7B, Qwen2.5-7B), SW-LM lowers the perplexity of QuaRot in every setting and keeps or improves its average zero-shot accuracy, with the largest gains at 3-bit activations.

## Why weighting matters

Per-token quantization maps each value of token $`x_t`$ to $`u_{tj} = (x_{tj} - z_t)/s_t \in [0,1]`$, with scale $`s_t = r(\max_j x_{tj} - \min_j x_{tj})`$
and zero point $`z_t = r \min_j x_{tj}`$, and rounds $`u_{tj}`$ to the nearest level. The error of a token in $`x`$-space is its error in $`u`$-space
times $`s_t^2`$. In most layers the token scales stay within a factor of about three of the median, but in the down projections of layers 6 and 16
of Qwen3-8B a few **massive-activation tokens** have scales more than 100 times the median and carry almost all of the error:

<p align="center"><img src="assets/token_scales.png" width="720" alt="(a) distribution of token scales, with massive tokens far to the right in layers 6 and 16; (b) in those layers a tiny fraction of tokens carries almost all of the error"></p>

An unweighted Lloyd–Max codebook fits the bulk of ordinary tokens and can be **worse than the uniform grid** in
those layers. Weighting every element by $`s_t^2`$ fixes this. The fitted levels differ most exactly where massive tokens
dominate (figures from Qwen3-8B, W4A3):

<p align="center"><img src="assets/codebooks.png" width="720" alt="Fitted codebooks for four layers: uniform grid, unweighted Lloyd-Max and SW-LM levels over the activation histogram"></p>

## Results

Main results of the paper (Table 1): QuaRot with the uniform grid → QuaRot with the SW-LM activation codebook.
Both use the same randomized Hadamard rotation and act-order GPTQ (4-bit weights); only the activation codebook differs.
WikiText-2 / C4 perplexity (lower is better) and average zero-shot accuracy (%) over eight lm-eval tasks (higher is better).
Numbers are the means reported in Table 1 (the paper also gives standard deviations); the better mean is in bold.

| Model / setting | WikiText-2 | C4 | 0-shot avg |
|---|---|---|---|
| Qwen3-8B W4A4 | 10.34 → **10.26** | 16.42 → **16.32** | 64.25 → 64.25 |
| Qwen3-8B W4A3 | 11.94 → **11.46** | 18.81 → **18.05** | 59.82 → **60.84** |
| Qwen3-8B W4A4KV4 | 10.39 → **10.33** | 16.66 → **16.49** | 63.54 → **63.83** |
| Mistral-7B W4A4 | 5.52 → **5.48** | 8.81 → **8.75** | 66.38 → **66.50** |
| Mistral-7B W4A3 | 6.22 → **6.14** | 9.69 → **9.55** | 63.53 → **64.48** |
| Qwen2.5-7B W4A4 | 7.32 → **7.25** | 12.64 → **12.55** | 64.63 → **64.75** |
| Qwen2.5-7B W4A3 | 8.39 → **8.18** | 14.29 → **13.93** | 62.00 → **62.09** |
| Qwen2.5-7B W4A4KV4 | 7.37 → **7.31** | 12.70 → **12.62** | 64.30 → **64.37** |
| Qwen3-14B W4A4 | 9.21 → **9.13** | 14.79 → **14.63** | 66.99 → **67.19** |
| Qwen3-14B W4A3 | 10.38 → **10.18** | 16.33 → **16.02** | 64.46 → **64.89** |

W4A4KV4 also quantizes the KV cache to 4 bits (Qwen3-8B: K/V with SW-LM codebooks; Qwen2.5-7B: key centering for both methods).
The BF16 Qwen3-8B model gives 9.73 / 15.43.

**Choice of the importance** (paper Table 3, Qwen3-8B W4A3; $`\mathcal{E}/\mathcal{E}_\text{unif}`$ = activation reconstruction error relative to the uniform grid, averaged over layers, held-out data):

| Lloyd–Max importance | $`\mathcal{E}/\mathcal{E}_\text{unif}`$ | WikiText-2 | C4 |
|---|---|---|---|
| Uniform grid (QuaRot) | 1.000 | 11.94 | 18.81 |
| Unweighted ($`\alpha_{tj}=1`$) | 0.904 | 12.31 | 18.92 |
| Diagonal Fisher | 0.873 | 12.28 | 18.94 |
| $`\alpha_{tj}=s_t^2`$ (**SW-LM**) | **0.866** | **11.46** | **18.05** |

The unweighted and Fisher codebooks lower $`\mathcal{E}`$ on average but make perplexity worse than the uniform grid; only SW-LM improves it.
The paper further reports SW-LM-INT8 (Table 2), SW-LM on top of SpinQuant, per-task zero-shot accuracy and A3/A4/A6 bit widths (appendix).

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

This is a toy illustration on synthetic activations (Gaussian rows with varying scales plus 1% massive tokens), not a result
from the paper: the unweighted codebook is worse than the uniform grid at 3 bits, while SW-LM has the lowest error.

**Quantize a real LLM** (one GPU):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import swlm

name = "Qwen/Qwen3-8B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()

# W4A4 with Hadamard rotation + act-order GPTQ + per-layer activation codebooks (= SW-LM)
swlm.quantize_model(model, tok, method="quarot+acbw+ao", w=4, a=4, nsamples=128, seqlen=2048)

print(swlm.perplexity(model, swlm.ppl_data(tok, "wikitext2", 2048)))
print(swlm.zeroshot(model, tok, ["piqa", "arc_easy"]))       # requires lm-eval
```

The model is fake-quantized in place (weights are stored dequantized in BF16, activations are quantized on the fly),
the usual way to measure the accuracy of a quantization method.
See [`examples/quickstart.ipynb`](examples/quickstart.ipynb) for a complete run on Qwen3-0.6B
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
| `acbw` | **SW-LM** activation codebook ($`s_t^2`$-weighted Lloyd–Max, per layer) |
| `ao` | act-order GPTQ |
| `kvcb` | SW-LM codebook for the K/V cache (use with `kv=4`) |
| `kvc` | key centering: subtract the RoPE-rotated per-channel key mean before K quantization (fixes Qwen2.5 KV4) |
| `acb` | unweighted Lloyd–Max activation codebook (the paper's "Unweighted" baseline) |
| `astd`, `acbg:G`, `wcb` | exploratory variants, not in the paper: per-token mean/std scaling, stratified codebooks, weight codebook |

In the paper's notation, QuaRot is `quarot+ao` and SW-LM is `quarot+acbw+ao`; for W4A4KV4 add `kv=4` and `+kvcb` (Qwen3-8B)
or `+kvc` to both methods (Qwen2.5-7B).
The Fisher-weighted codebook, SW-LM-INT8 and the SpinQuant combination of the paper are not implemented here.
Hadamard sizes supported: `d = 2^k`, or `d = m * 2^k` with `m` in {3, 7, 37} (orders 12, 28, 148).
This covers Qwen3-8B, Qwen2.5-7B and Mistral-7B, but not Qwen3-14B (needs orders 20 and 68) or Llama-2-7B (d_ff = 11008).
Llama-3 sizes are supported but were not evaluated in the paper.

## Repository layout

```
swlm/
  quant.py      Hadamard rotation, activation quantizer + codebooks, GPTQ, KV-cache quantization, calibration
  pipeline.py   method strings, calibration / evaluation data, quantize_model, perplexity, zero-shot
scripts/        command-line runner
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
