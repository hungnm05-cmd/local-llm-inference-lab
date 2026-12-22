# local-llm-inference-lab

> **Reproducible micro-benchmarks, analytical models, and engineering explainers for local LLM inference optimization.**

Running LLMs locally (on consumer GPUs / Apple Silicon) hits two distinct hardware bottlenecks:
- **Prefill phase (Compute-bound):** Processing long system prompts, RAG context, and chat history before emitting the first token (TTFT).
- **Decode phase (Memory-bandwidth-bound):** Reading the growing KV-cache on every sequential token step.

This repository models and tests key research directions for **faster, lower-memory local inference**:

### 1. Prefill Optimization & KV-Cache Reuse (`inference_lab/prefill.py`)
- **Prefix / Radix KV Caching:** Reuses already-computed K/V tensors for shared system prompts and prior turns, reducing prefill compute from $O(N_{\text{total}})$ to $O(N_{\text{new}})$.
- **Context / Memory Compression (NCM / Pruning):** Compresses historical turns before prefill to shrink both TTFT and peak KV-cache VRAM.

### 2. Masked Diffusion LLMs vs Autoregressive Decoding (`inference_lab/diffusion_llm.py`)
- **Autoregressive (AR):** Generates 1 token per forward pass ($L$ steps for $L$ tokens).
- **Masked Diffusion LLMs (dLLMs):** Iterative parallel denoising unmasks multiple high-confidence tokens per step ($T \ll L$ steps), trading compute-per-step for dramatically fewer sequential memory-bound steps.

### 3. KV-Cache Eviction Under Local VRAM Budgets (`inference_lab/kv_cache.py`)
- **Sliding Window:** Drops oldest tokens, often breaking attention sinks (`pos 0..1`).
- **Attention-Sink + Heavy-Hitter (H2O-style):** Preserves initial sink tokens, recent window, and high-salience heavy hitters within a strict memory cap.

## Quick Start

```bash
# Run all unit tests (Python 3.11+, zero external dependencies)
python3 -m unittest discover -s tests -v

# Run local inference comparison benchmarks
python3 benchmark.py
```

## Note on Methodology
The benchmarks here are **deterministic analytical & synthetic simulations** designed to run on any CPU in milliseconds so contributors can test algorithmic trade-offs before hooking up `llama.cpp` or `Ollama` backends. PRs adding live `llama.cpp` / `mlx-lm` / `vLLM` timing adapters are welcome!
