"""Toy Masked Diffusion LLM (dLLM) vs Autoregressive (AR) decoding comparison."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecodeTrace:
    paradigm: str
    sequence_len: int
    forward_steps: int
    tokens_per_step: float
    recovered_exact: bool


def simulate_autoregressive(target_tokens: list[str]) -> DecodeTrace:
    """Autoregressive decoding emits strictly 1 token per forward pass."""
    n = len(target_tokens)
    emitted: list[str] = []
    steps = 0
    for tok in target_tokens:
        steps += 1
        emitted.append(tok)
    return DecodeTrace(
        paradigm="autoregressive_ar",
        sequence_len=n,
        forward_steps=steps,
        tokens_per_step=round(n / max(1, steps), 2),
        recovered_exact=(emitted == target_tokens),
    )


def simulate_masked_diffusion(target_tokens: list[str], refinement_steps: int = 4) -> DecodeTrace:
    """Masked Diffusion LLM unmasks a batch of highest-confidence tokens in parallel per step."""
    n = len(target_tokens)
    state = ["[MASK]"] * n
    # Confidence schedule: positions closer to anchors resolve earlier in parallel batches
    order = sorted(range(n), key=lambda i: abs(i - (n - 1) / 2.0), reverse=True)
    batch_size = max(1, (n + refinement_steps - 1) // refinement_steps)

    steps = 0
    idx = 0
    while idx < n:
        steps += 1
        for pos in order[idx : idx + batch_size]:
            state[pos] = target_tokens[pos]
        idx += batch_size

    return DecodeTrace(
        paradigm="masked_diffusion_dllm",
        sequence_len=n,
        forward_steps=steps,
        tokens_per_step=round(n / max(1, steps), 2),
        recovered_exact=(state == target_tokens),
    )
