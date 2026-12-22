"""Analytical & toy model of Stanford's Next-Concept Modeling (NCM, arXiv:2610.14162).

NCM replaces left-to-right token-by-token decoding with:
1. Multiscale residual VQ-VAE tokenization (coarse-to-fine discrete concept levels).
2. Parallel transformer generation one hierarchy level at a time.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NCMTrace:
    paradigm: str
    sequence_len: int
    hierarchy_levels: int
    forward_steps: int
    tokens_per_step: float
    recovered_exact: bool


def simulate_ncm_coarse_to_fine(
    target_tokens: list[str],
    levels: int = 4,
) -> NCMTrace:
    """Simulate coarse-to-fine parallel decoding across `levels` hierarchy stages.

    Each level refines the entire sequence in parallel, so total sequential
    forward steps equal `levels` (independent of output length L).
    """
    n = len(target_tokens)
    if n == 0:
        return NCMTrace("ncm_coarse_to_fine", 0, levels, 0, 0.0, True)

    # Represent each level as an increasingly fine residual code refinement
    reconstructed = [""] * n
    for lvl in range(1, levels + 1):
        if lvl == levels:
            reconstructed = list(target_tokens)
        else:
            reconstructed = [f"L{lvl}:{t[:max(1, lvl)]}" for t in target_tokens]

    return NCMTrace(
        paradigm="ncm_coarse_to_fine",
        sequence_len=n,
        hierarchy_levels=levels,
        forward_steps=levels,
        tokens_per_step=round(n / max(1, levels), 2),
        recovered_exact=(reconstructed == target_tokens),
    )
