"""Prefill optimization models: standard vs prefix-cached vs compressed prefill."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrefillMetrics:
    strategy: str
    total_tokens: int
    computed_tokens: int
    cached_tokens: int
    est_prefill_ms: float
    kv_cache_mb: float


def estimate_kv_mb(tokens: int, layers: int = 32, kv_heads: int = 8, head_dim: int = 128, bytes_per_elem: int = 2) -> float:
    """Estimate KV-cache memory (2 tensors: K and V) in MiB."""
    total_bytes = tokens * layers * kv_heads * head_dim * 2 * bytes_per_elem
    return round(total_bytes / (1024 * 1024), 3)


def benchmark_prefill(
    system_tokens: int,
    history_tokens: int,
    new_query_tokens: int,
    ms_per_token_compute: float = 0.45,
    compression_ratio: float = 0.5,
) -> list[PrefillMetrics]:
    """Compare TTFT (Time-To-First-Token) and KV-cache across prefill strategies."""
    total = system_tokens + history_tokens + new_query_tokens

    # 1. Baseline: recompute full prompt every turn
    baseline = PrefillMetrics(
        strategy="baseline_full_prefill",
        total_tokens=total,
        computed_tokens=total,
        cached_tokens=0,
        est_prefill_ms=round(total * ms_per_token_compute, 2),
        kv_cache_mb=estimate_kv_mb(total),
    )

    # 2. Prefix / Radix KV-cache reuse (system + prior turns already in cache)
    cached = system_tokens + history_tokens
    prefix_cached = PrefillMetrics(
        strategy="prefix_kv_cache_reuse",
        total_tokens=total,
        computed_tokens=new_query_tokens,
        cached_tokens=cached,
        est_prefill_ms=round(new_query_tokens * ms_per_token_compute, 2),
        kv_cache_mb=estimate_kv_mb(total),
    )

    # 3. Prefix cache + history token compression / pruning before prefill
    compressed_history = max(1, int(history_tokens * compression_ratio))
    comp_computed = compressed_history + new_query_tokens
    compressed = PrefillMetrics(
        strategy="prefix_plus_compressed_history",
        total_tokens=system_tokens + compressed_history + new_query_tokens,
        computed_tokens=comp_computed,
        cached_tokens=system_tokens,
        est_prefill_ms=round(comp_computed * ms_per_token_compute, 2),
        kv_cache_mb=estimate_kv_mb(system_tokens + compressed_history + new_query_tokens),
    )

    return [baseline, prefix_cached, compressed]
