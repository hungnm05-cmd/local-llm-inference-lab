"""Run local LLM inference optimization benchmarks and print a Markdown summary."""

from inference_lab.diffusion_llm import simulate_autoregressive, simulate_masked_diffusion
from inference_lab.kv_cache import KVEntry, evict_sink_plus_heavy_hitter, evict_sliding_window
from inference_lab.ncm import simulate_ncm_coarse_to_fine
from inference_lab.prefill import benchmark_prefill


def main() -> None:
    print("## 1. Prefill Latency & KV-Cache Benchmark (System=1500, History=2500, Query=64)")
    for m in benchmark_prefill(system_tokens=1500, history_tokens=2500, new_query_tokens=64):
        print(
            f"- **{m.strategy}**: computed={m.computed_tokens}/{m.total_tokens} tokens, "
            f"est_TTFT={m.est_prefill_ms} ms, KV={m.kv_cache_mb} MiB"
        )

    print("\n## 2. Autoregressive vs Masked Diffusion vs Stanford NCM (L=32 tokens)")
    tokens = [f"tok_{i}" for i in range(32)]
    ar = simulate_autoregressive(tokens)
    dllm = simulate_masked_diffusion(tokens, refinement_steps=6)
    ncm = simulate_ncm_coarse_to_fine(tokens, levels=4)
    print(f"- **AR**:   steps={ar.forward_steps}, tokens/step={ar.tokens_per_step}, exact={ar.recovered_exact}")
    print(f"- **dLLM**: steps={dllm.forward_steps}, tokens/step={dllm.tokens_per_step}, exact={dllm.recovered_exact}")
    print(f"- **NCM**:  steps={ncm.forward_steps}, tokens/step={ncm.tokens_per_step}, exact={ncm.recovered_exact}")

    print("\n## 3. KV-Cache Eviction Under Local Memory Budget (16 tokens -> budget=8)")
    entries = [KVEntry(pos=i, token=f"t{i}", attention_score=(0.95 if i in (0, 1, 5, 14) else 0.1)) for i in range(16)]
    sw = [e.pos for e in evict_sliding_window(entries, budget=8)]
    h2o = [e.pos for e in evict_sink_plus_heavy_hitter(entries, budget=8, sink_count=2, recent_count=4)]
    print(f"- **Sliding Window kept positions**:     {sw}")
    print(f"- **Sink + Heavy-Hitter kept positions**: {h2o}")


if __name__ == "__main__":
    main()
