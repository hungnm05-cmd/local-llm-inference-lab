"""Unit tests for local-llm-inference-lab."""

import unittest

from inference_lab.diffusion_llm import simulate_autoregressive, simulate_masked_diffusion
from inference_lab.kv_cache import KVEntry, evict_sink_plus_heavy_hitter, evict_sliding_window
from inference_lab.ncm import simulate_ncm_coarse_to_fine
from inference_lab.prefill import benchmark_prefill


class TestInferenceLab(unittest.TestCase):
    def test_prefix_cache_reduces_prefill_compute(self) -> None:
        results = benchmark_prefill(system_tokens=1000, history_tokens=2000, new_query_tokens=50)
        baseline, prefix, compressed = results
        self.assertEqual(baseline.computed_tokens, 3050)
        self.assertEqual(prefix.computed_tokens, 50)
        self.assertLess(prefix.est_prefill_ms, baseline.est_prefill_ms)
        self.assertLess(compressed.kv_cache_mb, baseline.kv_cache_mb)

    def test_diffusion_decodes_in_fewer_forward_steps_than_ar(self) -> None:
        tokens = [f"w{i}" for i in range(24)]
        ar = simulate_autoregressive(tokens)
        dllm = simulate_masked_diffusion(tokens, refinement_steps=4)
        self.assertTrue(ar.recovered_exact)
        self.assertTrue(dllm.recovered_exact)
        self.assertEqual(ar.forward_steps, 24)
        self.assertEqual(dllm.forward_steps, 4)
        self.assertGreater(dllm.tokens_per_step, ar.tokens_per_step)

    def test_ncm_coarse_to_fine_scales_with_levels_not_length(self) -> None:
        short = simulate_ncm_coarse_to_fine([f"t{i}" for i in range(16)], levels=4)
        long = simulate_ncm_coarse_to_fine([f"t{i}" for i in range(64)], levels=4)
        self.assertTrue(short.recovered_exact)
        self.assertTrue(long.recovered_exact)
        self.assertEqual(short.forward_steps, 4)
        self.assertEqual(long.forward_steps, 4)
        self.assertEqual(long.tokens_per_step, 16.0)

    def test_sink_heavy_hitter_retains_sinks_and_salient_tokens(self) -> None:
        entries = [
            KVEntry(pos=i, token=f"t{i}", attention_score=(0.99 if i == 4 else 0.05))
            for i in range(12)
        ]
        sw = {e.pos for e in evict_sliding_window(entries, budget=6)}
        h2o = {e.pos for e in evict_sink_plus_heavy_hitter(entries, budget=6, sink_count=2, recent_count=3)}
        self.assertNotIn(0, sw)
        self.assertIn(0, h2o)
        self.assertIn(1, h2o)
        self.assertIn(4, h2o)
        self.assertEqual(len(h2o), 6)


if __name__ == "__main__":
    unittest.main()
