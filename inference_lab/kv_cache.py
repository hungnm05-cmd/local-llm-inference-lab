"""KV-cache eviction policies for constrained local VRAM/RAM budgets."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KVEntry:
    pos: int
    token: str
    attention_score: float


def evict_sliding_window(entries: list[KVEntry], budget: int) -> list[KVEntry]:
    """Keep only the most recent `budget` tokens (drops early system/sink tokens)."""
    if budget <= 0:
        return []
    return entries[-budget:]


def evict_sink_plus_heavy_hitter(
    entries: list[KVEntry],
    budget: int,
    sink_count: int = 2,
    recent_count: int = 4,
) -> list[KVEntry]:
    """Preserve attention-sink prefix tokens, recent window, and highest-attention heavy hitters."""
    if budget <= 0 or not entries:
        return []
    if len(entries) <= budget:
        return list(entries)

    sinks = entries[: min(sink_count, budget)]
    rem = budget - len(sinks)
    recent = entries[max(len(sinks), len(entries) - min(recent_count, rem)) :]
    selected_pos = {e.pos for e in sinks} | {e.pos for e in recent}

    middle = [e for e in entries if e.pos not in selected_pos]
    slots_left = budget - len(selected_pos)
    if slots_left > 0:
        heavy = sorted(middle, key=lambda e: e.attention_score, reverse=True)[:slots_left]
        selected_pos.update(e.pos for e in heavy)

    return [e for e in entries if e.pos in selected_pos]
