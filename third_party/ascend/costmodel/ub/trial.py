"""Tile-level scheduling evidence used to break ties in the TTIR time model."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TileWork:
    load_bytes: int
    store_bytes: int
    load_slots: int
    store_slots: int
    loop: bool
    calls: int
    reads: tuple[int, ...]
    writes: tuple[int, ...]
    # Difference in private producer -> consumer transfers after VF replay.
    edge_delta: tuple[tuple[int, int], ...] = ()

    def cycles(self, profile):
        """A static tile or loop initiation interval, not whole-kernel time."""
        width = profile["compute_units"]["vector"]["width_bytes"]
        start = profile["calibration"]["startup_latencies"]
        clock = profile["clock"]["cycles_per_us"]

        def dma(size, engine, startup):
            bandwidth = profile["data_movers"][engine]["bandwidth_gbps"]
            return startup + math.ceil(size * clock / (1000 * bandwidth)) if size else 0

        load = dma(self.load_bytes, "vector_mte2", start["mte2_startup_cycles"])
        store = dma(self.store_bytes, "mte3", start["mte3_startup_cycles"])
        # VfSimulator ordinary accesses: two loads, one store, two shared
        # 256-byte slots per cycle. A private edge costs one write and one read.
        delta = sum(n * math.ceil(size / width) for size, n in self.edge_delta)
        reads = max(0, sum(math.ceil(size / width) for size in self.reads) + delta)
        writes = max(0, sum(math.ceil(size / width) for size in self.writes) + delta)
        vector = self.calls * start["vector_startup_cycles"] + max(writes, (reads + writes + 1) // 2)
        if not self.loop:
            return load + vector + store
        # A slot cannot be overwritten until the consumer of that slot finishes.
        return max(load, vector, store, math.ceil((load + vector) / self.load_slots),
                   math.ceil((vector + store) / self.store_slots))


def tile_work(scope, entries):
    """Count traffic once per logical tile, regardless of the number of banks."""
    if not scope.vf_calls:
        return None
    loads, stores, reads, writes = [], [], [], []
    for entry in entries:
        if entry.origin == "exchange_store":
            # The remaining exchange records the VF write and outgoing DMA.
            # Splitting the result from it adds only the VF input read.
            reads.append(entry.size_bytes)
            continue
        facts = scope.access.get(entry.entry_id)
        if not facts:
            # A replacement bank without an access map cannot be free.
            return None
        if "load" in facts.dma:
            loads.append(entry)
        if "store" in facts.dma:
            stores.append(entry)
        uses = len(facts.uses & scope.vf_calls)
        if uses:
            # An internal result is written by its first VF and read by later VFs.
            if "load" not in facts.dma:
                writes.append(entry.size_bytes)
                uses -= 1
            reads.extend([entry.size_bytes] * uses)

    def slots(items):
        return min((e.fixed_count for e in items), default=1)

    loop = any(scope.access[e.entry_id].loop for e in loads + stores)
    return TileWork(sum(e.size_bytes for e in loads), sum(e.size_bytes for e in stores), slots(loads), slots(stores),
                    loop, len(scope.vf_calls), tuple(reads), tuple(writes))
