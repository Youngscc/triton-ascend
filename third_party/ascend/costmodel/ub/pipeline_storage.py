"""Storage evidence for transitions between static and rotating split CV pipelines."""

from collections import Counter
from dataclasses import dataclass

from .model_types import LifeInterval, MemoryEntry


def staged_outputs(scope, lines):
    """Count private VF results copied once to every bank of one selector."""
    sizes = Counter()
    plain = set()
    entries = {e.entry_id: e for e in scope.entries}
    for name, entry in entries.items():
        facts = scope.access[name]
        if name in scope.banks or facts.coupled or facts.dma or entry.alias_group or entry.fixed_count != 1:
            continue
        uses = facts.uses
        if not uses or min(uses) not in scope.vf_calls:
            continue
        copies = uses - {min(uses)}
        if not copies or not all("hivm.hir.copy " in lines[i] for i in copies):
            continue
        # A one-slot handoff has no selector. Require a unique copy into
        # a same-sized local, followed by a single VF consumer.
        if not scope.groups and len(copies) == 1:
            point, = copies
            targets = []
            for k, e in entries.items():
                use = scope.access[k]
                if (e.size_bytes == entry.size_bytes and e.fixed_count == 1 and not e.alias_group
                        and not use.coupled and not use.dma and use.loop and len(use.uses) == 2
                        and min(use.uses) == point and max(use.uses) in scope.vf_calls):
                    targets.append(k)
            if len(targets) == 1:
                plain.add(targets[0])
                sizes[entry.size_bytes] += 1
            continue
        for group in scope.groups:
            if len(group) != len(copies) or any(entries[k].size_bytes != entry.size_bytes for k in group):
                continue
            sites = [scope.access[k].uses & copies for k in group]
            if all(len(s) == 1 for s in sites) and set().union(*sites) == copies:
                sizes[entry.size_bytes] += 1
                break
    return sizes, plain


def _handoff_width(buffers, products):
    """The final store may narrow an accumulator that spans the last matmul."""
    stores = [o for o in buffers if o.store]
    if len(stores) != 1 or not products:
        return None
    store = stores[0]
    point = products[-1].start
    live = [o for o in buffers if o.vector_only and o.pointwise and o.start < point < o.end
            and o.size == products[-1].size]
    if len(live) != 1 or not (live[0].size == store.size
                              or (store.op == "arith.truncf" and live[0].size == 2 * store.size)):
        return None
    return live[0].size, store.size


def static_bridge(scope, buffers):
    """Identify a banked VF result used across the UB-to-L1 and store phases."""
    if not scope.to_l1 or scope.groups or not scope.name.endswith("_mix_aiv"):
        return None
    stores = [e for e in scope.entries if scope.access[e.entry_id].dma == {"store"}]
    if len(stores) != 1:
        return None
    widths = _handoff_width(buffers, [o for o in buffers if o.op in ("linalg.matmul", "linalg.batch_matmul")])
    store = stores[0]
    if not widths or widths[1] != 2 * store.size_bytes:
        return None
    output = store.entry_id
    exchanges = [k for k, f in scope.access.items() if f.coupled]
    links = []
    for e in scope.entries:
        k = e.entry_id
        f = scope.access[k]
        shape = scope.shapes.get(k)
        if (not shape or shape[0] <= 1 or shape[1:] != scope.shapes.get(output)
                or e.size_bytes * 2 != widths[0] * shape[0] or f.coupled or f.dma or e.alias_group
                or e.fixed_count != 1 or not f.loop or len(f.uses) != 2 or not f.uses <= scope.vf_calls):
            continue
        if not exchanges or any(scope.access[t].loop != f.loop or scope.shapes.get(t, ())[:1] != shape[:1]
                                for t in exchanges):
            continue
        first, last = sorted(f.uses)
        if last not in scope.access[output].uses or not any(first in scope.access[t].uses for t in scope.to_l1):
            continue
        # Charge the temporary at the VF that processes the incoming DMA tile.
        producers = {i for a in scope.access.values() if a.dma == {"load"} and first in a.uses
                     for i in a.uses & scope.vf_calls if f.loop[0] < i < first}
        if len(producers) == 1:
            links.append((k, producers.pop()))
    return links[0] if len(links) == 1 else None


@dataclass(frozen=True)
class StaticHandoff:
    resident: int
    load: int
    output: int
    accumulator: int
    depth: int

    def entries(self, ub, extra, lifetime, alignment):
        # Preload and a VF split can both require the same output staging tile.
        sizes = {
            "static_resident": self.resident,
            "static_dma": (self.load + self.output) * ub,
            "static_handoff": self.accumulator * (self.depth + int(extra)),
        }
        return tuple(MemoryEntry(name, size, lifetime, alignment, origin=name) for name, size in sizes.items() if size)


def to_static(scope, before, products, buffers, scale, store_ids):
    """Reconstruct a static accumulator spanning the final matmul on a split AIV."""
    groups = scope.cross_groups
    # This projection requires the target's two-slot static workspace.
    depth = 2
    if (not scope.to_l1 or not scope.staged_outputs or scope.initial_cross or scale != 2
            or any(len(g) != depth for g in groups) or any(e.alias_group for e in scope.entries)):
        return None
    if Counter(k for g in groups for k in g) != Counter(scope.cross):
        return None
    sizes = Counter(before.cross[scope.access[min(g)].coupled].logical for g in groups)
    if sizes != Counter(o.size for o in products):
        return None
    widths = _handoff_width(buffers, products)
    if not widths:
        return None
    accumulator, output = widths
    if accumulator == output:
        if store_ids not in groups:
            return None
    else:
        # A narrowing VF writes a separate DMA tile. Its operands include
        # both the exchange and the private accumulator.
        if len(store_ids) != 1 or store_ids & scope.cross:
            return None
        writers = scope.access[next(iter(store_ids))].uses & scope.vf_calls
        if len(writers) != 1 or not any(all(writers <= scope.access[k].uses for k in g) for g in groups):
            return None

    resident = loads = 0
    staging = Counter()
    sizes = {e.entry_id: e.size_bytes for e in scope.entries}
    for e in scope.entries:
        k = e.entry_id
        f = scope.access[k]
        if k in scope.cross or k in scope.to_l1 or not f.loop:
            resident += e.size_bytes * e.fixed_count
        elif f.dma == {"load"}:
            loads += e.size_bytes
        elif k not in scope.banks and k not in scope.plain_slots and k not in store_ids:
            staging[e.size_bytes] += 1
    destinations = Counter(sizes[min(g)] for g in scope.groups)
    destinations.update(sizes[k] for k in scope.plain_slots)
    if not (staging == scope.staged_outputs == destinations):
        return None
    return StaticHandoff(resident, loads, output // scale, accumulator // scale, depth)


def exchange_store(scope, removed):
    """A collapsed output selector can leave a separate VF-to-DMA result."""
    stores = {k for k, f in scope.access.items() if f.dma == {"store"}}
    if stores not in scope.cross_groups or len(stores - removed) != 1 or not stores & removed:
        return None
    # Budget the result separately when the alternating store disappears.
    # The local output can reuse earlier scratch after its final read.
    uses = scope.access[min(stores)].uses
    if (len(uses) != 2 or min(uses) not in scope.vf_calls
            or any(scope.access[k].uses != uses or scope.access[k].protected for k in stores)):
        return None
    sizes = {e.size_bytes for e in scope.entries if e.entry_id in stores}
    if len(sizes) != 1:
        return None
    return MemoryEntry("exchange_store", sizes.pop(), (LifeInterval(min(uses), max(uses)), ),
                       scope.alignment, origin="exchange_store")
