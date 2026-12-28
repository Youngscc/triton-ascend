"""A5 UB rescue. Structural sharing and empirical capacity decisions are separate."""
from __future__ import annotations

import re

from .parameters import AUTO, DYNAMIC, MODE, OUTER, PRELOAD, SLOTS, STAGES, VF, WORKSPACE


def module_core_type(ir):
    """Read the canonical MLIR module header, never a function or a nested module."""
    header = re.search(r"^module(?: @[^ ]+)? attributes ([^\n]*)", ir or "", re.M)
    if not header and ir and '"builtin.module"()' in ir:
        header = re.search(r"^\}\) (\{.*\}) : \(\) -> \(\)", ir, re.M)
    if header:
        attrs = header[1].partition("} {")[0]
        core = re.search(r"\bhivm\.module_core_type\s*=\s*#hivm\.module_core_type<(AIV|MIX|AIC)>", attrs)
        if core:
            return core[1]
    return None


def _single(dynamic=False):
    values = {DYNAMIC: dynamic}
    if dynamic:
        values.update(dict.fromkeys(SLOTS, 1))
        values[OUTER] = False
    return {**values, STAGES: 1, AUTO: False, PRELOAD: False, VF: "max-parallel"}


def _depth(values):
    return dict(values.get(MODE) or ()).get("ub", 1 if values.get(STAGES) == 1 or values.get(AUTO) is False else 2)


class RescueSpace:
    """One tiling. Use the original failures and the outcome of the initial probes."""

    def __init__(self, parser_mode, failures):
        from .dual_ir import Baselines

        self.core = None
        self.static_only = False
        self.fold_outer = False
        self.fold_gm = False
        self.mode = parser_mode
        self.source = failures[0].options
        self.capacity = failures[0].capacity
        self.vector = False
        self.probe = None
        self.anchor = None
        self.reserve_split = False
        self.static_fits = False
        self.retry_static_pair = False
        # Multiple original layouts can disagree. Only collapse global duplicates there.
        if len(failures) != 1 or not self.capacity or not failures[0].preplan:
            return
        original = failures[0]
        self.core = module_core_type(original.preplan)
        active = self.source.get(DYNAMIC)
        ir = original.ir
        # Static TTAdapter is the input to PreCheckAvailable. An already
        # transformed DynamicCV layout cannot establish either condition.
        if self.core and active is False and "func.func " in ir:
            # MarkMainLoop requires a for/while parent. AnalyzeScope
            # abandons DynamicCV when no such loop has been marked.
            loops = ir.count("scf.for")
            no_loop = loops == 0 and "scf.while" not in ir
            self.static_only = "linalg.matmul" not in ir or "scope.scope" in ir or no_loop
            # StandardizeOp does not introduce a nested scf.for. Leave
            # all multi-loop inputs, including sibling loops, untouched.
            self.fold_outer = (not self.static_only and self.core in ("MIX", "AIC") and loops == 1
                               and "scf.while" not in ir and "ssbuffer.outer_main_loop" not in ir)
            # On static A5 the default workspace depth is already two.
            workspace = (original.request or {}).get(WORKSPACE, self.source.get(WORKSPACE))
            standalone = ("hivm.part_of_mix" not in original.preplan and "func_core_type<MIX>" not in original.preplan)
            pure = self.core == "AIV" or (self.core == "AIC" and module_core_type(original.before_vf) == "AIC")
            self.fold_gm = self.static_only and pure and standalone and workspace in (None, 2)
        if self.core == "AIV":
            self.mode = "vector"
            if not self.fold_gm or 'mix_mode = "aiv"' not in ir or "linalg.matmul" in ir:
                return
            base = Baselines(failures)
            # Both auto-on and explicit 1112 mark ordinary UB loads/stores
            # twice. No Cube or coupled consumer can distinguish them.
            self.vector = bool(base.models and base.models[0].vector_only)
            if not self.vector:
                return
            single = base.forecast(_single()).peak
            projected = base.forecast(self.source).peak
            if projected and projected <= self.capacity and original.required and original.required > self.capacity:
                self.anchor = projected
            if single and single <= self.capacity:
                self.probe = _single()
            elif single and "scf.for " not in original.ir and "scf.while " not in original.ir:
                # VF boundaries may remove a temporary. Try a split only when
                # releasing one allocation could bridge the projected excess.
                largest = max(e.size_bytes for e in base.models[0].scopes[0].entries)
                if single - largest <= self.capacity:
                    self.reserve_split = True
                    self.probe = {**_single(), VF: "ub-aware-op"}
        elif self.core == "MIX" and 'mix_mode = "mix"' in ir:
            self.mode = "mix"
            # With preload, test the static non-preloaded route first. A
            # failed static non-preloaded route instead gets minimum CV slots.
            self.probe = _single(not self.static_only and not active and self.source.get(PRELOAD) is False)

    def probes(self):
        if self.probe is None:
            return
        yield self.probe
        # Reuse the static layout to try a different VF boundary before
        # lowering up to 18 alternate DynamicCV layouts.
        if self.mode == "mix" and not self.probe[DYNAMIC]:
            yield {**self.probe, VF: "ub-aware-op"}

    def in_retry_set(self, values):
        """After two failed static probes, bound speculative retries, without assuming equivalence."""
        if not self.retry_static_pair:
            return True
        if values[DYNAMIC] and (values[OUTER] or any(values[s] != 1 for s in SLOTS)):
            return False
        if MODE not in values:
            return not values[AUTO]
        return all(count == 1 for bank, count in values[MODE] if bank != "gm")

    def screen(self, values, forecast):
        """Return a reason only for a heuristic override of the dual-IR decision."""
        if forecast is None:
            return None
        peak = forecast.peak
        if self.reserve_split and _depth(values) == 1 and values[VF] == "ub-aware-op":
            return True, "try_vector_split"
        if (self.vector and self.anchor and _depth(values) == _depth(self.source)
                and peak and peak >= self.anchor):
            # The original fits in the model but overflowed in the compiler.
            # Do not transfer that discrepancy across UB buffer counts.
            return False, "aiv_original_pressure"
        if self.mode != "mix" or self.probe is None:
            return None
        # Static / auto off / preload off / max-parallel is the first
        # projection. MIX probes do not need to build a model up front.
        if values == _single():
            self.static_fits = bool(peak and peak <= self.capacity)
        if self.source.get(DYNAMIC):
            # Reserve the one-slot route if VF lineage cannot be matched.
            # A static route can remove the failing cross-core slot family.
            if values.get(DYNAMIC) and values.get(SLOTS[1]) == 1 and forecast.reason == "vf_partition_unknown":
                return True, "try_single_exchange"
            if not values[DYNAMIC] and (self.source.get(SLOTS[1]) or 1) > 1:
                return True, "try_static_exchange"
        elif values[DYNAMIC]:
            # Missing lineage is not a capacity lower bound. Reserve the
            # minimum exchange, and widen coverage if static single fits.
            if forecast.reason == "alternate_cross_mapping" and values[SLOTS[1]] == 1:
                return True, "try_alternate_exchange"
            if self.static_fits and forecast.reason in ("alternate_cross_mapping", "alternate_lineage_conflict",
                                                        "vf_partition_unknown"):
                return True, "try_unmapped_layout"
        elif self.static_fits and not values[DYNAMIC] and self.source.get(PRELOAD) and peak is not None:
            return not values[PRELOAD], "static_preload_pressure"
        return None

    def priority(self, row):
        peak = row["predicted_bytes"]
        if peak is not None and peak <= self.capacity:
            return 0, peak
        # Retain uncertain route changes behind budgeted representatives.
        return 1, row["candidate_id"][1]
