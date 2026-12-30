"""Static A5 rescue pruning from the original TTAdapter and pre-PlanMemory HIVM."""
from __future__ import annotations

import re
from collections import Counter

from .parameters import DYNAMIC, WORKSPACE


def auto_stages(pairs):
    """Both enabled 2 and 3 request the same automatic buffering switch on A5."""
    return tuple(p for p in pairs if p != (3, True) or (2, True) not in pairs)


def keep_mode(mode, domains, stages, *, vector, fold_gm):
    """Drop only known combinations with an available replacement."""
    # Fixing Cube-local counts is a search heuristic, not IR equivalence.
    if any(mode[k] == 2 and 1 in domains[k] for k in ("l1", "l0c")):
        return False
    if (fold_gm or vector) and mode["gm"] == 2 and 1 in domains["gm"]:
        return False
    if any(mode[k] != 1 for k in ("gm", "l1", "l0c")):
        return True
    # Auto-off replaces 1111. On a confirmed pure AIV auto-on also replaces 1112.
    if mode["ub"] == 1 and (1, False) in stages:
        return False
    return not (vector and mode["ub"] == 2 and (2, True) in stages)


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


# TTAdapter prints one operation per line, optionally preceded by SSA results.
# Generic operations use "dialect.op"(...). Ignore names in locations and comments.
_OP = re.compile(
    r'^[ \t]*(?:%[\w.$:-]+(?:,[ \t]*%[\w.$:-]+)*[ \t]*=[ \t]*)?'
    r'(?:"([\w.]+)"\(|([\w.]+)(?=[ \t]|$))', re.M)


class RescueSpace:
    """Restrict one tiling before generating any alternate layout."""

    def __init__(self, failures, baselines):
        # A missing or unsupported snapshot cannot supply a reusable layout.
        models = baselines.models if baselines is not None else ()
        usable = (failures[model.index] for model in models)
        closest = min(usable, key=lambda f: f.overflow_bytes, default=None)
        self.baseline = closest.options if closest else None
        self.static_only = self.fold_outer = self.fold_gm = self.vector = False
        # Multiple layouts may disagree. Keep the common grid in that case.
        if len(failures) != 1 or not failures[0].capacity:
            return
        original = failures[0]
        core = module_core_type(original.preplan)
        ir = original.ir
        # Only the static TTAdapter can establish DynamicCV preconditions.
        if not core or original.options.get(DYNAMIC) is not False:
            return
        ops = Counter(quoted or bare for quoted, bare in _OP.findall(ir))
        if not ops["func.func"]:
            return

        # MarkMainLoop needs an enclosing loop. A single for cannot have
        # another for as its parent, so setting the outer flag has no effect.
        loops = ops["scf.for"]
        no_loop = loops == 0 and not ops["scf.while"]
        self.static_only = not ops["linalg.matmul"] or "scope.scope" in ops or no_loop
        if not self.static_only:
            self.fold_outer = (core in ("MIX", "AIC") and loops == 1 and not ops["scf.while"]
                               and "ssbuffer.outer_main_loop" not in ir)
            return

        # Static A5 already defaults to two workspace slots. A MIX member
        # can still distinguish explicit GM buffering.
        workspace = original.options.get(WORKSPACE)
        standalone = "hivm.part_of_mix" not in original.preplan and "func_core_type<MIX>" not in original.preplan
        pure = core == "AIV" or (core == "AIC" and module_core_type(original.before_vf) == "AIC")
        self.fold_gm = pure and standalone and workspace in (None, 2)
        # Auto-on and explicit 1112 both double the ordinary vector loads
        # and stores. Require the original allocation graph to confirm this.
        self.vector = bool(self.fold_gm and core == "AIV" and 'mix_mode = "aiv"' in ir
                           and not ops["linalg.matmul"] and models and models[0].vector_only)
