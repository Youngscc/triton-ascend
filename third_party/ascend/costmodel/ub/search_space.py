"""Ordered A5 rescue candidates. Compiler defaults and captured options live in parameters.py."""

from itertools import product

from . import pruning
from .parameters import (AUTO, CROSS_SLOTS, DEFAULT_SLOTS, DYNAMIC, GM_SLOTS, LAYERS, MODE, OUTER, PRELOAD, SLOTS,
                         STAGES, VEC_SLOTS, VF)

DYNAMIC_CV = (False, True)
SLOT_COUNTS = {
    VEC_SLOTS: (1, 2, 3),
    CROSS_SLOTS: (1, 2, 3),
    GM_SLOTS: (1, 2, 3),
}
# Compact search inherits these slots before both CV key lookup and compilation.
INHERITED_SLOTS = (GM_SLOTS, )
OUTER_MAIN_LOOP = (False, True)

# Choose either (num_stages, multibuffer) or an explicit multibuffer_mode.
AUTO_STAGES = ((1, False), (2, True), (3, True))
MODE_COUNTS = {
    "gm": (1, 2),
    "l1": (1, 2),
    "l0c": (1, 2),
    "ub": (1, 2),
}

PRELOAD_VALUES = (False, True)
VF_MODES = ("max-parallel", "ub-aware-op", "all-op")


def cv_variants(*, compact=False, static_only=False, fold_outer=False, baseline=None):
    """Enumerate the requested layouts in configuration order."""
    routes = DYNAMIC_CV
    inherited = {}
    outer = OUTER_MAIN_LOOP
    if compact:
        if static_only and False in routes:
            routes = (False, )
        if fold_outer and False in outer:
            outer = (False, )
        for key in INHERITED_SLOTS:
            value = (baseline or {}).get(key) or DEFAULT_SLOTS[key]
            # A standalone grid without a baseline must stay in the configured domain.
            if baseline is not None or value in SLOT_COUNTS[key]:
                inherited[key] = value
    axes = tuple(k for k in SLOTS if k not in inherited)
    for enabled in routes:
        if not enabled:
            yield {DYNAMIC: False}
            continue
        counts = product(*(SLOT_COUNTS[k] for k in axes))
        for values, flag in product(counts, outer):
            yield {DYNAMIC: True, **dict(zip(axes, values)), **inherited, OUTER: flag}


def backend_variants(*, compact=False, vector=False, fold_gm=False):
    """Combine automatic or explicit buffering with each Preload and VF setting."""
    auto = pruning.auto_stages(AUTO_STAGES) if compact else AUTO_STAGES
    modes = [{STAGES: stages, AUTO: enabled} for stages, enabled in auto]
    for counts in product(*(MODE_COUNTS[k] for k in LAYERS)):
        mode = dict(zip(LAYERS, counts))
        if not compact or pruning.keep_mode(mode, MODE_COUNTS, auto, vector=vector, fold_gm=fold_gm):
            modes.append({MODE: tuple(mode.items()), AUTO: True})
    for mode, preload, vf in product(modes, PRELOAD_VALUES, VF_MODES):
        yield {**mode, PRELOAD: preload, VF: vf}


def candidate_groups(failures=(), baselines=None, *, compact=False, static_first=False):
    """Pair each CV request with a reusable backend grid for this tiling."""
    if compact:
        rules = pruning.RescueSpace(failures, baselines)
        layouts = cv_variants(compact=True, static_only=rules.static_only, fold_outer=rules.fold_outer,
                              baseline=rules.baseline)
        # Vector and GM folding require proof that the grid only contains the static route.
        static = rules.static_only and False in DYNAMIC_CV
        backends = backend_variants(compact=True, vector=static and rules.vector, fold_gm=static and rules.fold_gm)
    else:
        layouts = cv_variants()
        backends = backend_variants()
    if static_first:
        layouts = sorted(layouts, key=lambda cv: cv[DYNAMIC])
    backends = tuple(backends)
    for cv in layouts:
        yield cv, backends
