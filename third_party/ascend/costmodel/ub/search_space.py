"""Ordered A5 rescue candidates. Compiler defaults and captured options live in parameters.py."""

from itertools import product

from .parameters import AUTO, CROSS_SLOTS, DYNAMIC, GM_SLOTS, LAYERS, MODE, OUTER, PRELOAD, SLOTS, STAGES, VEC_SLOTS, VF

DYNAMIC_CV = (False, True)
SLOT_COUNTS = {
    VEC_SLOTS: (1, 2, 3),
    CROSS_SLOTS: (1, 2, 3),
    GM_SLOTS: (1, 2, 3),
}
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


def cv_variants():
    """Enumerate the requested layouts in configuration order."""
    for enabled in DYNAMIC_CV:
        if not enabled:
            yield {DYNAMIC: False}
            continue
        slots = product(*(SLOT_COUNTS[k] for k in SLOTS))
        for counts, outer in product(slots, OUTER_MAIN_LOOP):
            yield {DYNAMIC: True, **dict(zip(SLOTS, counts)), OUTER: outer}


def backend_variants():
    """Combine automatic or explicit buffering with each Preload and VF setting."""
    modes = [{STAGES: stages, AUTO: enabled} for stages, enabled in AUTO_STAGES]
    explicit = product(*(MODE_COUNTS[k] for k in LAYERS))
    modes.extend({MODE: tuple(zip(LAYERS, counts)), AUTO: True} for counts in explicit)
    for mode, preload, vf in product(modes, PRELOAD_VALUES, VF_MODES):
        yield {**mode, PRELOAD: preload, VF: vf}
