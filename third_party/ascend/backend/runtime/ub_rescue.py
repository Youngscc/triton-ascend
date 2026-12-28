"""Dispatch a single A5 rescue after the original tuning pool has failed."""
from __future__ import annotations

import copy
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager


class TrialExecutor(ThreadPoolExecutor):
    """Propagate only the candidate's timer, never the async compiler context."""

    def submit(self, fn, /, *args, **kwargs):
        from ..ub_capture import trial_cost, timed_stage
        row = trial_cost.get()
        if row is None:
            return super().submit(fn, *args, **kwargs)

        def run():
            token = trial_cost.set(row)
            try:
                with timed_stage("worker_seconds"):
                    return fn(*args, **kwargs)
            finally:
                trial_cost.reset(token)

        return super().submit(run)


@contextmanager
def trial_timer(tuner, config, stage):
    from ..ub_capture import trial_cost, trial_phase, timed_stage
    row = None
    if getattr(tuner, "_in_ub_rescue", False):
        row = tuner.ub_rescue_results.get(config)
    elif trial_phase.get() == "original":
        row = tuner.ub_original_costs.setdefault(config, {"vendor_seconds": None, "plan_replay_seconds": None})
    if row is None:
        yield
        return
    token = trial_cost.set(row)
    try:
        with timed_stage(stage):
            yield
    finally:
        trial_cost.reset(token)


def timed_predictions(rows, summary):
    """Charge shared work once, to the first request that actually needs it."""
    rows = iter(rows)
    while True:
        before = summary["adapter_seconds"]
        start = time.perf_counter()
        try:
            values, prediction = next(rows)
        except StopIteration:
            return
        total = time.perf_counter() - start
        frontend = summary["adapter_seconds"] - before
        vf = getattr(prediction, "vf_seconds", 0.0)
        summary["vf_seconds"] += vf
        summary["prediction_seconds"] += total
        yield values, prediction, {
            "adapter_seconds": frontend,
            "vf_seconds": vf,
            "vf_status": getattr(prediction, "vf_status", ""),
            "ub_seconds": max(0.0, total - frontend - vf),
            "prediction_seconds": total,
            "ttir_seconds": 0.0,
            "score_seconds": 0.0,
            "submit_seconds": None,
            "worker_seconds": None,
            "launch_seconds": None,
            "vendor_seconds": None,
        }


class NoCompiledConfigs(RuntimeError):
    """A batch exhausted its compile candidates before any timing was attempted."""


def overflow_record(exc):
    """Only accept vendor evidence attached by the A5 compiler, including wrapped errors."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        record = getattr(exc, "ascend_ub_failure", None)
        if record is not None:
            if getattr(exc, "ascend_vf_optimizer", None) and getattr(exc, "ascend_before_vf", None):
                return (*record, exc.ascend_before_vf, exc.ascend_vf_optimizer)
            return record
        exc = exc.__cause__
    return None


def _candidate(base, values):
    config = copy.copy(base)
    config.kwargs = {**base.kwargs, **values}
    config.num_stages = config.kwargs.pop("num_stages", None)
    return config


def _adapter():
    try:
        from ..costmodel.ub import adapter
    except ModuleNotFoundError as error:
        if error.name not in ("triton.backends.ascend.costmodel", "triton.backends.ascend.costmodel.ub"):
            raise
        from third_party.ascend.costmodel.ub import adapter
    return adapter


def launch_options(options, arg_names):
    # Never strip genuine JIT operands, even when they have option-like names.
    fields = _adapter().FIELDS
    return {k: v for k, v in options.items() if k not in fields or k in arg_names}


def rescue(tuner, args, kwargs):
    records = tuner._ub_failures
    if not tuner._a5_adapter_rescue or not records or any(record is None for record in records.values()):
        return None

    adapter = _adapter()
    groups = {}
    for config, (overflow, *evidence) in records.items():
        base = copy.copy(config)
        base.kwargs = adapter.tiling_options(config.kwargs)
        base.num_stages = None
        request = {k: v for k, v in {**kwargs, **config.all_kwargs()}.items() if k in adapter.FIELDS}
        groups.setdefault(base, []).append(adapter.Failure(*overflow, *evidence, request=request))
    # Detach the original set before any rescue compilation. Do not recurse
    # or cache the expanded pool's potentially very large failure IRs.
    tuner._ub_failures = {}
    launch = launch_options(kwargs, tuner.arg_names)
    summary = Counter(tilings=len(groups))
    tuner.ub_rescue_stats = summary
    tuner.ub_rescue_results = {}

    # A tiling can have several original compiler settings. Rank it by its
    # smallest observed excess. Stable ties preserve the original ordering.
    def excess(group):
        return min((f.required - f.capacity
                    for f in group[1]
                    if f.required is not None and f.capacity and f.required > f.capacity), default=math.inf)

    for group_id, group in enumerate(sorted(groups.items(), key=excess)):
        base, failures = group
        summary["tilings_attempted"] += 1
        timings = _run_tiling(tuner, args, launch, base, failures, group_id, adapter, summary)
        if timings:
            summary["winning_group"] = group_id
            return timings
    raise RuntimeError(f"Dual-IR rescue produced no valid timings: {summary}")


def _can_share_trials(tuner, base, adapter):
    # A hook or heuristic can specialize the request before the JIT sees it.
    if (base.pre_hook or getattr(base, "ubtune_cfg", None) or getattr(tuner, "user_defined_pre_hook", False)
            or getattr(tuner, "user_defined_post_hook", False) or set(tuner.arg_names).intersection(adapter.FIELDS)
            or getattr(tuner.fn, "pre_run_hooks", True)):
        return False
    from triton.runtime.jit import JITFunction
    return isinstance(tuner.fn, JITFunction)


def _effective_stages(stages, options, adapter):
    # The A5 auto-multibuffer command tests num_stages == 1, not the depth.
    if stages == 3 and options.get(adapter.AUTO) and adapter.MODE not in options:
        return 2
    return stages


def _request_key(values, adapter, *, compact=False):
    params = dict(values)
    stages = _effective_stages(params.pop(adapter.STAGES, None), params, adapter)
    if params.get(adapter.DYNAMIC) and adapter.SLOTS[2] in params:
        params[adapter.SLOTS[2]] = 1
    if params.get(adapter.MODE) is not None:
        mode = dict(params[adapter.MODE])
        if compact and mode == dict.fromkeys(adapter.LAYERS, 1):
            # Do not retry an original 1111 overflow as the auto-off probe.
            del params[adapter.MODE]
            params[adapter.AUTO] = False
            stages = 1
        else:
            params[adapter.MODE] = tuple(sorted(mode.items()))
    return stages, frozenset(params.items())


def _unique_trials(pool, results, adapter, aliases, *, share=False, layouts=None):
    """Only merge requests with the same effective compiler input and UB source."""
    owners, trials = {}, []
    cv_fields = {adapter.DYNAMIC, *adapter.SLOTS, adapter.OUTER}
    for config in pool:
        row = results[config]
        if row["baseline_id"] is None:
            trials.append(config)
            continue
        cv = row["cv_key"]
        if row["static_equivalent"]:
            cv = (False, )
        elif share and layouts and cv in layouts:
            cv = layouts[cv]
        options = {k: v for k, v in config.kwargs.items() if k not in cv_fields}
        stages = config.num_stages
        if share:
            stages = _effective_stages(stages, options, adapter)
            if cv == (False, ) and row["vector_only"] and adapter.MODE in options:
                # A standalone AIV without ND2NZ / Fixpipe has no Cube-local consumers.
                options[adapter.MODE] = tuple((k, v) for k, v in options[adapter.MODE] if k not in ("l1", "l0c"))
        key = cv, stages, tuple(options.items()), row["baseline_id"], row["predicted_bytes"]
        owner = owners.setdefault(key, config)
        if owner is config:
            trials.append(config)
        else:
            row["shared_with"] = results[owner]["candidate_id"]
            aliases[config] = owner
    return trials


def _first_wave(candidates, scores, results, limit=64):
    """Spend one batch on distinct schedules. Preserve the rest for recovery."""

    def priority(c):
        row = results[c]
        cycles = row.get("tile_cycles")
        return scores[c], cycles if cycles is not None else math.inf, row["predicted_bytes"]

    seen, primary, fallback = set(), [], []
    for c in sorted(candidates, key=priority):
        row = results[c]
        # Keep CV layouts and local buffering depths represented even when
        # the whole-kernel estimate is insensitive to them.
        mode = dict(c.kwargs.get("multibuffer_mode", ()))
        depth = mode.get("ub", 2 if c.kwargs.get("multibuffer") else 1)
        family = (scores[c], row.get("tile_cycles"), row["cv_key"], depth, c.kwargs.get("enable_preload"),
                  c.kwargs.get("vf_fusion_mode"))
        if family in seen or len(primary) >= limit:
            fallback.append(c)
        else:
            primary.append(c)
            seen.add(family)
    return primary, fallback


def _plan_tiling(tuner, launch, base, failures, group_id, adapter, summary, *, space=None):
    from .costmodel_runtime import _materialize_costmodel_input, score_rescue_configs, select_costmodel_configs

    policy = tuner.costmodel_options or {}
    results, scores, keys = {}, {}, {}
    capacities = {f.capacity for f in failures}
    capacity = next(iter(capacities)) if len(capacities) == 1 else None
    seed = {}
    canonical, layout_keys = {}, {}
    use_ub = policy.get("enable_ub", True)
    share = use_ub and _can_share_trials(tuner, base, adapter)
    failed = {_request_key(f.request, adapter, compact=space is not None) for f in failures if share and f.request}

    def lower(options, base=base):
        summary["adapter_calls"] += 1
        started = time.perf_counter()
        try:
            text, active = _materialize_costmodel_input(tuner.fn, _candidate(base, options), tuner.nargs, launch,
                                                        adapter_only=True, ttir_cache=seed)
        except Exception as error:
            summary["adapter_failures"] += 1
            summary["adapter_error_" + type(error).__name__] += 1
            return None
        finally:
            summary["adapter_seconds"] += time.perf_counter() - started
        if active is not options[adapter.DYNAMIC]:
            summary["adapter_route_mismatch"] += 1
        elif share and active and "cv_backend_key" in seed:
            # These CV controls are consumed in TTAdapter. Compare full text,
            # including module attributes, and retain only one key per layout.
            cv = adapter.cv_key(options)
            layout_keys[cv] = canonical.setdefault((text, seed["cv_backend_key"]), cv)
        return text, active

    started = time.perf_counter()

    def projections():
        if not use_ub:
            for cv in adapter.cv_variants():
                for back in adapter.backend_variants():
                    yield {**cv, **back}, None
            return
        with ExitStack() as stack:
            seed["stack"] = stack
            yield from adapter.predict(failures, lower=lower, verify_vector=share, space=space)
        canonical.clear()
        summary["ttir_cache_hits"] += seed.get("hits", 0)

    rows = projections()
    candidates = []
    layouts = set()
    for request_id, (values, prediction, costs) in enumerate(timed_predictions(rows, summary)):
        cv = adapter.cv_key(values)
        layouts.add(cv)
        peak = prediction.peak if prediction else None
        reason = prediction.reason if prediction else "ub_disabled"
        if use_ub and peak is not None and capacity is None:
            peak, reason = None, "missing_or_conflicting_capacity"
        if reason == "verified_static_revert":
            summary["verified_reverts"] += 1
        if reason in ("alternate_cv_projection", "subblock_row_projection"):
            summary["alternate_predictions"] += 1
        config = _candidate(base, values)
        summary["candidates"] += 1
        if peak is None:
            summary["unknown"] += 1
            summary["unknown_" + reason] += 1
        elif peak > capacity:
            summary["predicted_over"] += 1
        else:
            summary["predicted_within"] += 1
        if costs["vf_status"]:
            summary["vf_requests"] += 1
            summary["vf_evaluations"] += int(costs["vf_seconds"] > 0)
        eligible = not use_ub or (peak is not None and capacity is not None and peak <= capacity)
        decision = space.screen(values, prediction) if space else None
        if decision is not None:
            eligible, reason = decision
            summary[reason] += 1
        if eligible and failed and _request_key(values, adapter) in failed:
            eligible = False
            reason = "confirmed_overflow"
            summary["confirmed_overflow"] += 1
        if eligible:
            candidates.append(config)
        results[config] = {
            **costs,
            "compile_status": "not_attempted",
            "static_equivalent": getattr(prediction, "static_equivalent", False),
            "shared_with": None,
            "vector_only": getattr(prediction, "vector_only", False),
            "work": getattr(prediction, "work", None),
            "cv_key": cv,
            "subblock_binding": getattr(prediction, "binding", "unknown"),
            "candidate_id": (group_id, request_id),
            "baseline_id": (group_id, prediction.source) if prediction and prediction.source is not None else None,
            "reason": reason,
            "projection_reason": prediction.reason if prediction else None,
            "direct_bytes": peak,
            "predicted_bytes": peak,
            "capacity_bytes": capacity,
            "predicted_over": None if peak is None else peak > capacity,
            "ub_eligible": eligible,
        }
    summary["cv_requests"] += len(layouts)
    summary["ub_eligible"] += len(candidates)
    summary["ub_filtered"] += len(results) - len(candidates)
    aliases = {}
    candidates = _unique_trials(candidates, results, adapter, aliases, share=share, layouts=layout_keys)
    summary["shared_trials"] += len(aliases)
    summary["unique_trials"] += len(candidates)
    summary["expansion_seconds"] += time.perf_counter() - started
    started = time.perf_counter()
    if space is None and candidates and policy.get("enable_perf", True):
        scores, keys = score_rescue_configs(tuner.fn, base, tuner.nargs, launch, candidates, policy, summary,
                                            costs=results)

    if space is not None:
        candidates.sort(key=lambda c: space.priority(results[c]))
    summary["score_seconds"] += time.perf_counter() - started
    summary["scored"] += len(scores)
    # The optional performance shortlist and its fallback stay inside the UB budget.
    primary, fallback = candidates, []
    ratio = policy.get("top_k", 1.0)
    if scores and not (isinstance(ratio, float) and ratio == 1.0):
        scored = [c for c in candidates if c in scores]
        if ratio is None:
            primary, fallback = _first_wave(scored, scores, results)
        else:
            scored.sort(key=lambda c: results[c].get("tile_cycles", math.inf))
            primary, fallback = select_costmodel_configs(scored, scores, keys, ratio)
        primary.extend(c for c in candidates if c not in scores)
    summary["deferred"] += len(fallback)
    summary["retained"] += len(primary)
    for config, row in results.items():
        owner = aliases.get(config, config)
        row["predicted_us"] = scores.get(owner)
        row["tile_cycles"] = results[owner].get("tile_cycles")
        row.pop("work")
        row["attempted"] = False
        row["model_total_seconds"] = row["prediction_seconds"] + row["ttir_seconds"] + row["score_seconds"]
    return primary, fallback, aliases, results


def _bench_pools(tuner, args, launch, pools, aliases, results, summary, *, early_stop=False):
    from ..ub_capture import trial_scope
    batch_size = 4 if early_stop else 64
    tuner.ub_rescue_results.update(results)
    use_ub = (tuner.costmodel_options or {}).get("enable_ub", True)
    timings = {}
    submitted = []
    # Bound the number of concurrently live compiler futures.
    started = time.perf_counter()
    # Keep trial options out of the winner, frontend lowering and normal JIT cache.
    trial = dict(launch, ascend_ub_trial="expanded") if use_ub else launch
    tuner._in_ub_rescue = True
    try:
        for pool in pools:
            if timings:
                break
            for start in range(0, len(pool), batch_size):
                if timings and early_stop:
                    break
                batch = pool[start:start + batch_size]
                for config in batch:
                    submitted.append(results[config])
                    results[config]["attempted"] = True
                    results[config]["compile_status"] = "pending"
                try:
                    with trial_scope("expanded" if use_ub else None):
                        measured = tuner._batch_bench(*args, configs=batch, **trial)
                except NoCompiledConfigs:
                    continue
                for config, value in measured.items():
                    first = value[0] if isinstance(value, (list, tuple)) and value else value
                    if isinstance(first, (float, int)) and math.isfinite(first) and first > 0:
                        timings[config] = value
                        results[config]["compile_status"] = "benchmarked"
    finally:
        tuner._in_ub_rescue = False
        for config, owner in aliases.items():
            if results[owner]["attempted"]:
                results[config]["compile_status"] = "shared_trial"
        summary["vendor_seconds"] += sum(row["vendor_seconds"] or 0.0 for row in submitted)
        summary["vendor_calls"] += sum(row["vendor_seconds"] is not None for row in submitted)
    summary["bench_seconds"] += time.perf_counter() - started
    summary["benchmarked"] += len(timings)
    return timings


def _run_tiling(tuner, args, launch, base, failures, group_id, adapter, summary):
    policy = tuner.costmodel_options or {}
    mode = getattr(tuner, "parser_mode", None)
    space = None
    probes = {}
    # Pre-marked scopes can activate the 1111 rules even with preload off.
    custom_ir = launch.get("ir_override") or base.kwargs.get("ir_override")
    if (policy.get("enable_ub", True) and policy.get("top_k") is None and mode in ("vector", "mix", "cube")
            and _can_share_trials(tuner, base, adapter) and not custom_ir
            and not any("hivm.preload_num" in f.ir for f in failures)):
        started = time.perf_counter()
        space = adapter.RescueSpace(mode, failures)
        summary["ast_" + mode] += 1
        summary["module_" + (space.core or "unknown")] += 1
        summary["screen_seconds"] += time.perf_counter() - started
        failed = {_request_key(f.request, adapter, compact=True) for f in failures if f.request}
        for request in space.probes():
            if _request_key(request, adapter) in failed:
                continue
            probe = _candidate(base, request)
            row = dict(candidate_id=(group_id, -1 - len(probes)), reason="initial_probe", attempted=False,
                       ub_eligible=True, cv_key=adapter.cv_key(request), shared_with=None, predicted_over=None,
                       vendor_seconds=None, predicted_bytes=None, capacity_bytes=space.capacity)
            probes[probe] = row
            summary["probes"] += 1
            timings = _bench_pools(tuner, args, launch, ([probe], ), {}, {probe: row}, summary, early_stop=True)
            if timings:
                summary["probe_hits"] += 1
                return timings
        # Both static VF alternatives missed. Retry a small, diverse set of
        # single-buffer layouts before moving to the next tiling.
        space.retry_static_pair = len(probes) == 2
        if space.retry_static_pair:
            summary["bounded_mix_retries"] += 1

    primary, fallback, aliases, results = _plan_tiling(tuner, launch, base, failures, group_id, adapter, summary,
                                                      space=space)
    for probe, row in probes.items():
        # Preserve every attempted row and its cost, even if the projection rejects it.
        if probe in primary:
            primary.remove(probe)
        results[probe].update(row)
    pools = (primary, fallback)
    if space and space.vector and not probes:
        # Try the lowest projected AIV peak before submitting the rest of the batch.
        pools = (primary[:1], primary[1:], fallback)
    return _bench_pools(tuner, args, launch, pools, aliases, results, summary, early_stop=space is not None)
