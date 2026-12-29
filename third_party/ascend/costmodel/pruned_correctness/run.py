"""Replay pytest correctness tests for A5 rescue representatives after UB screening and merging."""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from functools import lru_cache
from pathlib import Path

from sweep import ALL, CONFIGS, Sweep, check_environment

HERE = Path(__file__).resolve()
SELECTION = "rescue-representatives-v1"
PERF = re.compile(r"(?:^|_)(?:perf(?:ormance)?|bench(?:mark)?|mbu|mfu|profil(?:e|ing))(?:_|$)", re.I)
NUMERIC = re.compile(r"\b(?:allclose|isclose|equal|diff\w*|\w+_diff|err(?:or)?\w*|\w+_err|tol\w*|[ar]tol)\b", re.I)
CHECK = re.compile(r"^_?assert_(?:verbose_)?(?:allclose|close|equal|almost_equal|array_equal)(?:_|$)")


def inventory(root):
    """Include embedded tests and numbered files, even when the name is not test_*.py."""
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if any(s.startswith(".") or s in ("benchmark", "benchmarks", "__pycache__") for s in rel.parts):
            continue
        try:
            tree = ast.parse(path.read_bytes())
        except (SyntaxError, ValueError) as e:
            yield str(rel), [], [], str(e)
            continue
        tests, kernels = [], []
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            decorators = [ast.unparse(d.func if isinstance(d, ast.Call) else d) for d in fn.decorator_list]
            if any(d in ("triton.jit", "jit") for d in decorators):
                line = min(d.lineno for d in fn.decorator_list)
                kernels.append(f"{rel}:{line}:{fn.name}")
            if (
                fn.name.startswith("test")
                and not PERF.search(fn.name)
                and not any(d.endswith(".perftest") for d in decorators)
            ):
                tests.append(fn.name)
        if tests or kernels:
            yield str(rel), tests, kernels, ""


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def append(path, data):
    with path.open("a", encoding="utf-8") as f:
        print(json.dumps(data, ensure_ascii=False), file=f)


def rows(path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


@lru_cache(None)
def numeric_lines(filename):
    tree = ast.parse(Path(filename).read_bytes())
    lines = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            expression = node.test
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("assertLess", "assertLessEqual", "assertTrue", "assertAlmostEqual", "assertEqual")
        ):
            expression = node
        else:
            continue
        if NUMERIC.search(ast.unparse(expression)):
            lines.add(node.lineno)
    return lines


class Tests:
    """Run each pytest item repeatedly with fresh fixtures, reporting every request separately."""

    def __init__(self, args, folder, sweep):
        self.args, self.folder, self.sweep = args, folder, sweep
        self.done = {}
        self.discovered = collections.defaultdict(dict)
        for row in rows(folder / "rows.jsonl"):
            self.done[row["node"], row["kernel"], row["config"]] = row["status"]
            self.discovered[row["node"]].update(row.get("discovered", {}))
        self.repo_prefix = str(args.root) + os.sep
        self.count = 0

    def trace(self, frame, event, arg):
        code = frame.f_code
        # Follow the test and its helpers. An assertion before the launch cannot validate its result.
        if event == "call" and self.sweep.launched and CHECK.match(code.co_name):
            self.sweep.checks.add(code.co_name)
        if code.co_filename.startswith(self.repo_prefix):
            if event == "line" and self.sweep.launched and frame.f_lineno in numeric_lines(code.co_filename):
                self.sweep.checks.add(f"assert@{Path(code.co_filename).name}:{frame.f_lineno}")
            return self.trace

    def pytest_runtest_call(self, item):
        sys.settrace(self.trace)

    def pytest_runtest_makereport(self, item, call):
        if call.when == "call":
            sys.settrace(None)
        if call.excinfo and call.excinfo.errisinstance(AssertionError):
            for frame, lineno in traceback.walk_tb(call.excinfo.value.__traceback__):
                code = frame.f_code
                if CHECK.match(code.co_name) or (
                    code.co_filename.startswith(self.repo_prefix) and lineno in numeric_lines(code.co_filename)
                ):
                    self.sweep.numeric_failure = True

    def execute(self, item, target, index, replay=None):
        import numpy as np
        import torch
        from _pytest.runner import runtestprotocol

        sweep = self.sweep
        row = dict(file=self.args.worker, node=item.nodeid, kernel=target, config=index)
        save(self.folder / "current.json", row)
        print(f"BEGIN {item.nodeid} {target or 'probe'} {index}", flush=True)
        random.seed(self.args.seed)
        np.random.seed(self.args.seed)
        torch.manual_seed(self.args.seed)
        torch.npu.manual_seed_all(self.args.seed)
        sweep.start(target, index, replay)
        started = time.monotonic()
        try:
            reports = runtestprotocol(item, log=False, nextitem=None)
        finally:
            sys.settrace(None)
            sweep.active = False
        try:
            torch.npu.synchronize()
        except Exception as exc:
            sweep.failure = "launch_error", str(exc)
        status, detail = verdict(reports, sweep)
        if detail:
            print(detail, flush=True)
        print(f"END {status}", flush=True)
        row.update(
            status=status,
            seconds=round(time.monotonic() - started, 4),
            detail=detail[-1200:],
            launches=sweep.launched,
            checks=sorted(sweep.checks),
            binaries=sweep.binaries,
            dynamic_fallback=sweep.fallback,
            companions=sweep.companions,
        )
        if target:
            extra = {k: v for k, v in sweep.entries.items() if k not in self.known}
            if extra:
                row["discovered"] = extra
                self.known.update(extra)
            append(self.folder / "rows.jsonl", row)
        else:
            row["entries"] = sweep.entries
            append(self.folder / "probes.jsonl", row)
        (self.folder / "current.json").unlink()
        return row

    def pytest_runtestloop(self, session):
        if session.testsfailed:
            return None
        seen = collections.Counter()
        for item in session.items:
            name = getattr(item, "originalname", None) or item.name.split("[")[0]
            if PERF.search(name) or item.get_closest_marker("perftest"):
                continue
            group = item.nodeid.split("[")[0]
            if self.args.cases_per_test and seen[group] >= self.args.cases_per_test:
                continue
            seen[group] += 1
            self.count += 1
            probe = self.execute(item, None, None)
            todo = dict(probe["entries"])
            for key, entry in self.discovered[item.nodeid].items():
                todo.setdefault(key, entry)
            self.known = set(todo)
            while todo:
                target = next(iter(todo))
                profile = todo.pop(target)
                candidates = [i for i in profile["ids"] if i in self.args.configs]
                print(f"REPS {item.nodeid} {target} {len(candidates)} / {len(profile['ids'])}", flush=True)
                for index in candidates:
                    identity = (item.nodeid, target, index)
                    if identity in self.done:
                        continue
                    trial = self.execute(item, target, index, profile)
                    self.done[identity] = trial["status"]
                    # A previously overflowing first kernel may have hidden a later entry.
                    todo.update(trial.get("discovered", {}))
                # If the probe failed upstream, lock a verified request before testing later kernels.
                if probe["status"] != "probed":
                    for index in candidates:
                        if self.done.get((item.nodeid, target, index)) in ("passed", "passed_fallback"):
                            self.sweep.companions[target] = index
                            break
        return True


def verdict(reports, sweep):
    failure = next((r for r in reports if r.failed), None)
    skip = next((r for r in reports if r.skipped or hasattr(r, "wasxfail")), None)
    if sweep.failure:
        return sweep.failure
    if failure:
        detail = failure.longreprtext
        numeric = failure.when == "call" and sweep.launched and sweep.numeric_failure
        return ("incorrect" if numeric else "test_failed"), detail
    if skip:
        return "skipped", str(skip.longrepr)
    if not sweep.target:
        return ("probed" if sweep.entries else "no_kernel"), ""
    if not sweep.launched:
        return "no_kernel", ""
    if sweep.call_index != len(sweep.target_calls) or sweep.launched != sum(sweep.target_calls):
        return "unverified", "Target call count changed between the probe and replay"
    if not sweep.checks:
        return "unverified", "No recognized numerical assertion after the target launch"
    return ("passed_fallback" if sweep.fallback else "passed"), ""


def worker(args, folder):
    path = args.root / args.worker
    repo = args.root / Path(args.worker).parts[0] if path.parent != args.root else args.root
    sys.path[:0] = [str(path.parent), str(repo / "src"), str(repo / "src/kernels"), str(repo)]
    import pytest

    check_environment()
    plugin = Tests(args, folder, Sweep(args.root, args.tiling))
    flags = ["-q", "-s", "--tb=short", "--disable-warnings", "-p", "no:cacheprovider", str(path)]
    if args.keyword:
        flags.extend(["-k", args.keyword])
    rc = pytest.main(flags + args.pytest_arg, plugins=[plugin])
    print(f"Replayed {plugin.count} pytest item(s), results are recorded separately in rows.jsonl.", flush=True)
    if rc == 0 and not plugin.count:
        return 5
    return int(rc)


def supervise(args, rel, folder):
    folder.mkdir(exist_ok=True)
    current = folder / "current.json"
    if (folder / "complete").exists():
        return
    (folder / "error.json").unlink(missing_ok=True)
    (folder / "current.json").unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="a5-test-") as tmp, (folder / "test.log").open("a") as log:
        env = dict(os.environ, TRITON_CACHE_DIR=str(Path(tmp) / "cache"), PYTHONHASHSEED=str(args.seed))
        cmd = [
            sys.executable,
            str(HERE),
            *sys.argv[1:],
            "--worker",
            rel,
            "--root",
            str(args.root),
            "--out",
            str(args.out),
        ]
        process = subprocess.Popen(cmd, cwd=tmp, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        start = time.time()
        timed_out = False
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        start = current.stat().st_mtime
                    except FileNotFoundError:
                        start = max(start, os.fstat(log.fileno()).st_mtime)
                    if time.time() - start > args.timeout:
                        timed_out = True
                        break
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if process.returncode == 0:
            (folder / "complete").touch()
            return
        reason = (
            "timeout" if timed_out else {2: "collection_failed", 5: "no_tests"}.get(process.returncode, "worker_error")
        )
        if current.exists():
            row = json.loads(current.read_text())
            row.update(status=reason, detail=f"worker exit {process.returncode}")
            if row["kernel"]:
                append(folder / "rows.jsonl", row)
            current.unlink()
        save(folder / "error.json", dict(file=rel, status=reason, code=process.returncode))
        print(f"  {reason} — {folder / 'test.log'}", flush=True)


def folder_for(out, rel):
    return out / "files" / hashlib.sha256(rel.encode()).hexdigest()[:16]


def selection_report(args, entries):
    counts = collections.Counter()
    allowed = set(args.configs)
    with (args.out / "selection.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow([
            "node", "kernel", "specialization", "core", "static", "eligible", "merged", "representatives",
            "selected_ids", "status", "adapter_calls", "adapter_failures", "detail",
        ])
        for (node, kernel), entry in entries.items():
            for fingerprint, plan in entry["profiles"].items():
                selected = [i for i in plan["ids"] if i in allowed]
                if plan.get("error") or plan.get("adapter_failures"):
                    status = "planning_error"
                elif not plan["ids"]:
                    status = "no_representative"
                else:
                    status = "selected" if selected else "filtered_by_id"
                counts[status] += 1
                writer.writerow([
                    node, kernel, fingerprint, plan.get("core"), plan.get("static"), plan.get("eligible"),
                    plan.get("merged"), len(plan["ids"]), json.dumps(selected), status, plan.get("adapter_calls"),
                    plan.get("adapter_failures"), plan.get("error") or json.dumps(plan["rejected"]),
                ])
    return counts


def report(args, files, kernels):
    totals, probes = collections.Counter(), collections.Counter()
    failures, exercised, verified = [], set(), set()
    entries = {}
    per_kernel = collections.defaultdict(collections.Counter)
    with (args.out / "results.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "file",
                "node",
                "kernel",
                "config",
                "status",
                "seconds",
                "launches",
                "dynamic_fallback",
                "requested",
                "checks",
                "detail",
                "log",
            ]
        )
        for rel in files:
            folder = folder_for(args.out, rel)
            if not (folder / "complete").exists():
                failures.append(rel)
            last = {r["node"]: r for r in rows(folder / "probes.jsonl")}
            probes.update(r["status"] for r in last.values())
            for node, probe in last.items():
                for kernel, entry in probe["entries"].items():
                    entries[node, kernel] = entry
            for row in rows(folder / "rows.jsonl"):
                for kernel, entry in row.get("discovered", {}).items():
                    entries.setdefault((row["node"], kernel), entry)
                totals[row["status"]] += 1
                per_kernel[row["kernel"]][row["status"]] += 1
                exercised.add(row["kernel"])
                if row["status"] in ("passed", "passed_fallback"):
                    verified.add(row["kernel"])
                writer.writerow(
                    [
                        row.get(k)
                        for k in (
                            "file",
                            "node",
                            "kernel",
                            "config",
                            "status",
                            "seconds",
                            "launches",
                            "dynamic_fallback",
                        )
                    ]
                    + [
                        json.dumps(CONFIGS[row["config"]]),
                        ",".join(row.get("checks", [])),
                        row["detail"],
                        str(folder.relative_to(args.out) / "test.log"),
                    ]
                )
    with (args.out / "coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["definition", "attempted", "has_passing_case", *sorted(totals)])
        for key in sorted(set(kernels) | exercised):
            writer.writerow([key, key in exercised, key in verified, *(per_kernel[key][s] for s in sorted(totals))])
    selection = selection_report(args, entries)
    summary = dict(
        selection=selection,
        results=totals,
        probes=probes,
        kernels_attempted=len(exercised),
        kernels_with_pass=len(verified),
        incomplete_files=failures,
    )
    save(args.out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(
        bool(
            failures
            or selection["planning_error"]
            or not verified
            or exercised - verified
            or set(totals) - {"passed", "passed_fallback", "ub_overflow", "compile_failed", "skipped"}
        )
    )


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("kernels"), help="parent of kernel repositories")
    p.add_argument("--out", type=Path, default=Path("a5-representative-results"))
    p.add_argument("--list", action="store_true", help="offline source inventory, no NPU required")
    p.add_argument("--match", default="", help="substring of the relative test file path")
    p.add_argument("-k", "--keyword", help="pytest -k expression")
    p.add_argument("--cases-per-test", type=int, default=0, help="0 runs every pytest parameterization")
    p.add_argument("--configs", default="", help="restrict post-merge representatives to these global IDs")
    p.add_argument("--tiling", type=int, default=0, help="fixed index among the original pruned autotune tilings")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=int, default=600, help="seconds per probe or replay")
    p.add_argument("--pytest-arg", action="append", default=[])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report", action="store_true", help="rebuild reports from an existing output directory")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    args = p.parse_args()
    args.root, args.out = args.root.resolve(), args.out.resolve()
    args.configs = sorted(set(map(int, args.configs.split(",")))) if args.configs else list(ALL)
    if not set(args.configs) <= set(ALL) or min(args.tiling, args.cases_per_test) < 0 or args.timeout <= 0:
        p.error("invalid config, tiling, sample count or timeout")
    return args


def main():
    args = parse_args()
    os.environ.pop("TRITON_ENABLE_UBTUNER", None)
    os.environ.pop("PYTEST_ADDOPTS", None)
    if args.worker:
        return worker(args, folder_for(args.out, args.worker))
    manifest = args.out / "manifest.json"
    if args.report:
        saved = json.loads(manifest.read_text())
        if saved["settings"].get("selection") != SELECTION:
            raise SystemExit("Expected results from a representative sweep.")
        args.configs = saved["settings"]["configs"]
        return report(args, saved["files"], saved["kernels"])
    if not args.root.is_dir():
        raise SystemExit(f"Cannot find kernels root: {args.root}")
    listing = list(inventory(args.root))
    files = [rel for rel, tests, _, err in listing if tests and args.match in rel]
    kernels = [k for _, _, names, _ in listing for k in names]
    if not files:
        raise SystemExit("No matching test files")
    args.out.mkdir(parents=True, exist_ok=True)
    if manifest.exists() and (args.list or not args.resume):
        raise SystemExit("Results already exist. Use --resume or a new --out directory.")
    save(args.out / "inventory.json", listing)
    save(args.out / "configs.json", dict(enumerate(CONFIGS)))
    print(f"{len(files)} test files, {len(kernels)} JIT definitions across the source tree", flush=True)
    if args.list:
        print(*files, sep="\n")
        return 0
    sources = hashlib.sha256()
    for path in sorted(args.root.rglob("*.py")):
        sources.update(str(path.relative_to(args.root)).encode())
        sources.update(path.read_bytes())
    settings = dict(
        selection=SELECTION,
        root=str(args.root),
        sources=sources.hexdigest(),
        files=files,
        configs=args.configs,
        keyword=args.keyword,
        seed=args.seed,
        tiling=args.tiling,
        cases_per_test=args.cases_per_test,
        pytest_arg=args.pytest_arg,
    )
    if manifest.exists() and json.loads(manifest.read_text())["settings"] != settings:
        raise SystemExit("Different inputs or options. Use another --out directory.")
    # The controller never initializes an NPU context or reserves device memory.
    preflight = "import json, sweep; print('A5_ENV=' + json.dumps(sweep.check_environment()))"
    result = subprocess.run([sys.executable, "-c", preflight], cwd=HERE.parent, text=True, stdout=subprocess.PIPE)
    if result.returncode:
        raise SystemExit("A5 preflight failed. Check the Ascend Python environment and compiler.")
    environment = json.loads(next(s[7:] for s in result.stdout.splitlines() if s.startswith("A5_ENV=")))
    print(environment, flush=True)
    if manifest.exists() and json.loads(manifest.read_text())["environment"] != environment:
        raise SystemExit("Different backend or target. Use another --out directory.")
    save(manifest, dict(files=files, kernels=kernels, settings=settings, environment=environment))
    (args.out / "files").mkdir(exist_ok=True)
    try:
        for pos, rel in enumerate(files, 1):
            folder = folder_for(args.out, rel)
            print(f"[{pos}/{len(files)}] {rel}  {folder / 'test.log'}", flush=True)
            supervise(args, rel, folder)
            print(dict(collections.Counter(r["status"] for r in rows(folder / "rows.jsonl"))), flush=True)
    finally:
        rc = report(args, files, kernels)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
