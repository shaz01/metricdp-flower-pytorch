"""E2 (v7): repair (b), the private median, at matched accuracy. Pre-registration: ``STATE.md`` in this folder.

Reuses ``results/cia_v5/dispersion_inflation/head.py`` unchanged (jobs, ``execute``, ``load``, ``median_parameters``)
and routes the output of new runs to this folder. CPU only. Subcommands: ``repro``, ``run``, ``analyze``.

    ~/cia-laptop/v6/uvw.sh <worktree> python -m results.cia_v7.e2_repair_b.run_e2 analyze
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from experiments.frozen_head import formal_cia as fc
from results.cia_v5.dispersion_inflation import head

HERE = Path(__file__).resolve().parent
E2_RUNS = HERE / "results" / "head_runs"
COMMITTED_ANALYSIS = head.HERE / "head_analysis.json"
NEW_LEVELS = (1.5, 6.0, 8.0)
E2_ARMS = ("pmed", "pmedinf")
MARGIN = 0.03
PRIMARY = (("pmed", "gdp"), ("pmedinf", "gdp"))
SECONDARY = (("pmedinf", "pmed"), ("pmed", "mp"))
FALLBACK = {1.5: 2.0, 6.0: 4.0}  # STATE.md: nearest committed level in log mu, used only if selection has no entry
TOL_REPRO, TOL_ANALYSIS = 1e-6, 1e-9
MAX_FAILURES = 6

_selection = fc.selection


def selection_with_fallback(clients: int, mechanism: str, level: float) -> dict:
    """``formal_cia.selection``; where it has no entry (KeyError) the STATE.md fallback level's selection."""
    try:
        return _selection(clients, mechanism, level)
    except KeyError:
        if float(level) not in FALLBACK:
            raise
        return _selection(clients, mechanism, FALLBACK[float(level)])


fc.selection = selection_with_fallback  # head.execute / head.median_parameters look it up at call time


@dataclass(frozen=True)
class RoutedJob(head.Job):
    root: str = str(E2_RUNS)

    @property
    def path(self) -> Path:
        return Path(self.root) / f"{self.config}_n{head.CLIENTS}_r{self.replicate:02d}.json"


def _stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _log(path: str | None, line: str) -> None:
    if path:
        with open(path, "a") as handle:
            handle.write(f"{_stamp()} {line}\n")


def work(job: RoutedJob, log: str | None) -> tuple[bool, str]:
    """Run one job in a worker process; never raises. Returns (ok, message)."""
    if job.path.exists():
        return True, f"skip {job.config} r{job.replicate}"
    _log(log, f"start {job.config} rep={job.replicate} pid={os.getpid()}")
    t0 = time.time()
    try:
        message = head.execute(job)
    except Exception as error:  # noqa: BLE001 - reported, counted by the caller
        _log(log, f"fail {job.config} rep={job.replicate} seconds={time.time() - t0:.1f} error={type(error).__name__}: {error}")
        return False, f"FAIL {job.config} r{job.replicate} {type(error).__name__}: {error}"
    _log(log, f"end {job.config} rep={job.replicate} seconds={time.time() - t0:.1f} {message}")
    return True, message


def parse_range(text: str) -> range:
    lo, _, hi = text.partition("-")
    return range(int(lo), int(hi or lo) + 1)


# ---------------------------------------------------------------------------------------------- repro

def repro(out: Path) -> bool:
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for arm in E2_ARMS:
        job = RoutedJob(arm, 2.0, 0, root=str(out))
        print(work(job, None)[1], flush=True)
        new = json.loads(job.path.read_text())
        old = json.loads((head.RUNS / job.path.name).read_text())
        acc = abs(new["final_server_test"] - old["final_server_test"])
        loss = float(np.max(np.abs(np.array(new["shadow_losses"], float) - np.array(old["shadow_losses"], float))))
        good = acc <= TOL_REPRO and loss <= TOL_REPRO
        ok &= good
        print(f"{arm}-mu2 r00: |d final accuracy| {acc:.3g}, max |d shadow loss| {loss:.3g} -> {'PASS' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------------------------------------- run

def run(args) -> int:
    E2_RUNS.mkdir(parents=True, exist_ok=True)
    pending = [RoutedJob(a, lv, j) for lv in args.levels for a in args.arms for j in parse_range(args.replicates)]
    pending = [j for j in pending if not j.path.exists()]
    print(json.dumps({"pending": len(pending), "workers": args.workers}), flush=True)
    if args.dry_run:
        for j in pending[:5]:
            print(j.config, j.replicate, j.path)
        return 0
    failures_file = Path(args.failures_file) if args.failures_file else None
    start, failed, queue = time.time(), 0, list(reversed(pending))

    def allowed() -> str | None:
        if args.stop_file and Path(args.stop_file).exists():
            return "stop file present"
        if args.budget_seconds is not None and time.time() - start >= args.budget_seconds:
            return "time budget reached"
        total = failed + (int(failures_file.read_text() or 0) if failures_file and failures_file.exists() else 0)
        if total >= MAX_FAILURES:
            return f"{total} failures"
        return None

    why = None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        live = set()
        while queue or live:
            while queue and len(live) < args.workers and (why := allowed()) is None:
                live.add(pool.submit(work, queue.pop(), args.log))
            if why and queue:
                _log(args.log, f"no new work: {why}; {len(queue)} jobs left")
                print(f"no new work: {why}; {len(queue)} jobs left", flush=True)
                queue.clear()
            if not live:
                break
            done, live = wait(live, return_when=FIRST_COMPLETED)
            for f in done:
                ok, message = f.result()
                print(message, flush=True)
                if not ok:
                    failed += 1
                    if failures_file:
                        count = int(failures_file.read_text() or 0) if failures_file.exists() else 0
                        failures_file.write_text(f"{count + 1}\n")
    print(json.dumps({"failed": failed, "stopped": why}), flush=True)
    return 3 if failed else (4 if why else 0)


# ---------------------------------------------------------------------------------------------- analysis

def verdict(cell: dict) -> str:
    low, high = cell["low"], cell["high"]
    if cell["testability"] != "testable" or math.isnan(low) or math.isnan(high):
        return "not testable"
    if low >= -MARGIN and high <= MARGIN:
        return "equivalent"
    if low > 0:
        return "leaks more"
    if high < 0:
        return "leaks less"
    return "inconclusive"


def collect(allow_partial: bool, new_levels=NEW_LEVELS) -> tuple[dict, dict]:
    """(data, missing): P5 and committed head runs, plus the E2 runs of every complete new level."""
    from experiments.cia.audit_attacks import roc_auc

    published = round(float(roc_auc(head.load("gdp-mu2", head.P5_RUNS)["scores"].ravel(),
                                    head.load("gdp-mu2", head.P5_RUNS)["member"].ravel())), 3)
    if published != 0.639:
        raise SystemExit(f"P5 reproduction failed: {published}")
    data = {"vanilla": head.load("vanilla", head.P5_RUNS)}
    for lv in head.LEVELS:
        for m in ("gdp", "mp"):
            data[f"{m}-mu{lv:g}"] = head.load(f"{m}-mu{lv:g}", head.P5_RUNS)
        for a in E2_ARMS:
            data[f"{a}-mu{lv:g}"] = head.load(f"{a}-mu{lv:g}")
    missing = {}
    for lv in new_levels:
        for a in E2_ARMS:
            try:
                data[f"{a}-mu{lv:g}"] = head.load(f"{a}-mu{lv:g}", E2_RUNS)
            except ValueError as error:
                missing[f"{a}-mu{lv:g}"] = str(error)
    if missing and not allow_partial:
        raise SystemExit(f"incomplete E2 levels (use --allow-partial): {missing}")
    return data, missing


def curve(data: dict, prefix: str) -> list:
    levels = sorted({float(k.split("-mu")[1]) for k in data if k.startswith(f"{prefix}-mu")})
    return [fc.Point(data[f"{prefix}-mu{lv:g}"]["scores"], data[f"{prefix}-mu{lv:g}"]["member"],
                     data[f"{prefix}-mu{lv:g}"]["accuracy"]) for lv in levels] + \
        [fc.Point(data["vanilla"]["scores"], data["vanilla"]["member"], data["vanilla"]["accuracy"])]


def matched_cells(data: dict, pairs, with_tpr: bool) -> dict:
    cells = {}
    for t in head.TARGETS:
        for a, b in pairs:
            r = fc.matched(curve(data, a), curve(data, b), t, resamples=500)
            cell = {"testability": r["testability"], "mechanism_auc": r["mechanism_auc"],
                    "reference_auc": r["reference_auc"], **r["gate"], "two_way": r["two_way"]}
            cell["verdict"] = verdict(cell)
            if with_tpr:
                from results.cia_v4.paper.build_tables import matched_metric, tpr

                d = matched_metric(curve(data, a), curve(data, b), t, tpr(0.05))
                cell["tpr_5pct"] = {k: d[k] for k in ("estimate", "low", "high", "mechanism", "reference")}
            cells[f"{t:.3f}|{a}-{b}"] = cell
    return cells


def same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= TOL_ANALYSIS


def reproduction_check() -> dict:
    """E2's analysis path on committed levels only against head_analysis.json (matched_vs_gdp, pmed and pmedinf)."""
    data, _ = collect(allow_partial=True, new_levels=())
    cells = matched_cells(data, PRIMARY, with_tpr=False)
    committed = json.loads(COMMITTED_ANALYSIS.read_text())["matched_vs_gdp"]
    rows, ok = {}, True
    for key, cell in cells.items():
        ref = committed[key]
        diffs = {k: abs(cell[k] - ref[k]) if not (math.isnan(cell[k]) and math.isnan(ref[k])) else 0.0
                 for k in ("estimate", "low", "high")}
        good = all(same(cell[k], ref[k]) for k in diffs) and cell["testability"] == ref["testability"]
        ok &= good
        rows[key] = {"estimate": cell["estimate"], "low": cell["low"], "high": cell["high"],
                     "committed": {k: ref[k] for k in diffs}, "max_abs_diff": max(diffs.values()), "match": good}
    return {"ok": ok, "tolerance": TOL_ANALYSIS, "cells": rows}


def analyze(allow_partial: bool) -> dict:
    check = reproduction_check()
    print(json.dumps(check, indent=1, default=float))
    if not check["ok"]:
        raise SystemExit("reproduction of head_analysis.json failed: no E2 result is reported")
    data, missing = collect(allow_partial)
    primary = matched_cells(data, PRIMARY, with_tpr=True)
    secondary = matched_cells(data, SECONDARY, with_tpr=False)
    levels = {c: {"accuracy": float(d["accuracy"].mean())} for c, d in data.items()
              if c.startswith(("pmed", "pmedinf"))}
    out = {"reproduction_check": check, "complete": not missing, "missing": missing,
           "levels_used": {a: sorted(float(k.split("-mu")[1]) for k in data if k.startswith(f"{a}-mu"))
                           for a in ("gdp", "mp", *E2_ARMS)},
           "accuracy": levels, "margin": MARGIN, "primary": primary, "secondary": secondary}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    for group in (primary, secondary):
        for k, v in group.items():
            print(f"{k:22s} {v['testability']:12s} {v['estimate']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}] {v['verdict']}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("repro")
    p.add_argument("--out", type=Path, default=Path("~/cia-laptop/v7/e2_repro").expanduser())
    p = sub.add_parser("run")
    p.add_argument("--levels", type=float, nargs="+", default=list(NEW_LEVELS))
    p.add_argument("--arms", nargs="+", default=list(E2_ARMS), choices=E2_ARMS)
    p.add_argument("--replicates", default=f"0-{head.REPLICATES - 1}")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--log")
    p.add_argument("--stop-file")
    p.add_argument("--failures-file")
    p.add_argument("--budget-seconds", type=float)
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("analyze")
    p.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.command == "repro":
        raise SystemExit(0 if repro(args.out) else 1)
    if args.command == "run":
        raise SystemExit(run(args))
    analyze(args.allow_partial)


if __name__ == "__main__":
    main()
