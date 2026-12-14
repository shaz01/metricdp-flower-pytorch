"""E3 (v7): the exclusion filter (drop only the flagged client) and the sub-threshold attacker. Pre-registration: ``STATE.md``.

Reuses ``results/cia_v6/attack/fed_size.py`` (jobs, ``execute``, ``load``) and routes the output of new runs to
``runs_mu{8,2}/``. ``fed_size`` reads its level (``LEVEL``, ``RUNS``) at import; here both are set together per job
(``use_level``; ``execute``, ``fc.selection`` and ``fc.noise_multiplier`` read ``LEVEL`` at call time, ``median_parameters``
is not used by these arms). CPU only. Subcommands: ``repro``, ``run``, ``analyze``.

    ~/cia-laptop/v6/uvw.sh <worktree> python -m results.cia_v7.e3_exclusion.run_e3 analyze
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

from results.cia_v6.attack import fed_size

HERE = Path(__file__).resolve().parent
COMMITTED_ROOT = fed_size.HERE
EXCLUSION_K = 3.0
SUB_LIMIT = 0.95 * EXCLUSION_K
NEW_ARMS = ("mpexcl3", "mpinf10excl3", "mpsubexcl3")
CELLS = {8.0: (6, 12, 24, 48), 2.0: (12, 24, 48)}
MARGIN = 0.03
NOISE_RATIO_STOP = 0.9
TOL_REPRO, TOL_ANALYSIS = 1e-12, 1e-9
MAX_FAILURES = 6
_original_options_for = fed_size.options_for


def committed_dir(level: float) -> Path:
    return COMMITTED_ROOT / ("fed_size" if level == 8.0 else f"fed_size_mu{level:g}")


def new_dir(level: float) -> Path:
    return HERE / f"runs_mu{level:g}"


def use_level(level: float, root: Path) -> None:
    fed_size.LEVEL, fed_size.RUNS = float(level), Path(root)


def options_for(arm: str, n: int, client_seed: int) -> tuple[dict, str]:
    """``fed_size.options_for`` plus the three E3 arms (same attacker client and adversary seed)."""
    attacker = n - 1
    seed = int(np.random.SeedSequence([client_seed, 7]).generate_state(1)[0])
    if arm == "mpexcl3":
        return {"calibration": "metric", "exclusion_filter": EXCLUSION_K}, "mp"
    if arm == "mpinf10excl3":
        return {"calibration": "metric", "exclusion_filter": EXCLUSION_K,
                "adversary": {"clients": [attacker], "lambda": 10.0, "mode": "always", "seed": seed}}, "mp"
    if arm == "mpsubexcl3":
        return {"calibration": "metric", "exclusion_filter": EXCLUSION_K,
                "adversary": {"clients": [attacker], "mode": "adaptive-exclusion", "limit": SUB_LIMIT, "seed": seed}}, "mp"
    return _original_options_for(arm, n, client_seed)


fed_size.options_for = options_for  # fed_size.execute looks it up at call time


@dataclass(frozen=True)
class E3Job(fed_size.Job):
    level: float = 8.0
    root: str = ""

    @property
    def path(self) -> Path:
        return (Path(self.root) if self.root else new_dir(self.level)) / f"n{self.n}_{self.arm}_r{self.replicate:03d}.json"


def _stamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _log(path: str | None, line: str) -> None:
    if path:
        with open(path, "a") as handle:
            handle.write(f"{_stamp()} {line}\n")


def work(job: E3Job, log: str | None) -> tuple[bool, str]:
    """Run one job in a worker process; never raises. Returns (ok, message)."""
    if job.path.exists():
        return True, f"skip mu{job.level:g} n{job.n} {job.arm} r{job.replicate}"
    use_level(job.level, job.path.parent)
    tag = f"mu{job.level:g} n{job.n} {job.arm} rep={job.replicate}"
    _log(log, f"start {tag} pid={os.getpid()}")
    t0 = time.time()
    try:
        message = fed_size.execute(job)
    except Exception as error:  # noqa: BLE001 - reported, counted by the caller
        _log(log, f"fail {tag} seconds={time.time() - t0:.1f} error={type(error).__name__}: {error}")
        return False, f"FAIL {tag} {type(error).__name__}: {error}"
    _log(log, f"end {tag} seconds={time.time() - t0:.1f} {message}")
    return True, message


def parse_range(text: str) -> range:
    lo, _, hi = text.partition("-")
    return range(int(lo), int(hi or lo) + 1)


# ---------------------------------------------------------------------------------------------- repro

def repro(out: Path) -> bool:
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for level in (8.0, 2.0):
        for arm in ("mp", "mpinf10"):
            job = E3Job(12, arm, 0, level=level, root=str(out / f"mu{level:g}"))
            Path(job.root).mkdir(parents=True, exist_ok=True)
            print(work(job, None)[1], flush=True)
            new = json.loads(job.path.read_text())
            old = json.loads((committed_dir(level) / job.path.name).read_text())
            acc = abs(new["final_server_test"] - old["final_server_test"])
            loss = float(np.max(np.abs(np.array(new["shadow_losses"], float) - np.array(old["shadow_losses"], float))))
            good = acc <= TOL_REPRO and loss <= TOL_REPRO
            ok &= good
            print(f"mu{level:g} {arm} n12 r000: |d final accuracy| {acc:.3g}, max |d shadow loss| {loss:.3g} -> {'PASS' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------------------------------------- run

def run(args) -> int:
    root = new_dir(args.level)
    root.mkdir(parents=True, exist_ok=True)
    pending = [E3Job(n, a, j, level=args.level) for j in parse_range(args.replicates) for n in args.n for a in args.arms]
    pending = [j for j in pending if not j.path.exists()]
    print(json.dumps({"pending": len(pending), "workers": args.workers}), flush=True)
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

def verdict(low: float, high: float) -> str:
    """STATE.md: equivalent if the interval lies inside +/-MARGIN (checked first), leaks more / less if it excludes 0, else inconclusive."""
    if math.isnan(low) or math.isnan(high):
        return "not testable"
    if low >= -MARGIN and high <= MARGIN:
        return "equivalent"
    if low > 0:
        return "leaks more"
    if high < 0:
        return "leaks less"
    return "inconclusive"


def load_from(root: Path, n: int, arm: str, replicates: int) -> dict:
    saved = fed_size.RUNS
    fed_size.RUNS = Path(root)
    try:
        return fed_size.load(n, arm, replicates)
    finally:
        fed_size.RUNS = saved


def present(root: Path, n: int, arm: str) -> int:
    """Number of contiguous replicates r000.. present."""
    count = 0
    while (Path(root) / f"n{n}_{arm}_r{count:03d}.json").exists():
        count += 1
    return count


def exclusion_stats(root: Path, n: int, arm: str, replicates: int) -> dict:
    """M1: shares of rounds (mean over runs) with the attacker excluded, >= 1 honest client excluded, rejected."""
    attacker, honest, rejected = [], [], []
    for j in range(replicates):
        r = json.loads((Path(root) / f"n{n}_{arm}_r{j:03d}.json").read_text())
        ex = r["excluded_by_round"]
        attacker.append(np.mean([(n - 1) in e for e in ex]))
        honest.append(np.mean([any(c != n - 1 for c in e) for e in ex]))
        rejected.append(np.mean(r["filtered_by_round"]))
    return {"attacker_excluded_share": float(np.mean(attacker)), "honest_excluded_share": float(np.mean(honest)),
            "rejected_share": float(np.mean(rejected))}


def committed_reproduction_check() -> dict:
    """AUC and ``minus_mp`` of committed mp / mpinf10 from this module's code path against the committed analysis JSONs."""
    from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, pair_jackknife_difference, roc_auc

    rows, ok = {}, True
    for level, cells in CELLS.items():
        name = "fed_size_analysis.json" if level == 8.0 else f"fed_size_analysis_mu{level:g}.json"
        ref = json.loads((COMMITTED_ROOT / name).read_text())["by_n"]
        for n in cells:
            if str(n) not in ref or "mpinf10" not in ref[str(n)]:
                continue
            mp = load_from(committed_dir(level), n, "mp", fed_size.REPLICATES)
            inf = load_from(committed_dir(level), n, "mpinf10", fed_size.REPLICATES)
            iv = pair_jackknife(inf["scores"], inf["member"], roc_auc, level=GATE_LEVEL)
            md = pair_jackknife_difference(inf["scores"], inf["member"], mp["scores"], mp["member"], roc_auc, level=GATE_LEVEL)
            got = {"auc": [iv.estimate, iv.low, iv.high], "minus_mp": [md.estimate, md.low, md.high]}
            diff = max(abs(a - b) for k in got for a, b in zip(got[k], ref[str(n)]["mpinf10"][k]))
            good = diff <= TOL_ANALYSIS
            ok &= good
            rows[f"mu{level:g}|n{n}"] = {"max_abs_diff": diff, "match": good}
    return {"ok": ok and bool(rows), "tolerance": TOL_ANALYSIS, "cells": rows}


def analyze(allow_partial: bool) -> dict:
    from experiments.cia.audit_attacks import GATE_LEVEL, pair_jackknife, pair_jackknife_difference, roc_auc

    check = committed_reproduction_check()
    print(json.dumps(check, indent=1, default=float))
    if not check["ok"]:
        raise SystemExit("reproduction of the committed fed_size analysis failed: no E3 result is reported")

    def diff(a: dict, b: dict) -> dict:
        d = pair_jackknife_difference(a["scores"], a["member"], b["scores"], b["member"], roc_auc, level=GATE_LEVEL)
        return {"estimate": d.estimate, "low": d.low, "high": d.high, "verdict": verdict(d.low, d.high),
                "excludes_zero_above": bool(d.low > 0), "excludes_zero_below": bool(d.high < 0)}

    out = {"reproduction_check": check, "margin": MARGIN, "noise_ratio_stop": NOISE_RATIO_STOP, "level": GATE_LEVEL,
           "complete": True, "cells": {}}
    for level, cells in CELLS.items():
        for n in cells:
            key = f"mu{level:g}|n{n}"
            counts = [present(new_dir(level), n, a) for a in NEW_ARMS]
            committed_arms = ["mp", "mpinf10"] + (["mpadapt"] if level == 8.0 else [])
            counts += [present(committed_dir(level), n, a) for a in committed_arms]
            usable = min(counts + [fed_size.REPLICATES])
            usable -= usable % 2  # replicates come in complementary pairs
            if usable < fed_size.REPLICATES:
                out["complete"] = False
                if not allow_partial:
                    raise SystemExit(f"{key}: only {usable} of {fed_size.REPLICATES} replicates for every arm (use --allow-partial)")
            if usable == 0:
                continue
            d = {a: load_from(new_dir(level), n, a, usable) for a in NEW_ARMS}
            d.update({a: load_from(committed_dir(level), n, a, usable) for a in committed_arms})
            mp = d["mp"]

            def ratio(arm: str):
                x, y = d[arm]["mean_noise_std"], mp["mean_noise_std"]
                return x / y if y and x == x else None

            cell = {"replicates": usable, "interpreted_auc": level != 8.0, "arms": {}}
            for a, data in d.items():
                iv = pair_jackknife(data["scores"], data["member"], roc_auc, level=GATE_LEVEL)
                cell["arms"][a] = {"auc": [iv.estimate, iv.low, iv.high], "accuracy": float(data["accuracy"].mean()),
                                   "noise_ratio_vs_mp": ratio(a), "mean_noise_std": data["mean_noise_std"],
                                   "rejected_share_committed_filter": data["rejected_share"]}
                if a in NEW_ARMS:
                    cell["arms"][a]["m1"] = exclusion_stats(new_dir(level), n, a, usable)
            m2 = {**diff(d["mpinf10excl3"], mp), "noise_ratio": ratio("mpinf10excl3")}
            m2["stops_the_attack"] = bool(m2["verdict"] in ("equivalent", "leaks less") and m2["noise_ratio"] is not None
                                          and m2["noise_ratio"] >= NOISE_RATIO_STOP)
            m3 = {**diff(d["mpsubexcl3"], mp), "noise_ratio": ratio("mpsubexcl3"), "minus_mpexcl3": diff(d["mpsubexcl3"], d["mpexcl3"])}
            m4 = {**diff(d["mpexcl3"], mp), "accuracy_difference": float(d["mpexcl3"]["accuracy"].mean() - mp["accuracy"].mean())}
            cell.update({"M2_inf10_vs_mp": m2, "M3_sub_vs_mp": m3, "M4_cost_excl_vs_mp": m4})
            if level == 8.0:
                cell["descriptive_mpadapt_noise_ratio"] = ratio("mpadapt")
            out["cells"][key] = cell
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")
    star = lambda c, k: ("" if c["interpreted_auc"] else "*")  # noqa: E731 - mu 8 AUC verdicts are not interpreted
    print("cell      reps | M2 inf10-mp [verdict] nr stops | M3 sub-mp [verdict] nr | M4 dAUC acc | att/hon excl, rej (inf10 / sub / none)")
    for key, c in out["cells"].items():
        m2, m3, m4, a = c["M2_inf10_vs_mp"], c["M3_sub_vs_mp"], c["M4_cost_excl_vs_mp"], c["arms"]
        s = star(c, "")
        print(f"{key:9s} {c['replicates']:4d} | {m2['estimate']:+.3f} [{m2['verdict']}]{s} {m2['noise_ratio']:.3f} {m2['stops_the_attack']} | "
              f"{m3['estimate']:+.3f} [{m3['verdict']}]{s} {m3['noise_ratio']:.3f} | {m4['estimate']:+.3f} {m4['accuracy_difference']:+.4f} | "
              f"{a['mpinf10excl3']['m1']['attacker_excluded_share']:.2f}/{a['mpinf10excl3']['m1']['honest_excluded_share']:.3f}/{a['mpinf10excl3']['m1']['rejected_share']:.2f} "
              f"{a['mpsubexcl3']['m1']['attacker_excluded_share']:.2f}/{a['mpsubexcl3']['m1']['honest_excluded_share']:.3f}/{a['mpsubexcl3']['m1']['rejected_share']:.2f} "
              f"{a['mpexcl3']['m1']['honest_excluded_share']:.3f}/{a['mpexcl3']['m1']['rejected_share']:.2f}")
    print("* mu 8 AUC verdicts are reported, not interpreted (committed mp AUC near saturation); the noise ratio is the measure.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("repro")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--level", type=float, required=True, choices=sorted(CELLS))
    p.add_argument("--n", type=int, nargs="+", required=True)
    p.add_argument("--arms", nargs="+", default=list(NEW_ARMS), choices=NEW_ARMS)
    p.add_argument("--replicates", default=f"0-{fed_size.REPLICATES - 1}")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--log")
    p.add_argument("--stop-file")
    p.add_argument("--failures-file")
    p.add_argument("--budget-seconds", type=float)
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
