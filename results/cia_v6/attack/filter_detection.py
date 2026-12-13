"""A1 item 14(a), EuroSAT part: the server filter "flag the round if d_t exceeds k x the median pairwise distance" scored as a detector
on committed distance diagnostics (STATE.md, log 2026-12-09). The server-side statistic uses all pairwise distances (no knowledge of who
is honest). Detection = share of attacked rounds flagged; false alarm = share of unattacked rounds flagged (twin runs).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.filter_detection
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from results.cia_v4.every_round import analyze as q1
from results.cia_v5.dispersion_inflation import eurosat as x1
from results.cia_v5.dispersion_inflation.predict import run_files

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
KS = (2, 3, 4, 5)
# config -> (root, kind); kind: "attack" (every round), "alt" (every other round), "clean"
SETS = {"x1-mp-r2x-inf10 (lambda 10)": (x1.RESULTS, "x1-mp-r2x-inf10", "attack"),
        "x1-mp-r4x-inf10 (lambda 10)": (x1.RESULTS, "x1-mp-r4x-inf10", "attack"),
        "a1-stealth-r2x (lambda 2)": (RESULTS, "a1-stealth-r2x", "attack"),
        "a1-stealth-r4x (lambda 2)": (RESULTS, "a1-stealth-r4x", "attack"),
        "a1-stealthalt-r2x (lambda 2, alternate)": (RESULTS, "a1-stealthalt-r2x", "alt"),
        "p3-mp-r2x (unattacked)": (q1.P3_RESULTS, "p3-mp-r2x", "clean"),
        "q1-mp-r4x (unattacked)": (q1.RESULTS, "q1-mp-r4x", "clean")}


def round_ratios(run: dict) -> np.ndarray:
    out = []
    tm = run["train_metrics"]
    for r in sorted(tm, key=int):
        d = np.array(tm[r]["metric-dp-pairwise-distances"], dtype=float)
        out.append(d.max() / np.median(d))
    return np.array(out)


def analyze() -> dict:
    out = {"ks": KS, "sets": {}}
    for name, (root, config, kind) in SETS.items():
        ratios = np.array([round_ratios(r) for r in run_files(Path(root), config)])  # (runs, rounds)
        entry = {"runs": len(ratios), "rounds": ratios.shape[1], "median_ratio": float(np.median(ratios)),
                 "p95_ratio": float(np.quantile(ratios, 0.95)), "max_ratio": float(ratios.max())}
        for k in KS:
            flagged = ratios > k
            entry[f"k{k}"] = {"flag_rate": float(flagged.mean()), "runs_with_any_flag": int(flagged.any(axis=1).sum())}
            if kind == "alt":
                entry[f"k{k}"].update({"flag_rate_even_positions": float(flagged[:, 0::2].mean()),
                                       "flag_rate_odd_positions": float(flagged[:, 1::2].mean())})
        out["sets"][name] = {"kind": kind, **entry}
    (HERE / "filter_detection.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    o = analyze()
    for n, e in o["sets"].items():
        print(f"{n:44s} median {e['median_ratio']:.2f} p95 {e['p95_ratio']:.2f} max {e['max_ratio']:.2f} "
              + " ".join(f"k{k}:{e[f'k{k}']['flag_rate']:.3f}" for k in KS))
