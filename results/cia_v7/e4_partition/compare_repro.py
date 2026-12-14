"""E4 check 1: compare a retrained run with the committed one (STATE.md).

    python compare_repro.py <committed results dir> <retrained results dir>

Compares, per run folder present in the retrained directory, the final test accuracy, every per-checkpoint measurement
(shadow loss and accuracy, surrogate loss, test loss) and the per-round training metrics. Prints the maximum absolute
difference per quantity and PASS (all identical), PASS-1e-4 (largest difference <= 1e-4) or FAIL (exit code 1).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

MEASURED = ("test_loss", "test_accuracy", "shadow_loss", "shadow_accuracy", "surrogate_loss", "surrogate_accuracy")
TRAINING = ("train_loss", "train_loss_mean", "dp-update-norms-before-clipping", "per-client-train_loss",
            "dp-released-update-norm")


def flat(value):
    if isinstance(value, (list, tuple)):
        return [x for item in value for x in flat(item)]
    try:
        return [float(value)]
    except (TypeError, ValueError):
        return []


def compare(new_dir, old_dir):
    diffs = {}
    new_manifest = json.loads((new_dir / "manifest.json").read_text())
    name = new_manifest["run_name"]
    if json.loads((old_dir / "manifest.json").read_text())["run_name"] != name:
        raise SystemExit(f"{new_dir.name}: run names differ")
    new_rows = json.loads((new_dir / "measurements.json").read_text())
    old_rows = json.loads((old_dir / "measurements.json").read_text())
    if len(new_rows) != len(old_rows):
        raise SystemExit("measurement counts differ")
    for key in MEASURED:
        pairs = [(a[key], b[key]) for a, b in zip(new_rows, old_rows) if key in a and key in b]
        if pairs:
            diffs[key] = max(abs(x - y) for x, y in pairs)
    last = max(r["round"] for r in new_rows)
    final = lambda rows: [r["test_accuracy"] for r in rows if r["round"] == last][0]
    diffs["final_accuracy"] = abs(final(new_rows) - final(old_rows))
    new_run = json.loads((new_dir / f"{name}.json").read_text())["train_metrics"]
    old_run = json.loads((old_dir / f"{name}.json").read_text())["train_metrics"]
    for key in TRAINING:
        worst = None
        for round_number, metrics in new_run.items():
            if key in metrics and key in old_run.get(round_number, {}):
                a, b = flat(metrics[key]), flat(old_run[round_number][key])
                if len(a) != len(b):
                    raise SystemExit(f"{key} round {round_number}: lengths differ")
                for x, y in zip(a, b):
                    worst = abs(x - y) if worst is None else max(worst, abs(x - y))
        if worst is not None:
            diffs[key] = worst
    return diffs


def main():
    old, new = Path(sys.argv[1]), Path(sys.argv[2])
    folders = sorted(p.parent for p in new.glob("*/manifest.json"))
    if not folders:
        raise SystemExit(f"no retrained run under {new}")
    worst = 0.0
    for folder in folders:
        reference = old / folder.name
        if not (folder / "complete.json").exists() or not (reference / "complete.json").exists():
            raise SystemExit(f"{folder.name}: retrained or committed run incomplete")
        print(folder.name[:70])
        for key, value in compare(folder, reference).items():
            print(f"  max abs diff {key}: {value:.3e}")
            worst = max(worst, value)
    verdict = "PASS" if worst == 0 else "PASS-1e-4" if worst <= 1e-4 else "FAIL"
    print(f"worst {worst:.3e}: {verdict}")
    sys.exit(1 if verdict == "FAIL" else 0)


if __name__ == "__main__":
    main()
