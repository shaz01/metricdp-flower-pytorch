"""Check Part A of the v6 results handoff against the committed v6 reports.

    git fetch origin && python3 research/cia_roadmap_v6/handoff_v6/check_numbers.py

Every decimal quoted in Part A (the text between "# Part A: v6" and "# Part B") must occur in at least one of the v6
package reports, read with `git show origin/<branch>:<path>`. Part B is the v5 handoff verbatim and is checked by v5's own
`research/cia_roadmap_v5/handoff/check_numbers.py`. Writes `tables/handoff_v6_number_check.csv`; exits non-zero on any miss.
"""
from __future__ import annotations

import csv
import re
import subprocess
import sys
from pathlib import Path

V6 = Path(__file__).resolve().parents[1]
HANDOFF = V6 / "RESULTS_HANDOFF.md"
OUT = V6 / "tables" / "handoff_v6_number_check.csv"
SOURCES = [
    ("feature/cia-v6-lsma-fixed", "reports/cia_v6_l1_lsma_fixed.md"),
    ("feature/cia-v6-cross-silo", "research/cia_roadmap_v6/cross_silo/DESIGN.md"),
    ("feature/cia-v6-attack", "reports/cia_v6_a1_attack.md"),
    ("feature/cia-v6-attack-r64", "reports/cia_v6_a1_r64.md"),
    ("feature/cia-v6-a7-fixed-denominator", "reports/cia_v6_a7_fixed_denominator.md"),
    ("feature/cia-v6-femnist", "results/cia_v6/femnist/ESCALATION.md"),
    ("feature/cia-v6-femnist", "results/cia_v6/femnist/STATE.md"),
    ("feature/cia-v6-a7-matched", "reports/cia_v6_a7_matched.md"),
    ("feature/cia-v6-femnist", "reports/cia_v6_a1_femnist.md"),
]
NUMBER = re.compile(r"(?<![\w.])[+-]?\d+\.\d+")


def numbers(text: str) -> set[str]:
    return {m.lstrip("+-") for m in NUMBER.findall(text)}


def part_a() -> str:
    text = HANDOFF.read_text()
    return text[text.index("# Part A: v6"):text.index("# Part B")]


def main() -> int:
    known: dict[str, str] = {}
    for branch, path in SOURCES:
        text = subprocess.check_output(["git", "show", f"origin/{branch}:{path}"], text=True)
        for n in numbers(text):
            known.setdefault(n, f"{branch}:{path}")
    quoted = sorted(numbers(part_a()), key=float)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["number", "found_in"])
        for n in quoted:
            w.writerow([n, known.get(n, "MISSING")])
    missing = [n for n in quoted if n not in known]
    print(f"{len(quoted)} distinct decimals in Part A; {len(missing)} not found in the sources" + (f": {missing}" if missing else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
