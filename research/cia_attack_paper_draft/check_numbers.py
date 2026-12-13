"""Every decimal in PAPER.md must appear in a committed source (reports and analysis files named below).

    uv run python research/cia_attack_paper_draft/check_numbers.py
"""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ["reports/cia_v5_x1_dispersion_inflation.md", "research/cia_roadmap_v5/RESULTS_HANDOFF.md",
           "results/cia_v5/dispersion_inflation/STATE.md"]
# v6 package branches (unmerged): read with `git show origin/<branch>:<path>`; run `git fetch origin` first.
BRANCH_SOURCES = [("feature/cia-v6-attack", "reports/cia_v6_a1_attack.md"),
                  ("feature/cia-v6-attack-r64", "reports/cia_v6_a1_r64.md"),
                  ("feature/cia-v6-femnist", "reports/cia_v6_a1_femnist.md"),
                  ("feature/cia-v6-a7-fixed-denominator", "reports/cia_v6_a7_fixed_denominator.md"),
                  ("feature/cia-v6-a7-matched", "reports/cia_v6_a7_matched.md")]
NUMBER = re.compile(r"(?<![\w.])[+-]?\d+\.\d+")


def numbers(text):
    return {m.lstrip("+-") for m in NUMBER.findall(text)}


def main():
    paper = "\n".join(l for l in (ROOT / "research/cia_attack_paper_draft/PAPER.md").read_text().splitlines()
                      if not l.startswith("#"))
    known = set()
    for s in SOURCES:
        p = ROOT / s
        if p.exists():
            known |= numbers(p.read_text())
    for branch, path in BRANCH_SOURCES:
        r = subprocess.run(["git", "show", f"origin/{branch}:{path}"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0:
            known |= numbers(r.stdout)
    missing = sorted(numbers(paper) - known, key=float)
    print(f"{len(numbers(paper))} distinct decimals; {len(missing)} not found")
    for m in missing:
        print("  missing:", m)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
