"""Every decimal in PAPER.md must appear in a committed source (reports and analysis files named below).

    uv run python research/cia_attack_paper_draft/check_numbers.py
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ["reports/cia_v5_x1_dispersion_inflation.md", "research/cia_roadmap_v5/RESULTS_HANDOFF.md",
           "results/cia_v5/dispersion_inflation/STATE.md", "reports/cia_v6_a1_attack.md"]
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
    missing = sorted(numbers(paper) - known, key=float)
    print(f"{len(numbers(paper))} distinct decimals; {len(missing)} not found")
    for m in missing:
        print("  missing:", m)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
