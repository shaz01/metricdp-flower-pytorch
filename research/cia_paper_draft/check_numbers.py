"""W1 rule: the draft reports no new numbers. Every decimal in PAPER.md must appear in a committed v4 source.

    uv run python research/cia_paper_draft/check_numbers.py
"""

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ["reports/cia_v4_paper_tables.md", "results/cia_v4/sampling/WRITEUP.md",
           "research/cia_roadmap_v4/SUMMARY.md", "research/cia_roadmap_v4/RESULTS_HANDOFF.md",
           "research/cia_roadmap_v4/ANALYSIS.md"]
NUMBER = re.compile(r"(?<![\w.])[+-]?\d+\.\d+")


def numbers(text: str) -> set[str]:
    return {m.lstrip("+-") for m in NUMBER.findall(text)}


def main() -> int:
    paper = "\n".join(line for line in (ROOT / "research/cia_paper_draft/PAPER.md").read_text().splitlines()
                       if not line.startswith("#"))  # section numbers are not results
    known = set().union(*(numbers((ROOT / s).read_text()) for s in SOURCES))
    missing = sorted(numbers(paper) - known, key=float)
    print(f"{len(numbers(paper))} distinct decimals in PAPER.md; {len(missing)} not found in the v4 sources")
    for m in missing:
        print("  missing:", m)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
