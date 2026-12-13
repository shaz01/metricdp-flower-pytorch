"""W1 rule: the draft reports no new numbers. Every decimal in PAPER.md must appear in a committed source: the v4
documents below, or (Section 8, decision 5) the committed v5 X1 and X2 reports, read from their branches on origin.

    uv run python research/cia_paper_draft/check_numbers.py
"""

from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ["reports/cia_v4_paper_tables.md", "results/cia_v4/sampling/WRITEUP.md",
           "research/cia_roadmap_v4/SUMMARY.md", "research/cia_roadmap_v4/RESULTS_HANDOFF.md",
           "research/cia_roadmap_v4/ANALYSIS.md", "research/cia_roadmap_v2/REVIEW.md", "research/cia_roadmap_v5/RESULTS_HANDOFF.md",
           "reports/cia_v5_s1_lsma_head.md", "reports/cia_v5_v1_release_policy.md",
           "reports/cia_v5_v2_secret_submodels.md", "reports/cia_v5_a0_attackers.md",
           "reports/cia_v3_p1_paper_setting.md"]
V5_SOURCES = [("feature/cia-v5-dispersion-inflation", "reports/cia_v5_x1_dispersion_inflation.md"),
              ("feature/cia-v5-canary-audit", "reports/cia_v5_x2_canary_audit.md"),
              ("feature/cia-v5-lsma-cnn", "reports/cia_v5_s2_lsma_cnn.md"),
              ("feature/cia-v5-premise", "reports/cia_v5_s4_premise.md"),
              ("feature/cia-v5-q3t", "reports/cia_v5_q3t.md")]
NUMBER = re.compile(r"(?<![\w.])[+-]?\d+\.\d+")


def numbers(text: str) -> set[str]:
    return {m.lstrip("+-") for m in NUMBER.findall(text)}


def main() -> int:
    paper = "\n".join(line for line in (ROOT / "research/cia_paper_draft/PAPER.md").read_text().splitlines()
                       if not line.startswith("#"))  # section numbers are not results
    known = set().union(*(numbers((ROOT / s).read_text()) for s in SOURCES))
    for branch, path in V5_SOURCES:  # once merged, read from the working tree instead
        local = ROOT / path
        text = local.read_text() if local.exists() else subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"origin/{branch}:{path}"], text=True)
        known |= numbers(text)
    for branch, path in (("feature/cia-v6-attack", "reports/cia_v6_a1_attack.md"),
                         ("feature/cia-v6-attack-r64", "reports/cia_v6_a1_r64.md"),
                         ("feature/cia-v6-a7-fixed-denominator", "reports/cia_v6_a7_fixed_denominator.md"),
                         ("feature/cia-v6-a7-matched", "reports/cia_v6_a7_matched.md"),
                         ("feature/cia-v6-femnist", "reports/cia_v6_a1_femnist.md")):
        r = subprocess.run(["git", "show", f"origin/{branch}:{path}"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode == 0:
            known |= numbers(r.stdout)
    missing = sorted(numbers(paper) - known, key=float)
    print(f"{len(numbers(paper))} distinct decimals in PAPER.md; {len(missing)} not found in the sources")
    for m in missing:
        print("  missing:", m)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
