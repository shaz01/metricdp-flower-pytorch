"""Every decimal number in main.tex must appear in a committed source report.

    uv run python research/cia_paper_combined/check_numbers.py            # check the paper
    uv run python research/cia_paper_combined/check_numbers.py --control  # planted wrong number must fail

What it checks: that each decimal (e.g. 0.719, -0.033) in the paper's text occurs somewhere in the sources below. What
it does not check: that the number is attached to the right claim, row or setting (a human or reviewer must check
that), or integers (counts such as 512 or 289,194). A missing source file is an error, not a skip.
"""

from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = [
    # v2-v4 audit results
    "reports/cia_v4_paper_tables.md", "results/cia_v4/sampling/WRITEUP.md", "research/cia_roadmap_v4/SUMMARY.md",
    "research/cia_roadmap_v4/RESULTS_HANDOFF.md", "research/cia_roadmap_v4/ANALYSIS.md", "research/cia_roadmap_v2/REVIEW.md",
    "research/cia_roadmap_v3/RESULTS_HANDOFF.md", "reports/cia_v3_p1_paper_setting.md", "reports/cia_v4_q1_every_round.md",
    "reports/cia_v4_q7_0_noise_channel.md",
    # v5
    "research/cia_roadmap_v5/RESULTS_HANDOFF.md", "reports/cia_v5_s1_lsma_head.md", "reports/cia_v5_v1_release_policy.md",
    "reports/cia_v5_v2_secret_submodels.md", "reports/cia_v5_a0_attackers.md", "reports/cia_v5_x1_dispersion_inflation.md",
    "reports/cia_v5_x2_canary_audit.md", "reports/cia_v5_s2_lsma_cnn.md", "reports/cia_v5_s4_premise.md",
    "reports/cia_v5_q3t.md",
    # v6
    "research/cia_roadmap_v6/RESULTS_HANDOFF.md", "reports/cia_v6_a1_attack.md", "reports/cia_v6_a1_r64.md",
    "reports/cia_v6_a7_fixed_denominator.md", "reports/cia_v6_a7_matched.md", "reports/cia_v6_a1_femnist.md",
    "reports/cia_v6_l1_lsma_fixed.md",
    # v7 (paper strengthening)
    "reports/cia_v2_m0_measurement.md",  # 97.5% interval level (calibration)
    "reports/cia_v7_p3_tpr.md",
    "reports/cia_v7_e2_repair_b.md", "reports/cia_v7_e3_exclusion.md", "reports/cia_v7_e1_three_client.md",
    "reports/cia_v7_p6_formal_privacy.md",
]
NUMBER = re.compile(r"(?<![\w.])[+-]?\d+\.\d+")
LAYOUT = re.compile(r"\[[^\]]*width[^\]]*\]|\{[0-9.]+\\linewidth\}|\\documentclass\[[^\]]*\]|\bp\{[0-9.]+cm\}")


def numbers(text: str) -> set[str]:
    return {m.lstrip("+-") for m in NUMBER.findall(text)}


def paper_numbers(text: str) -> set[str]:
    body = "\n".join(line.split("%", 1)[0] for line in text.splitlines())  # drop TeX comments
    return numbers(LAYOUT.sub("", body))


def main() -> int:
    paper = (HERE / "main.tex").read_text()
    if "--control" in sys.argv:
        paper += "\nPlanted control: the AUC was 0.12345.\n"
    missing_sources = [s for s in SOURCES if not (ROOT / s).exists()]
    if missing_sources:
        print("error: source files missing:", *missing_sources, sep="\n  ")
        return 2
    known = set().union(*(numbers((ROOT / s).read_text()) for s in SOURCES))
    found = paper_numbers(paper)
    missing = sorted(found - known, key=float)
    print(f"{len(found)} distinct decimals in main.tex; {len(missing)} not found in {len(SOURCES)} sources")
    for m in missing:
        print("  missing:", m)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
