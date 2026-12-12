# C1-0 cross-silo design: state

Package C1-0 of `research/cia_roadmap_v6/ROADMAP.md` (Section 2), Agent L, CPU, no training. Branch
`feature/cia-v6-cross-silo`. Started 2026-12-06. Output: `DESIGN.md` in this folder. C1's GPU screen (cap 20 GPU-h)
opens only if `DESIGN.md` ends in outcome (a).

## Five bullets

- **Hypothesis.** At 3-5 clients (cross-silo, the original paper's regime) the loss attacker saturates (A-7), so the
  question is whether anything separates metric privacy from global DP there: candidates are TPR at low FPR, the noise-level
  side channel (A-4), `d'` against a weaker or observation-limited attacker, and an attacker with a smaller shadow
  sample. Expectation: at 3 clients none can be resolved with 20 pairs, and the loss attacker's ceiling hides any
  difference at matched accuracy.
- **Design.** Zero new runs. Analyses of P1's committed 3-client runs (20 IN/OUT pairs per configuration, each world
  with its own client and noise seeds, so no private randomness is shared between worlds): reproduction of A-7, the
  observation-limited attacker (first `k` rounds), the resolution of the 20-pair design, and the noise-level channel
  under the paper's law and under a secret participant count.
- **Attackers and metrics.** P1's calibrated attacker (leave-one-pair-out), 95% pair jackknife (one target, as P1);
  noise-level-only attacker (mean log noise standard deviation per world); AUC, half-width, pairs needed for +-0.03.
  `d'` and TPR at low FPR only where the reference AUC is at least 0.55 and the false positives number at least 5.
- **Gate rule.** C1-0 has no gate. Its end rule (roadmap): "(a) a testable question with a gate, cost and cap, or (b)
  'not measurable with the attackers built', with the reason."
- **Files.** `results/cia_v6/cross_silo/` (this file, `c1_0.py`, `c1_0_analysis.json`, `tables/`, `DESIGN.md`). No
  change to shared code.

## Log

- 2026-12-06: `c1_0.py` (an analysis of committed runs, no training) was drafted before this file was written; it
  reproduced A-7's five calibrated AUCs and intervals exactly (`c1_0_analysis.json`, `reproduction_ok: true`).
