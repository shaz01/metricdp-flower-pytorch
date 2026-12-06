# S4 escalation (Agent L, 2026-12-04): projection above 1.25x the cap

S4 opened when G-S1 passed (cap 30 GPU-h). The roadmap's two measurements on CIFAR-10 together need about
**112-200 GPU-h** at P2's measured pace (`STATE.md`), against a stop line of 37.5. No GPU run has started.

Options for the owner:
1. **Part (i) only** (the D-1 premise test on vanilla with the feature-skewed partition, 32 runs, about 16-29 GPU-h):
   fits the cap. It answers the premise question (how much signal lies outside the label mix) without LSMA runs.
2. **Part (i) on EuroSAT instead of CIFAR-10** (cheaper, about 0.2 GPU-h per run: 32 runs, about 7 GPU-h), with
   part (ii) on EuroSAT folded into S2's design if S2 runs.
3. **Raise the cap** to about 150-200 GPU-h for (i) and (ii) on CIFAR-10.

Agent L's recommendation: option 1, or option 2 if S2 runs on EuroSAT anyway, since then the premise and the defense
use the same model.

**Resolved 2026-12-04 evening by decision 3(b):** part (i) on EuroSAT (cap 10); part (ii) only if G-S2 passes (cap 15).
