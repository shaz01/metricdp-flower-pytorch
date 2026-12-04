# Q3-T escalation (Agent L, 2026-12-04): projection above 1.25x the cap

Q3-T as specified (the composite and metric privacy at 100 rounds, two levels each, every round logged, about 128 runs)
projects to about **44 GPU-h** at this laptop's measured pace, above the 31.25 GPU-h stop line (cap 25). No GPU run
has started. Details are in `STATE.md`.

Options for the owner:
1. **The composite only** (64 runs, about 17 GPU-h). Gate G-Q3 (blind attacker against the Gaussian model's prediction)
   needs only the composite runs. The paper's matched T-A statement at 100 rounds would then compare against metric
   privacy at 50 rounds, which is not a matched comparison, so it is dropped.
2. **As specified**, with the cap raised to about 45-50 GPU-h.
3. **Composite at one level** (32 runs, about 9 GPU-h). The gate's "both levels" clause would become "one level".

Agent L's recommendation: option 1. It tests the one sharp out-of-sample prediction within the cap.

**Resolved 2026-12-04 evening by decision 3(c):** the composite only (64 runs, cap 25).
