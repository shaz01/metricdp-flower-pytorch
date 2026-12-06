# CIA roadmap v5, S4 part (i): how much client-inference signal lies outside the label mix

Agent L, CUDA laptop, 2026-12-06. Package S4 of `research/cia_roadmap_v5/ROADMAP.md`, part (i) as changed by Section 10
decision 3(b) (EuroSAT, 32 vanilla runs, cap 10 GPU-h). Protocol and log: `results/cia_v5/premise/STATE.md`. Part (ii)
(LSMA against global DP on the same partition) does not run: G-S2 did not pass (decision 4(a)).

## Question

LSMA hides each client's label mix. If almost all client-inference signal is the label mix, an attacker that knows
only a client's label counts (the D-1 surrogate attacker, scoring label-matched public records) does about as well as
one with the client's real shadow records. S4 tests that premise once clients also differ within classes. The rule is
descriptive (ROADMAP S4, verbatim): "No pass or fail: the result bounds the paper's claim. If the surrogate attacker
falls far below the real one, LSMA's claim is restricted to label-skew-dominated settings, and the paper says so."

## Design

- P3's EuroSAT design (`design_seed = 2`, 32 of 48 slots, `R = 32`, layout seed 42), vanilla FedAvg, 50 rounds, the
  standard 11 checkpoints.
- **Feature skew** (`results/cia_v5/premise/data.py`): each client gets a fixed transform drawn once from a public
  seed: per-channel gains in [0.7, 1.3], a brightness offset in [-0.1, 0.1] and a Gaussian blur with sigma in
  [0, 1.5]. It applies to the client's training and shadow records. The public test split and the label-matched
  surrogates are untransformed.
- Both attackers are calibrated. AUC with the pair jackknife at 97.5%, and the surrogate - real gap as a paired
  jackknife difference.
- Reference: the same two attackers on M2's unskewed vanilla runs (same design). Reproduced first: M2's vanilla AUC
  0.723.
- Runs: `results/cia_v5/premise/results/` (32 of 32); numbers below from `results/cia_v5/premise/analysis.json`.

## Results

| Partition | Accuracy | Real-shadow AUC | D-1 surrogate AUC | Surrogate - real |
|---|---|---|---|---|
| Unskewed (M2) | 0.803 | 0.723 [0.674, 0.773] | 0.714 [0.670, 0.758] | -0.009 [-0.028, +0.009] |
| Feature-skewed (S4) | 0.642 | 0.750 [0.707, 0.794] | 0.699 [0.651, 0.747] | **-0.051 [-0.078, -0.025]** |

TPR at 1% / 5% FPR: unskewed real 0.031 / 0.234, surrogate 0.029 / 0.180; skewed real 0.021 / 0.223, surrogate
0.023 / 0.164.

- **Vanilla validation passes** (real-shadow 0.750 against the 0.65 floor).
- **Without feature skew the label mix carries nearly all the signal:** the surrogate attacker keeps about 96% of the
  real attacker's margin above 0.5, and the gap's interval contains zero.
- **With feature skew a significant part of the signal lies outside the label mix:** the gap is -0.051 and its
  interval excludes zero; the surrogate keeps about 79% of the real attacker's margin above 0.5.

## Reading

The label mix is the main channel even under feature skew (the surrogate attacker alone reaches 0.699), but not the
only one: about a fifth of the real attacker's advantage comes from within-class feature differences that a
label-mix defence cannot remove. Per the rule, the paper limits LSMA's claim to label-skew-dominated settings.

Caveats:
- The skewed model is less accurate (0.642 against 0.803), so the two rows differ in accuracy as well as in skew.
- Whether "about a fifth" counts as "far below" is a judgement the rule leaves open; the paper should give the numbers
  rather than a verdict.
- Since LSMA does not train this CNN at all (S2), the point is moot for the CNN; it bounds the claim from the frozen
  head (S1), whose features are fixed and whose clients differ only in labels.

GPU: about 7 GPU-h (two runs in parallel, 2026-12-05 20:18 to 2026-12-06 03:16), within the 10 GPU-h cap.
