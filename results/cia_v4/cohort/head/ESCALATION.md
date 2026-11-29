# Q6a-0 escalation: one run misses the exact-accuracy reproduction check

2026-11-30, before the gate was computed (PROTOCOL.md Section 2 item 3: "If either fails: `ESCALATION.md`, no gate").

## What happened

The 160 Q6a-0 runs completed. PROTOCOL.md Section 2 item 2 requires each of the 128 `ss-mu*` runs to reproduce its
committed P5 run: final server-test accuracy equal, every shadow loss within 1e-4, the same `sampled_by_round`.

| Check | Result |
|---|---|
| Shadow losses, all 128 runs | within 1e-4 (largest difference 7.3e-5) |
| `sampled_by_round`, all 128 runs | identical |
| Final accuracy | 127 of 128 equal; **`ss-mu0.5_n48_r11`: 0.48074 against P5's 0.48148**, one test record of 1,350 |
| `ss-mu4` (the gated level) | all 32 runs equal |
| P5's `ss-mu2` AUCs from the new runs | calibrated 0.554, sampling-aware 0.648: both equal to the published values to 3 decimals |

## Cause

The feature cache. This laptop's ResNet-18 features have fingerprints train `30ee5d8828e2339c`, test
`cdd8f364245a012b`: bit-identical to B4's original cache (compute server). P5 ran on the owner PC's cache
(`8b56243fcb32340f`, `4ae40e575a25aef2`), which differs from B4's by float32 rounding (P5 `ESCALATION.md`, Amendment 1).
At `ss-mu0.5` the head is near chance (accuracy 0.35-0.48), so a rounding-level change in the features flips one
borderline prediction.

## Options

1. **Accept the tolerance (recommended).** Treat the check as passed: losses within tolerance everywhere, the gated
   level exact, the published AUCs exact. Record this as an amendment and compute the gate. The single mismatch is at a
   level that is reported, not gated.
2. **Drop `ss-mu0.5` from Q6a-0** and compute the gate; `ss-mu0.5` is not reported.
3. **Stop Q6a-0.** No exact reproduction is possible without the old owner PC's cache.
