# V2 escalation (Agent L, 2026-12-04): gate G-V2 fails

G-V2 is testable at all four targets (d = 2 and 4, at 0.843 and 0.714) and fails at every one: under T-A the stronger
attacker (the standard calibrated attacker at every target; the decoding attacker is weaker) leaves V2 at most 0.033
below global DP (d = 4 at 0.714: -0.033 [-0.054, -0.013]), short of the 0.05 margin. Under T-B (assignment known)
V2 leaks more than global DP at matched accuracy (d = 4 at 0.843: +0.153 [+0.105, +0.201]). Per the kill rule V2
closes with `reports/cia_v5_v2_secret_submodels.md`; its GPU stage (never authorized) does not open. Nothing waits on
the owner except acknowledging the close.
