# Strengthening the combined paper (plan, 2026-12-14)

Owner request (2026-12-14): strengthen `main.tex` ("Distance-Calibrated Noise in Federated Learning: No Better Than
Global DP Against Client Inference, and Open to Manipulation by One Client") with a Claude agent in tmux, Gemini support,
and both providers' model tiers. Scope below follows the recommendation given to the owner the same day: all of tier 1,
then tier 2 in priority order, tier 3 not started.

## Rules (in addition to AGENTS.md)

- Paper edits on `docs/cia-paper-supervisor`; each experiment on its own branch `feature/cia-v7-<name>` from `master`.
  Never merge into `master`; the owner merges.
- Each experiment: write its design, attackers, decision rule and cost projection to `results/cia_v7/<name>/STATE.md`
  and commit it **before** any run. Pilot first, then project the full cost; if the projection exceeds the cap, run the
  reduced design stated in the plan or stop and escalate. The plan authorizes a report in `reports/` for each
  experiment once its pre-registered analysis is done.
- Every number added to `main.tex` must come from a committed report; add new reports to `SOURCES` in
  `check_numbers.py`, and run it plus `--control` (must exit 1) before every paper commit.
- Paper claims follow the research-integrity rules: access labels for cited works, no novelty beyond the searches'
  reach, report inconclusive results as such, no change to a decision rule after seeing data.
- Escalate by writing `ESCALATION.md` in the package folder and moving on; do not wait for the owner.

## Tier 1: no new runs

| # | Package | Output |
|---|---|---|
| P1 | Check the original authors' code: is `d_t` computed on unclipped models? Find the code link in `papers/Initial-Paper.pdf` and the public repository. If it cannot be opened, record it as blocked. | A sentence and a citation in Section 8, with the file and line or commit read; a search record in NOTES.md |
| P2 | Specify the attacker exactly (per-checkpoint loss summary, Gaussian fit, leave-one-replicate-out scoring) from the code. | One paragraph in Section 3 or an appendix |
| P3 | TPR at 5% FPR for Table 2 and the main attack tables, from committed reports; 1% FPR stated as a limitation. | Table columns |
| P4 | State the Gaussian "why equal leakage" argument as a proposition with explicit assumptions and proof. | Section 4 |
| P5 | Read Zheng 2023 (CMI), Aerni 2024 and Andrew 2023 in full (open-access PDFs); check every related-work sentence that cites them; record access in NOTES.md. | Corrected related work |
| P6 | Formal mu (and epsilon at delta 1e-5) for every setting and noise level, computed with `metricdp_pytorch/accounting.py` from the run configs (CPU only). | Appendix table and a committed report |
| P7 | After tier 2: restructure into a main text of about 15 pages plus appendices (defense survey, stealth, dose-response move to appendices); add one summary figure of the matched-accuracy result per setting. No result is dropped. | Restructured paper |

## Tier 2: targeted experiments (priority order; caps in GPU-hours on the CUDA laptop)

| # | Experiment | Cap | Reduced design if over cap |
|---|---|---|---|
| E1 | 3-client setting, count hidden: extend the matched comparison from 44 to about 140 pairs, same levels, same rule (equivalent within +-0.05 / leaks more / inconclusive). All worlds on one machine. | 15 | stop at the largest pair count within the cap |
| E2 | Repair (b), private median, at matched accuracy: sweep the noise multiplier on the EuroSAT CNN (and the frozen head on CPU) so repaired, unrepaired and global DP can be compared at equal accuracy, attacked and unattacked. | 15 | frozen head only |
| E3 | Per-client exclusion filter (drop the flagged client, not the round) and an attacker that stays just under its threshold; frozen head on CPU first, EuroSAT CNN only if the head shows an effect. | 8 | head only |
| E4 | Second EuroSAT label partition (new layout seed) for the main matched comparison, metric privacy vs global DP at 0.740 and 0.660. | 20 | 0.740 only |

Total cap 58 GPU-h. Tier 3 (a meaningful guarantee on a non-trivial model) is not started; at most write a one-page
design with a cost projection for the supervisor in `results/cia_v7/tier3_design.md`.

## Model routing

| Task | Model |
|---|---|
| Planning, pre-registration, analysis decisions, paper text, final checks | Claude Opus 5.5 (main session) |
| Code changes, run scripts, analysis scripts, table extraction | `worker` subagent (Claude Sonnet 5.5) |
| File search, log reading, locating numbers in reports | `scout` subagent (Claude Haiku 5.5) |
| Independent review of a draft or analysis; reading large text (over about 50 KB) | Gemini 4 Neon high (`agy`); xhigh for proofs and hard reviews |
| Simple extraction or summaries | Gemini 4 Neon low or medium |
| Second-opinion code (returned as text, applied and tested by Claude) | Gemini 4 Neon high |
| Claude models when the Claude Code quota is low | `agy --model claude-sonnet-5-5-medium` (separate quota) |

Gemini Carbon and Hydrogen models are also listed by `agy models`; their relative strength is not documented here, so
use them only after a test on a task with a known answer.

## Done when

Every package is done, reduced, or escalated; the paper compiles; `check_numbers.py` passes and its control fails; an
in-project Gemini reading of the final paper is recorded in NOTES.md with its findings checked; and
`~/cia-laptop/v7/OWNER_SUMMARY.md` lists what changed, what each experiment found, GPU-hours used, and open decisions.
