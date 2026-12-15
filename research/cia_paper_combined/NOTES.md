# Combined paper: notes for the authors

`main.tex` merges the audit draft (`research/cia_paper_draft/PAPER.md`) and the attack draft
(`research/cia_attack_paper_draft/PAPER.md`) into one paper for supervisor review. Build:

    cd research/cia_paper_combined && latexmk -pdf main.tex
    uv run python research/cia_paper_combined/check_numbers.py            # every decimal appears in a source report
    uv run python research/cia_paper_combined/check_numbers.py --control  # a planted wrong number must fail (exit 1)

## Owner decisions (2026-12-14)

- One combined paper: the active attack is Section 8 of the audit paper; the separate attack draft is folded in.
- Title (changed 2026-12-14 at the owner's request): "Distance-Calibrated Noise in Federated Learning: No Better Than Global DP Against Client Inference, and Open to Manipulation by One Client". It names the specific calibration rather than metric DP
  in general, and covers both the audit and the attack. Earlier title: "Metric Privacy Does Not Protect Clients Better
  Than Global DP: Auditing Client Inference in Federated Learning".
- Generic LaTeX article with natbib; the venue template comes later.
- Byline: placeholder.

## Open before submission (marked in red in the PDF)

- Authors and affiliations; venue.
- Responsible disclosure to the authors of the audited mechanism, and a check of their reference implementation. Nothing
  has been sent.
- The AI-assistance statement: a draft is in the paper. The project used Claude Code agents (Anthropic Claude Opus and
  Sonnet models) for experiments, analyses and drafting; Gemini 4 Neon (via the `agy` CLI) read this draft as an
  adversarial in-project reviewer. That review is an in-project AI reading, not peer review.
- A public code and data release (Appendix B link).
- Related work the supervisor knows of and we missed.

## What changed from the two Markdown drafts

- Internal labels (A-3, A-7, X1, item numbers, roadmap references, owner notes) replaced by section references.
- Added: the related-work paragraph; the settings table and appendix (from run manifests and design notes); LSMA on
  the CIFAR-10 head and the rare-class panel (v6 L1, missing from the audit draft); the private median on the CNN and the
  canary audit under attack (v6 A1, marked "pending" in the attack draft); the 8-client loss-only comparison numbers.
- Figure 1's caption explains that its 11-checkpoint labels come from the every-round run set, not Table 2's runs.
- Wording fixed where the drafts overstated: the 8-client federation is equivalent for the loss attacker only; the
  pre-registration sentence; the stealth limit (honest median) and the server filter (median of all distances) are
  distinguished.

## References: how each was checked and how far it was read

- **Metadata.** All 53 entries but one were checked on 2026-12-14 against Crossref, arXiv, OpenAIRE or OpenAlex
  (title, first author and year agree); five extended author lists were confirmed by metadata lookup. Not
  tool-verified: Krizhevsky 2009 (CIFAR-10 technical report, in no index).
- **Content.** The audited paper (Sáinz-Pardo Díaz et al. 2026) and Jiang et al. 2024 are in `papers/`; their title
  pages were read directly, and the description of the mechanism matches the code the project reproduces. The
  descriptions of the other related works rest on their abstracts or on the 2026-10-30 literature check
  (`research/cia_roadmap_v3/NOVELTY_CHECK.md`, mostly abstract-level). Before submission, an author should read the
  passages each related-work sentence relies on.

## Search record

- Query: forward citations of the audited paper (both versions), OpenAlex via the reference-lookup tool. Date:
  2026-12-14. Opened: the citing-work list (titles, venues). Found 3: a review of DP in medical deep learning (npj
  Digital Medicine 2026), the AI4EOSC platform paper (FGCS 2026), and the first author's thesis (DIGITAL.CSIC 2025).
  Blocked: none. Stopped: no. Conclusion: none of the three is an audit, judged by title and venue only.
- The earlier search (2026-10-30) is in `research/cia_roadmap_v3/NOVELTY_CHECK.md`: OpenAlex, Crossref, arXiv and web
  search; 2026 preprints only partly indexed. The paper states novelty only within that reach.

## Adversarial reading (2026-12-14)

An in-project reading by Gemini 4 Neon (high), run through the `agy` CLI in plan mode with no tool use: the paper and
the source reports were passed in the prompt. It is not an outside review and not peer review.

- Round 1 (paper + v2-v4 sources): the input was truncated at about 190 KB, so it covered only the v2-v4 sources; noted
  in its first line. Runs A (v3 P1, v4 Q1/Q7 and v5 reports) and C (v6 reports) then covered the rest; run B (v5 and v6
  handoffs) is recorded below.
- Every finding was checked against its source by the drafting session (Claude) before any change; none was adopted on
  the relay. Findings that held and were fixed include: the direction of the noise scaling in the introduction (it was
  backwards); the every-round 0.660 cell's pre-registered label ("different", not "at the edge"); the d4 caption
  (composite vs subsampling; frozen head leaks more at 0.843); the 100-round "best blind" attacker (schedule-inference
  only; the standard blind attacker reads higher); the LSMA 0.714 reading (attacker switch) and the LSMA figure's title;
  repair (b)'s reference run; the stealth pilot maximum (2.88 pilot, 3.13 full runs); the oracle stealth result at a
  saturated mu = 8; the 44-pair count-hidden global DP AUCs; the asymmetric collapse at z = 0.050; R = 64 numbers in the
  abstract and for repair (a); the FEMNIST 0.063 pre-registered words; 95% vs 97.5% interval labels; Proposition 1's
  assumptions, norm notation and d_rms; "within 5%" (0.204 vs 0.215 is 5.4%, now "within 6%"); the 6-client filter
  sentence; T-A's secure-aggregation parenthetical (removed); related-work wording for Jayaraman 2019, Zheng 2023,
  Papernot 2021 and the auditing paragraph.
- Not changed: the title (owner's choice; the reviewer suggests qualifying "Metric Privacy" as the specific FL
  calibration, a question for the supervisor); Table 3's numbers (they come from the recomputed tables in
  `reports/cia_v4_paper_tables.md`, pair bootstrap clipped to [0, 1], which supersede the P1 report's jackknife values by
  0.001 in four cells); how the attacker summarizes losses (not specified in the sources read; open).
- Run B covered the v5 and v6 handoffs; its findings duplicated A and C except: repair (a) is not an accounted DP
  mechanism (fixed: only repair (b) is called an accounted variant of global DP), the noise-level definitions (added to
  Appendix A with EuroSAT's mu values), colluder strategy (stated), and wording items.
- Fix confirmation: a further Gemini 4 Neon reading (same tool, fresh session) compared the current text with all four
  reports. It found seven problems introduced by the fixes (conclusion vs repair (a); "closest -0.056" missing
  lambda = 10; R = 32 and R = 64 numbers mixed in the abstract and repair (a); Proposition 1 claiming growth in every round
  while its proof said later rounds depend on lambda; an interval above 1 without its method; "without DP" scoped to
  FEMNIST only; N vs n). All seven were checked and fixed. This confirmation was itself not re-read after those last
  fixes.

## Open items the review raised and this draft does not resolve

- How the attacker summarizes per-checkpoint losses into its statistic is not specified in the paper (needs the code or
  the v2 measurement standard).
- Formal mu or epsilon for CIFAR-10, FEMNIST and the 3-client setting are not given (only EuroSAT and the head).
- TPR at low false-positive rates is not in the main tables (it is in the source reports).
- Table 3 uses the recomputed values of `reports/cia_v4_paper_tables.md`, which differ from the P1 report by 0.001 in
  four cells and use a clipped pair bootstrap; the paper does not explain the recomputation.
- Related-work sentences rest on abstracts and the October literature check, not full readings.

## Figures

`make_figures.py` regenerates three figures from the committed figure scripts with text changes only: d4 without its
internal-source footer; the LSMA and X1 figures with neutral titles (the old LSMA title stated the strongest-attacker
decision while the figure plots the standard attacker). The other two figures are copied unchanged.

## What the number check does and does not cover

`check_numbers.py` confirms that every decimal in `main.tex` occurs in one of 27 committed source reports, and fails
on a planted wrong number. It does not confirm that a number is attached to the right setting or row, and it ignores
integers. The adversarial reading below covers attachment.

## Strengthening log (Agent P, 2026-12-14 onward)

Package status and decisions: `STATE.md`. Searches and source access for the strengthening packages:

- **P1, the authors' code.** Source of the link: Appendix H of `papers/Initial-Paper.pdf` (read directly), which names
  `https://github.com/AI4EOSC/flower/tree/metric_privacy` and `https://github.com/ai4os/ai4os-federated-server`. Date:
  2026-12-14. Opened: a shallow clone of the `metric_privacy` branch (commit 90cda0361d94, 2025-02-14); read
  `src/py/flwr/server/strategy/metricdp_fixed_clipping.py` lines 120-200 (`distance_metric`, `aggregate_fit`). Finding:
  `aggregate_fit` calls `distance_metric(results)` on the returned (unclipped) models, the max over pairs of the mean over
  layers of per-layer `np.linalg.norm` of the difference, and clips each update afterwards; noise uses
  `noise_multiplier/d` with `num_sampled_clients` as denominator. Not opened: the `ai4os-federated-server` repository (the
  strategy file above is the one the appendix says carries the mechanism). Blocked: none. Stopped: no.
- **P2, the attacker.** Specified in Section 3 from the code, not from earlier prose: `experiments/cia/audit_attacks.py`
  lines 20-94 (`balanced_references`, `calibrated_scores`, read 2026-12-14), the feature from
  `experiments/cia/datasets/shadow.py` lines 138-160 and `experiments/cia/cia.py` lines 37-60 (summed cross-entropy on a
  stratified 10% of the candidate's training records), checkpoints from `results/cia_v3/robustness/analyze.py` lines
  48-66 and `results/cia_v4/every_round/analyze.py` lines 167-168, pooled AUC at `results/cia_v3/robustness/analyze.py`
  lines 106-107, the 3-client use at `results/cia_v3/paper_setting/analyze.py` (rounds 1-20, `noisy_shadow_loss`). This
  closes the open item "how the attacker summarizes per-checkpoint losses".
- **P5, Zheng and Li 2023 (CMI).** Closed access at the publisher (OpenAlex `is_oa: false`); the authors' accepted
  version was read in full from `https://iqua.ece.utoronto.ca/papers/tzheng-tdsc23.pdf` (found by an Exa web search,
  query "Zheng Baochun Li CMI Client-Targeted Membership Inference in Federated Learning pdf", 2026-12-14; arXiv API title
  search found nothing). Finding: CMI is record-level membership inference against a targeted client by a malicious
  server that poisons the model (accepted version, "Adversary's Goal": "infer whether the attack data samples belong to
  the targeted client's training dataset"), and the defense studied is local DP-SGD. The paper had cited it as
  client-level membership; both sentences were corrected, and the DP-SGD sentence now says local DP-SGD, malicious
  server, label-biased non-IID. Hu et al. 2021 (source inference) is described from its abstract only.
- **P5, Aerni et al. 2024 and Andrew et al. 2024.** Both read in full from arXiv (2404.17399v2; 2302.03098v5), 2026-12-14,
  by a Sonnet worker with quotes and line numbers; the quotes used were re-checked by grep against the text. Aerni:
  "propose to tune DP baselines" to comparable utility, for heuristic defenses, together with TPR at low FPR on the most
  vulnerable samples and an attack adapted to the defense (their list of three); the paper's "recommended practice"
  wording became "propose". Andrew: ICLR 2024, six authors (bib corrected from arXiv 2023, "and others"). Their
  final-model method uses the analytic N(0, 1/d) null and reports epsilon; the all-iterates variant takes the maximum
  over rounds and uses unobserved canaries. Our audit inserts canaries every round and reports a mean-difference mu
  composed over per-round increments, so Section 8.5 now says "a variant of" and lists the differences, and Section 2 no
  longer calls canary estimation the "closest relative" of randomized inclusion. Zheng and Li: bib now TDSC 21(4),
  4122-4132, 2024. Not re-read: Jayaraman 2019, Liu 2021, Maddock 2022 (CANIFE), Hu 2021 (abstract level).
- **Interim Gemini reading (2026-12-14).** In-project AI reading, not peer review: gemini-4-neon-high (agy, plan mode)
  read the whole of `main.tex` after the E3 and canary-appendix commits and returned 24 findings. Each was checked
  against the text and the committed sources before any change.
  - Accepted and fixed (19): the Limitations line on repairs contradicted the matched-accuracy run of repair (b) on the
    head (1); the noise-side bullet claimed "cannot help" and listed noise shapes, which were never tested; it now states
    what was tested, adds the analytic correlated-noise screen with its numbers from the v4 handoff, and drops noise shapes (3);
    an internal "P6 report" pointer (4); the Section 6 title and contribution 4 claimed "no measurable" leakage at 8
    clients where the combined comparison is inconclusive up to +0.053 (5); "at most about 0.03 leakier" read the
    interval end as a ceiling; it now gives the estimate and the interval end (6); the abstract's "difference lies
    within" should be "interval lies within" (9); the conclusion's "equal and somewhat greater" for the 3-client
    setting (10; to be revisited with E1); 1x undefined in the main text, and the head's mu labels for metric privacy and the
    private median (11); "best blind attackers" for schedule-inference attackers (12); a stale Section reference for the canary numbers (13);
    the stealth summary's "held within 3 times" and the head-only reading of the round-rejecting filter (14); "helps
    equally" (15); "no better" and "equivalent to zero" without the margin, and "never less" (17); missing qualifiers
    (lambda = 2 at mu 8, logit adjustment at fixed noise, the canary attack comparison not at matched accuracy) (19);
    six unreferenced floats (21); "twin", q_max and sigma_bit undefined (a paragraph on the private median added to
    Appendix A, from `metricdp_pytorch/private_metric_strategy.py`) (22); "On the head" now says the 48-client head and
    "one colluder" says "a single attacker" (24).
  - Partly accepted: (2) the figure does plot subsampling minus metric privacy for the head (checked in
    `results/cia_v4/paper/figures.py`), so the caption was right; the caption now says the text uses global DP for the
    head, with the same signs (checked in `reports/cia_v4_paper_tables.md` D-4). (7) the finding said the appendix
    omits LSMA's failures at 0.714 and 0.572; it does not omit them, but the main-text bullet did, and now names them. (8) R=64 unattacked AUCs 0.671 and
    0.657 are in `reports/cia_v6_a1_r64.md` and are now in Section 7; "narrowly" dropped; the abstract spells out 64
    replicates. (16) verdict labels "leaks more/less", "inconclusive" and the 0.05 bar are now defined in Section 3
    (the bar from `research/cia_roadmap_v3/ROADMAP.md` decision 9: at least 0.05 lower with the interval below 0); the
    table's "different" label became "leaks more". (20) Limitations now mention the 3-client mechanical check; Table 1
    was not extended. (23) only the canary appendix's lead-in, duplicated word for word, was replaced; the dose and
    stealth appendices were left, as they add detail.
  - Not applied: (18) a per-interval statement of level and estimator for every table; each interval's estimator would
    have to be re-derived from its source, and the main ones are already labelled in their captions.
  - Checks after the fixes: check_numbers 413 decimals, 0 missing; `--control` exit 1; latexmk clean (only the
    pre-existing 2.6pt overfull box); 27 pages.
- **Final Gemini reading (2026-12-15).** In-project AI reading, not peer review: gemini-4-neon-xhigh (agy, plan mode, no
  tool use) read `main.tex` after the E1 commit, together with the E1, E2 and E3 reports, and returned 23 findings and
  nothing to flag on novelty. Each finding was checked against the text and the committed sources before any change.
  - Accepted and fixed (17):
    - (1, 2, 6i) Proposition 1 now states that a_t, delta_t and sigma_t are fixed in advance and do not depend on b, with
      Delta > 0, alpha in (0,1) and strictly decreasing accuracy. Var_t has denominator T, and the remainder is bounded by
      kappa^3/(1-kappa) for kappa < 1, with the proof giving the exact identity. (6ii) The caveats now say metric privacy's
      sigma_t is random and adaptive, and that (A2) fails when the contribution changes size. (6iii) The noise-side bullet
      now says "in the idealized model".
    - (3) Section 5 now gives E1's 84-pair noise-level AUCs, 0.789 [0.712, 0.866] and 0.823 [0.753, 0.893]
      (`reports/cia_v7_e1_three_client.md`), beside the 20-pair ones, and Table 5 reads 0.79-1.00.
    - (4) Table 9: the CNN private-median levels are now the 2x and 4x that Section 8 uses (75.3 / 37.7, P6 report). The
      caption says the head's added E2 levels 1.5, 6 and 8 are not accounted (P6 predates E2; computing them would be a
      new number). "hypot" is replaced by a square root.
    - (5) The FEMNIST 0.063 cell no longer reads "better by more than the margin".
    - (7) The view check changes the 0.660 reading from "leaks more at the edge" to "inconclusive". The bullet and the
      appendix heading now say so.
    - (8) Oracle results are now marked as fixed-multiplier, with accuracy 0.744-0.875 rising to 0.850-0.907 (E3 report),
      and as outside T-C. Limitations now separates the T-C attacker from the oracle and colluder stress tests.
    - (9) The abstract's "at a cost in accuracy" now says "at a fixed noise multiplier".
    - (10) Contribution 5 is narrowed: on the head, subsampling fails even with a secret schedule; correlated noise was
      only screened; LSMA works only at the higher target, and rare labels identify.
    - (11) Table 2's "by <0.001" becomes "at the edge". The contribution and conclusion give the ends +0.0003 and
      +0.0303. The abstract names the three non-equivalent readings.
    - (13) "Not separable" and "gives no verdict" are replaced by "inconclusive".
    - (14) The 3-client primary target is now defined as global DP's 0.660 + 0.03. "Diverged" is replaced by the
      collapsed-round definition from the E1 report.
    - (15ii) "Near the edge" is replaced by "still allows gaps up to +0.066".
    - (16) The federation-size design (5 candidates, 512 replicates) is now named where +0.159/+0.271/+0.313 appear.
    - (17) "CIFAR-10 at 0.319 lies outside one of the two curves".
  - Partly accepted:
    - (12) Section 3 now says intervals are not adjusted for multiplicity, and that the 3-client (44 to 84 pairs) and
      EuroSAT attack (R = 32 to 64) intervals are nominal after continuing past a first look. No rationale for the 97.5%
      level was found in the committed protocols, so none is given. Per-interval level labels were not re-audited, as in
      the interim reading's (18).
    - (18) Section 7.1 now gives the 100-round schedule-inference AUCs (0.537, 0.534). The EuroSAT global-DP ranges in
      Sections 4, 8.3 and 9 come from different designs, each named in place, so they were left.
    - (19) The double negative ("-0.056 ... below") is fixed. "Protection removed" is now defined at its first use (21).
      The R = 64 and CNN 2x wordings ("do not rise above", "at or below") already describe point estimates with their
      intervals, so they were left; the colluder sentence was left.
    - (20i) "Proposition below" is now a section reference. (20ii) Whether the 19-of-20 check used count-readable worlds
      was not traced, so that sentence was left.
    - (21) Positional references to the matched table and the proposition are now explicit. "Committed" is replaced by
      "recorded" / "earlier unattacked runs".
    - (22) Phi is defined. "The attacker's AUC" becomes "the attacked AUC". k = 3 was already stated. Other term
      definitions were left.
    - (23) 0.942 is rounded to 0.94 (the d' ratio column uses two decimals; 0.94 is in the source). Contribution 2's
      settings phrase is fixed. The duplicate paragraphs and the "distance-calibrated noise" naming were left.
  - Not applied: none outright. Main text now ends on page 17 (was 16).
  - Checks after the fixes: check_numbers 426 decimals, 0 missing; `--control` exit 1; latexmk rc 0 (only the
    pre-existing 2.6pt overfull box); 27 pages.

## Owner decision, 2026-12-15: wording, limitations and the three open gaps (no GPU use)

- **Headline.** "Equivalent" and "leaks like global DP" are replaced by "no detectable advantage" with the interval
  (EuroSAT at 0.740: -0.000 [-0.019, +0.018]) in the abstract, contribution 2, the Section 4 heading and opening, the
  defense survey, the discussion and the conclusion. The pre-registered verdict name "equivalent" stays where the rule is defined and
  where single cells are read by it. The new wording is not literally true of every row, so the exception is stated
  beside it: the 6-client head at 0.807 is -0.013 [-0.017, -0.009], below 0, inside the margin, with the two-way
  bootstrap [-0.042, +0.038] containing 0 (`reports/cia_v6_a1_attack.md`). The old abstract sentence "none shows metric
  privacy leaking less at a useful accuracy" was true only of the rule's verdicts and is removed.
- **Limitations.** Added: the 3-client comparison stops at 84 pairs and stays inconclusive; the CNN follow-up of the
  per-client exclusion filter was not run although its pre-registered trigger was met.
- **Gap 1, the 97.5% level: found** (the final reading's item 12 said no rationale was found; that search missed the v2 measurement
  package). `results/cia_v2/measurement/ESCALATION.md`, `tables/interval_calibration.csv` and
  `reports/cia_v2_m0_measurement.md`: 400 simulated comparisons at 32 candidates, R = 32; nominal 95% gave 6-7% false
  positives, 97.5% gave 2.2-3.0% (all candidates), because the jackknife standard error runs slightly low. Fixed before any gated
  statistic. No such calibration was found for the 3-, 6- and 8-client designs or R = 64; the v3 3-client protocol says the
  calibration does not apply to one target. Section 3 now says both.
- **Gap 2, private-median levels:** Section 8 and the formal-privacy table now say that the head's added levels 1.5, 6 and 8 have no
  formal privacy figure.
- **Gap 3, "19 of 20 pairs": traced, and the sentence was wrong as a general statement.** The check used the
  count-readable worlds (`results/cia_v3/paper_setting`, global DP at z = 0.024, final round, noisy shadow loss). Recomputed
  with `check_appendix_d.py` (`appendix_d_pairs.json`): 19 of 20 is right for that configuration, but the direction is the
  opposite in the other DP configurations (IN higher in 1, 0 and 2 of 20; 3 of 20 without DP), and with the count hidden
  the same configuration gives 6 of 20. Appendix D now gives all of these and no longer presents the direction as a
  general effect of DP.
- `reports/cia_v2_m0_measurement.md` added to SOURCES. Pair counts are integers, which check_numbers does not check;
  `check_appendix_d.py` is their check.
