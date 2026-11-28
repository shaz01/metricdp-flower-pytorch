# Novelty refresh for roadmap v4

Written 2026-11-28 for `research/cia_roadmap_v4/`. It extends `research/cia_roadmap_v3/NOVELTY_CHECK.md` (2026-10-30)
to the results added by roadmap v3 (handoff Section 9, question 6) and to the defense families that v4 considers. The
evidence table is `tables/novelty_v4.csv` (31 rows) and the BibTeX is `references_v4.bib`. Sources: OpenAlex (searched
2026-11-28, with the project key) and targeted lookups. Verdicts use the v3 vocabulary: **not found**, **partial**,
**published**.

**In plain words.**
1. Metric privacy still has no published audit. Three works now cite it: a scoping review, a platform paper from the
   authors' group and the first author's PhD thesis. None of them evaluates it.
2. That an attacker who knows the sampling schedule defeats subsampling is close to a textbook fact, because
   amplification by subsampling assumes the sample is secret. What is not published is the measurement: at matched
   accuracy the composite leaks *more* than metric privacy when the schedule is known (+0.097), and *less* when it
   is not (about -0.11, Z1 in `ANALYSIS.md`).
3. Two defense families not yet tried here have published mechanisms but no client-inference evaluation at matched
   accuracy: correlated-noise DP-FTRL (the production alternative to sampling) and personalization with a private
   shared part. For personalization, the risk is published too: the shared part still encodes label distributions.

## Verdicts

| # | Question | Verdict | Closest prior work and the difference |
|---|---|---|---|
| N1 | Has metric privacy (Sáinz-Pardo Díaz et al. 2026) been audited since 2026-10-30? | **Not found** | OpenAlex lists 3 citing works for each version: [Mohammadi 2026](https://doi.org/10.1038/s41746-025-02280-z) (scoping review), [Heredia 2026](https://doi.org/10.1016/j.future.2026.108672) (platform paper), and the first author's thesis. None evaluates the mechanism. |
| N2 | Is the single-draw problem of a pooled-checkpoint AUC (P1, A-7) documented? | **Partial** | [Aerni 2024](https://doi.org/10.1145/3658644.3690194) shows that defense evaluations on averages and weak attacks mislead. [Carlini 2022](https://doi.org/10.1109/sp46214.2022.9833649) sets low-FPR reporting. Neither quantifies the run-to-run spread of a 1-IN/1-OUT pooled statistic, or a sign-reversed AUC below 0.5 at near-perfect separability. |
| N3 | Is the schedule-aware reversal of subsampling (P3) and its dependence on schedule secrecy (Z1) published? | **Partial** | The principle that amplification needs a secret sample underlies [Kairouz 2021](https://doi.org/10.48550/arxiv.2103.00039) (DP-FTRL avoids unverifiable sampling) and the audits in [Annamalai 2026](https://doi.org/10.14722/ndss.2026.240597). [Hasırcıoğlu 2022](https://doi.org/10.48550/arxiv.2205.01556) predicts that outputs can reveal the sampled clients when local datasets are large. Round-wise loss attacks exist ([Suri 2022](https://doi.org/10.48550/arxiv.2206.03317), assuming full participation). The server knows the participation matrix ([Kerkouche 2023](https://doi.org/10.1145/3603216.3624964); [Lam 2021](https://doi.org/10.48550/arxiv.2106.06089)). The matched-accuracy reversal, and the measured gap between blind and schedule-known attackers, were not found. |
| N4 | Correlated-noise mechanisms (DP-FTRL, BLT, banded matrix factorization) against client inference at matched accuracy? | **Mechanism published; evaluation not found** | [McMahan 2024](https://doi.org/10.18653/v1/2024.emnlp-industry.64) (BLT in production FL), [Choquette-Choo 2024](https://doi.org/10.48550/arxiv.2310.06771), [Choquette-Choo 2023](https://doi.org/10.52202/075280-3271), [McKenna 2026](https://doi.org/10.48550/arxiv.2610.12712). All compare utility at a fixed formal guarantee, not empirical leakage at matched accuracy. |
| N5 | Personalization (private shared part, local head) as a client-inference defense? | **Partial** | [Bietti 2022](https://doi.org/10.48550/arxiv.2202.05318) proves a better privacy-accuracy tradeoff under user-level joint DP; [Liu 2022](https://doi.org/10.52202/068431-0429) covers cross-silo. Risks: [Ma 2026](https://doi.org/10.1016/j.neucom.2026.134557) infers label distributions from the shared part; [Jung 2025](https://doi.org/10.48550/arxiv.2503.09414) finds clustered PFL raises MIA risk for minorities. No CIA evaluation at matched personalized accuracy was found. |
| N6 | Client-level knowledge transfer (PATE-style vote aggregation) against client inference? | **Mechanism published; evaluation not found** | [Pan 2021 (FL-PATE)](https://doi.org/10.1109/globecom46510.2021.9685079); [Sun 2021](https://doi.org/10.24963/ijcai.2021/216). |
| N7 | New label-distribution defenses since v3? | **Baselines unchanged** | [Jiang 2024 (LDPM)](https://doi.org/10.1109/sp54263.2024.00113) and [Zheng 2023 (RR-Label)](https://doi.org/10.1109/tdsc.2023.3346692) remain the baselines; [Xu 2024](https://doi.org/10.1145/3589335.3651555) uses robust aggregation against distribution inference. |
| N8 | New FL membership defenses that a reviewer would cite? | **Related (record-level)** | [Li 2026 (CoFedMID)](https://doi.org/10.48550/arxiv.2601.06866) defends against trajectory-based record MIAs; [Kokin 2026](https://doi.org/10.1038/s41598-026-70584-5) compares local DP, central DP and secure aggregation at low client counts under final-model attacks. |

## Notes per question

**N1, the audit.** The claim "no published audit" can stay in the paper, dated. The journal version's own wording (no
formal metric-privacy guarantee; calibration only) is unchanged, so the audit leads with A-3 and A-7, as v3 decided.

**N2, the single draw.** The P1 result is best framed as an estimand problem (a pooled checkpoint ROC from one IN and one
OUT trajectory). The principle that defenses need adaptive, worst-case and repeated evaluation is published (Aerni
2024). The quantification in the paper's own setting is not.

**N3, sampling secrecy.** Write the P3 reversal as a measured consequence of a known assumption, not as a discovery.
Z1 adds the part that is new: on EuroSAT at 50 rounds, loss-trajectory attackers that do not know the schedule cannot
infer it (composite AUC 0.58-0.60 against 0.82 with the schedule). A two-parameter Gaussian model reproduces both
numbers and predicts that blind inference improves with the number of rounds, consistent with Hasırcıoğlu 2022. The
threat-model split (curious participant, schedule secret; server or colluder, schedule known) follows Kerkouche 2023.

**N4, correlated noise.** These mechanisms improve utility at a fixed formal guarantee. A-3's evidence suggests that
empirical leakage at matched accuracy depends on what the release carries about a client, not on how the noise is
calibrated. If so, correlated noise should leave leakage at matched accuracy unchanged. v4 tests this as a falsifiable
prediction (package V-N), not as a candidate defense.

**N5, personalization.** The direction is open for client inference, but Ma 2026 shows that the label-mix channel
(D-1) survives in the shared part. A v4 screen must therefore score the shared release with a label-mix (surrogate)
attacker, and must give every baseline the same local head fine-tuning, so that personalization is not credited with
accuracy it did not cause.
