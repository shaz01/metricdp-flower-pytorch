# Audit paper: points that need the owner

Agent L, 2026-12-06 (roadmap v6, W2). The paper (`PAPER.md`, draft 2) is **not final**; nothing here declares it so. No
numbers beyond committed artifacts; `check_numbers.py` passes (190 decimals, 0 missing).

## Decisions

1. **Framing.** Draft 2 leads with "metric privacy does not protect clients better than global DP" (A-3) and treats the
   original claim's failure (A-7) as second. Alternative: lead with A-7 (a published claim fails in its own setting),
   which is the more striking and more easily checked result, and present A-3 as the general finding. Your call.
2. **How strongly to word X1.** The pre-registered "configured protection removed" rule is **not met** at `R = 32` on
   EuroSAT (-0.005 [-0.026, +0.016]; the interval's lower end is below -0.02). The draft says "estimates sit at vanilla,
   intervals too wide". A1 (cut-down set, v6) does not extend `R`; the full attack-paper set (`R = 64`) would. Options:
   keep the cautious wording, or move X1 into the separate attack paper and keep one paragraph here.
3. **Venue and format; authors; related work.** Left blank (needs your list). Related work must cite the principle that
   amplification by subsampling needs a secret sample, membership inference in FL, and one-shot canary audits.
4. **Whether Section 8 (T-C) stays in this paper** once the attack paper exists, or becomes a pointer.
5. **LSMA in this paper.** Draft 2 reports LSMA as a bounded fixed-feature result (head passes at 0.843, fails at 0.714;
   chance accuracy on the CNN). L1's CIFAR-10 and rare-class panels decide whether it is worth more than a paragraph.

## Gaps a reviewer will raise

| Gap | Which package could close it |
|---|---|
| One small CNN per dataset, 48 slots, 50 rounds | none planned (a larger-model setting is a new decision) |
| Attacker class limited to loss and alignment on released models | A0 already tried more; no further plan |
| Cross-silo (3-5 clients): the A-3 instrument cannot compare mechanisms (loss attacker saturated, 20 pairs) | C1-0 memo: not measurable with the attackers built; a CPU-only 5-client head screen is costed (about 2 CPU-h) and awaits your decision |
| X1's "removed" rule unresolved at `R = 32` | the full attack-paper set (`R = 64`; 42 GPU-h) |
| LSMA on a single dataset and no rare-class holders | L1 |
| No formal guarantee on the CNN | structural; stated |

## Items for review before submission

- Figures: Figure 1-2 (v4), Figures 3-5 (this draft; `figures/`, tables in `tables/`), each with one plain-language
  claim; none generated from a number that is not in a committed analysis file.
- Section 3's settings table is still missing (`[Owner: insert...]`): the hyperparameters live in the v2/v3 reports.
- The A-7 statement "calibrated AUC 0.973-1.000" uses P1's 95% pair jackknife; its upper bounds above 1 are clipped in
  the paper's text only through the bootstrap column of Table 2.

## Update after roadmap v6 v1.1 and items 11-14 (2026-12-10)

- Item 2 above: R=64 on EuroSAT (item 9) is running on `feature/cia-v6-attack-r64`; the "removed" rule is decided there, not in this paper. Until it finishes, keep the cautious X1 wording.
- Item 4 above: the attack paper draft (`docs/cia-attack-paper-draft`) now carries the federation-size sweep, the formal statement (effective privacy loss unbounded in lambda unrepaired; repair (a) caps it at 2C*sqrt(T)/z), the best stealth attacker (oracle, noise ratio 0.48-0.64) and the filter-as-defense results. This favours moving Section 8 to a pointer.
- Numbers are in `reports/cia_v6_a1_attack.md` on `feature/cia-v6-attack`. Nothing was sent to the metric-privacy authors; a disclosure paragraph is drafted in the attack paper's Section 10 for your decision.

- **R = 64 resolved nothing (2026-12-10).** Attacked minus vanilla is -0.009 [-0.022, +0.005] at 2x and -0.013 [-0.030, +0.004] at 4x (`reports/cia_v6_a1_r64.md` on `feature/cia-v6-attack-r64`): the "removed" rule is still not met, so the cautious X1 wording stands and the attack paper keeps its title "Shrink".
- **Item 15 (fixed denominator) result (corrected 2026-12-11; the 2026-12-10 numbers mixed two machines).** The count channel is real and applies to global DP. At the paper's accuracy (`z = 0.024`) global DP's calibrated AUC falls from 0.973 to 0.780 [0.596, 0.964] and metric privacy's is 0.912 [0.831, 0.994]: the pre-registered reading gives **no verdict** there; at `z = 0.01` it gives "stands" (`reports/cia_v6_a7_fixed_denominator.md`). Both are in Section 5 and the abstract; A-3 leads. Your call: whether Section 5 stays a full result section or shrinks to a paragraph with the table.

- **Item 16 (A-7 at matched accuracy, count hidden) result (2026-12-12): inconclusive.** Metric privacy minus global DP at the paper's accuracy (0.690) is +0.031 [-0.057, +0.120] (44 pairs, 97.5%); the pooled-accuracy check (+0.035) and the 0.93 target (+0.098 [-0.038, +0.235], 20 pairs) read the same way (`reports/cia_v6_a7_matched.md` on `feature/cia-v6-a7-matched`). As decision 5 requires, the title, the abstract and Findings 1 and 3 now agree with it: the working title is back to "Metric Privacy Does Not Protect Clients Better Than Global DP" (agrees with every setting), Finding 1 says the 3-client setting is unresolved, Finding 3 limits "adds nothing" to 8 clients. Your call: the final title; whether Table 2c stays in Section 5.

- **Item 10 (FEMNIST by writer, full design) result (2026-12-12).** Attacker valid (0.838 [0.804, 0.873]); feature skew carries signal beyond the label mix (surrogate minus real -0.191 [-0.272, -0.110]). A-3 equivalence is **not shown**: the useful-accuracy target (0.318) is outside metric privacy's curve, and the one testable target (0.063, near-chance models) reads "metric privacy leaks less" by the pre-registered words, -0.033 [-0.064, -0.002] (two-way bootstrap [-0.061, +0.006] includes 0). Added to Table 1, Finding 1 and the abstract with those caveats (`reports/cia_v6_a1_femnist.md` on `feature/cia-v6-femnist`). Your call: whether the title "Metric Privacy Does Not Protect Clients Better Than Global DP" still stands with this cell (I kept it: the cell is at near-chance accuracy and not robust to the two-way bootstrap), and whether to run metric privacy below 1x on FEMNIST (for example 0.5x, 32 runs, about 2.3 GPU-h) to make the useful-accuracy target testable.

- **FEMNIST with metric privacy at 0.5x (decision 7, 2026-12-13).** Target (b), accuracy 0.318, is now bracketed: metric privacy minus global DP is -0.003 [-0.016, +0.011], "equivalent within 0.03" (two-way bootstrap [-0.024, +0.017], `d'` ratio 0.98). Target (a), 0.063, is unchanged (-0.033 [-0.064, -0.002], near-chance models). FEMNIST now joins A-3's equivalent settings in the abstract, Finding 1, Table 1 and the claim map; the title "Metric Privacy Does Not Protect Clients Better Than Global DP" agrees and is kept (your call as before).
