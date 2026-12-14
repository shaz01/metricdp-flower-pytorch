"""Render reports/cia_v7_p6_formal_privacy.md from formal_privacy.json (no number is typed by hand)."""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
data = json.loads((HERE / "formal_privacy.json").read_text())
rows = data["rows"]


def fmt_mu(x):
    if x is None:
        return "-"
    return f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def fmt_eps(x):
    if x is None:
        return "-"
    return f"{x:.1f}"


def fmt_z(z):
    return f"{z:.6g}"


LEGEND = {}


def label(source):
    if source not in LEGEND:
        LEGEND[source] = f"C{len(LEGEND) + 1}"
    return LEGEND[source]


def datadir(text):
    # keep only the first path and the directories
    first = text.split(" (+")[0]
    parts = first.split("/")
    base = "/".join(parts[:3])
    if "dirs:" in text:
        dirs = text.split("dirs: ")[1].rstrip(")")
        return dirs
    return base


lines = []
w = lines.append
w("# P6: formal client-level privacy of every setting in the combined paper")
w("")
w("Branch `docs/cia-paper-supervisor`. Script: `results/cia_v7/p6_formal/compute_formal.py` (computes) and "
  "`results/cia_v7/p6_formal/make_report.py` (renders this file); numbers: `results/cia_v7/p6_formal/formal_privacy.json`. "
  "Every number below is copied from that JSON; nothing is typed by hand. CPU only.")
w("")
w("## Protocol")
w("")
w("The noise multiplier z, rounds T, clipping norm C, active count N (the public denominator), sampling rate q and weighting "
  "of every row are read from the committed run manifests or run JSONs (counts of runs and directories in the last column), "
  "not from memory. The guarantee is computed with `metricdp_pytorch/accounting.py`, at delta = 1e-5, under add/remove-one-client "
  "adjacency:")
w("")
w("- Full participation, equal weights, fixed public denominator N, noise std z C / N: mu = sqrt(T) / z "
  "(`accounting.gdp_mu`), epsilon = `accounting.gdp_epsilon(mu, 1e-5)`.")
w("- Poisson client sampling at q (denominator q N, secret sample): `SubsampledGaussian(z, q, T)`; mu = `dominating_mu` "
  "(delta floor 1e-10), epsilon = `epsilon(..., method='pld')`. Run with a 90 s limit per setting; below the library's "
  f"noise floor (z < {0.05}) or on timeout the setting is reported as not computed (vacuous), with the CLT mu as an "
  "approximation only (not a bound).")
w("- Private median (repair b): mu = sqrt(T) hypot(q_max / z, 1 / bit_noise_std) "
  "(`private_metric_strategy.py:19-25`, proof `research/cia_review_2026-10/theory/private_dispersion.md`).")
w("- Metric privacy: noise depends on the submissions (d_t), so there is no formal guarantee. Its \"effective mu\" "
  "= sqrt(sum_t mu_t^2) with mu_t = (C / N) / (realized noise std of round t) = d_t / z, from the recorded per-round noise "
  "std: a description of the deployed noise, not a DP guarantee.")
w("")
w("Rounding: mu to 1 decimal when >= 10, else 2 decimals; epsilon to 1 decimal. `-` = no formal number. "
  "Level names: CNN rows give noise std / (base ratio C) as multiples of 0.001546 (`results/cia_v2/randomized_inclusion/runner.py:50`); "
  "head rows give global DP's nominal mu at T = 10; Alzheimer rows give z.")
w("")
w("## Cross-check against the paper's Appendix A")
w("")
cc = data["cross_check"]
w("| level | computed mu (z = level x 0.001546 x 32, T = 50) | paper |")
w("|---|---|---|")
for key in ("1x", "2x", "4x", "8x", "16x"):
    w(f"| {key} | {fmt_mu(cc[key])} | {fmt_mu(cc['paper_appendix_A'][key])} |")
w("")
w(f"Reproduces Appendix A: {cc['reproduces']}. Frozen head global DP at mu = 2, T = 10: computed mu values "
  f"{', '.join(fmt_mu(x) for x in cc['frozen_head_mu2_values'])}.")
w("")
w("## Table")
w("")
w("`C1`.. are the code sources listed after the table. The last column gives the data directories (first manifest or run JSON is in "
  "the JSON file).")
w("")
w("| setting | mechanism | level | z | T | C | denominator | sampling | mu | epsilon at 1e-5 | notes / assumptions | code | data |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: (r["setting"], r["mechanism"], r["z"], str(r["level"]))):
    mu = r["mu"]
    eps = r["epsilon"]
    notes = r["notes"]
    if r.get("mu_if_equal_weights") is not None:
        notes += (f" [mu if equal weights: {fmt_mu(r['mu_if_equal_weights'])}, epsilon {fmt_eps(r['epsilon_if_equal_weights'])}]")
    if r["formal"].startswith("no"):
        notes = f"**{r['formal']}**. " + notes
    elif "not computable" in r["formal"]:
        notes = "**guarantee exists but is not computed**. " + notes
    w(f"| {r['setting']} | {r['mechanism']} | {r['level']} | {fmt_z(r['z'])} | {r['T']} | {r['C']:.6g} | {r['denominator']} | "
      f"{r['sampling_rate']:g} | {fmt_mu(mu)} | {fmt_eps(eps)} | {notes} | {label(r['source'])} | {datadir(r['data'])} |")
w("")
w("Code sources:")
w("")
for source, tag in LEGEND.items():
    w(f"- `{tag}`: {source}")
w("")
w("## Effective mu of metric privacy (not a guarantee)")
w("")
w("sqrt(sum_t ((C / N) / std_t)^2) over the recorded rounds; median and range over the listed runs "
  "(the first 8 runs per level for the CNNs, the first 64 per arm for the head). Global DP's mu at the same z is given for reference.")
w("")
w("| setting | data dir | z | T | runs | effective mu median | min | max | global DP mu at same z | example file |")
w("|---|---|---|---|---|---|---|---|---|---|")
for e in data["metric_privacy_effective_mu_cnn"]:
    w(f"| {e['setting']} | {e['source_dir']} | {fmt_z(e['z'])} | {e['T']} | {e['runs']} | {fmt_mu(e['effective_mu_median'])} | "
      f"{fmt_mu(e['effective_mu_min'])} | {fmt_mu(e['effective_mu_max'])} | {fmt_mu(e['global_dp_mu_same_z'])} | `{e['example_file']}` |")
w("")
w("| head setting | arm | level | z | T | runs | effective mu median | min | max | global DP mu at same z | example file |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for e in data["metric_privacy_effective_mu_head"]:
    w(f"| {e['setting']} | {e['arm']} | {e['level']} | {fmt_z(e['z'])} | {e['T']} | {e['runs']} | {fmt_mu(e['effective_mu_median'])} | "
      f"{fmt_mu(e['effective_mu_min'])} | {fmt_mu(e['effective_mu_max'])} | {fmt_mu(e['global_dp_mu_same_z'])} | `{e['example_file']}` |")
w("")
w("## Assumptions and what the numbers do not cover")
w("")
w("1. The formal statement needs an equal-weight average over a fixed public denominator and a clipped update of norm at most C per client. "
  "The CNN and head runs satisfy this (`aggregation_weighting=equal`, N = the public active count). The guarantee is for the "
  "release of the sequence of global models; it does not cover the attacker's side information (a secret participation schedule, "
  "labels, the public initialization).")
w("2. Randomized inclusion: every one of the N active clients takes part in every round (full participation); which 16 of the 32 "
  "candidates are active is fixed per replicate and public in the design, so the add/remove adjacency is over a fixed set and "
  "no amplification is claimed. Only the composite and `ss` rows use Poisson sampling.")
w("3. Alzheimer MRI uses example-weighted averaging. One client's contribution is then w_i C with w_i the data-dependent share "
  "(and removing a client reweights the others), so the equal-weight formula does not apply; rows give the equal-weight number only as a "
  "labelled assumption. The 20-pair runs (`cia_v3/paper_setting`) also divide the noise by the realized client count n_t, "
  "which depends on who participates: no formal guarantee even with equal weights. The fixed-denominator runs (N = 3) remove the "
  "second problem but not the first.")
w("4. Metric privacy (every setting) has data-dependent noise: no formal guarantee; effective mu is descriptive.")
w("5. Settings whose z is below the accounting library's range (composite with q = 0.25 at z < 0.05, and larger z where the PLD "
  "timed out) are not computed; they are vacuous at any useful reading, and their notes give the CLT mu where it fits a float.")
w("6. The head's clip C is selected per setting on a separate tuning layout (`experiments/frozen_head/runner.py:189`); C is public "
  "and does not enter mu. The private-median head rows use the q_max and bit noise recorded in each run JSON (`options`).")
w("7. LSMA, the label-mechanism rows and the 100-round Alzheimer runs of `results/cia_v2/alzheimer` are not covered: LSMA is not a "
  "client-level DP release and the 100-round runs are not in the paper.")
(ROOT / "reports" / "cia_v7_p6_formal_privacy.md").write_text("\n".join(lines) + "\n")
print(f"wrote report with {len(rows)} rows")
