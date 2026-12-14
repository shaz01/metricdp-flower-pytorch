"""P6: formal client-level privacy (mu-GDP, epsilon at delta = 1e-5) for every setting of the combined paper.

    uv run --no-sync python results/cia_v7/p6_formal/compute_formal.py

Reads the committed run manifests / run JSONs (noise multiplier z, rounds T, clip C, active count N, sampling rate,
weighting, denominator) and computes the guarantee with ``metricdp_pytorch.accounting``. Writes ``formal_privacy.json``
next to this file and prints a short summary. Deterministic; CPU only.

Formal statement used (add/remove-one-client adjacency): the server releases ``sum_i clip(u_i, C) / N + N(0, (z C / N)^2)``
with a public fixed ``N`` and equal client weights, so one client moves the release by at most ``C / N`` and every round is
``(1 / z)``-GDP; ``T`` rounds are ``sqrt(T) / z``-GDP (``accounting.gdp_mu``). With Poisson client sampling at rate ``q``
(denominator ``q N``) the release is the Poisson-subsampled Gaussian; ``accounting.dominating_mu`` (delta floor 1e-10) and
``accounting.epsilon(..., method="pld")`` give the numbers. Metric privacy has data-dependent noise: no formal guarantee;
its "effective mu" is sqrt(sum_t mu_t^2) with mu_t = (C / N) / (realized noise std of round t) = d_t / z.
"""

from __future__ import annotations

import json
import math
import re
import signal
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from metricdp_pytorch import accounting  # noqa: E402

DELTA = 1e-5
OUT = Path(__file__).resolve().parent / "formal_privacy.json"
RES = ROOT / "results"
BASE_RATIO = 0.001546  # results/cia_v2/randomized_inclusion/runner.py:50

CODE_CNN = ("results/cia_v2/randomized_inclusion/runner.py:348-349 (z = ratio * N_active * q; equal weights; "
            "N_active = 32 public); clip 5 from run manifests' hyperparams.clipping_norm")
CODE_HEAD = "experiments/frozen_head/fedavg.py:223-224,296 (denominator = num_slots, or q * num_slots; equal weights)"
CODE_ALZ = ("metricdp_pytorch/globaldp_strategy.py:46-49 (fixed noise denominator, opt-in); "
            "experiments/reproduce/runner.py:84-85 (default weighting num-examples)")
CODE_PMED = "metricdp_pytorch/private_metric_strategy.py:19-25 (mu_round = hypot(q_max / z, 1 / bit_noise_std))"

rows: list[dict] = []


PLD_SECONDS = 25
SUBSAMPLED_Z_FLOOR = 0.2  # measured: a PLD at q = 0.25, T = 50 and z = 0.049 did not finish in 3.5 min (7 GB)  # a PLD for z below about 0.1 at q < 1 needs gigabytes; such settings are reported as not computed


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout


def subsampled(mech):
    """``(mu, epsilon, note)`` of a Poisson-subsampled Gaussian, or ``(None, None, reason)`` when the PLD is infeasible."""
    try:
        clt = f"{accounting.mu_clt(mech.noise_multiplier, mech.sampling_rate, mech.rounds):.3g}"
    except OverflowError:
        clt = "overflows a float"
    if mech.noise_multiplier < SUBSAMPLED_Z_FLOOR:
        return None, None, (f"z below {SUBSAMPLED_Z_FLOOR} at q < 1: PLD not computed (infeasible), "
                            f"vacuous (CLT mu {clt}, an approximation, not a bound)")
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(PLD_SECONDS)
    try:
        mu = accounting.dominating_mu(mech).mu
        eps = accounting.epsilon(mech, DELTA, method="pld")
        if not (math.isfinite(mu) and math.isfinite(eps)):
            return None, None, "PLD overflowed: vacuous"
        return mu, eps, ""
    except (_Timeout, MemoryError):
        return None, None, (f"PLD not computed within {PLD_SECONDS} s at this small z: vacuous "
                            f"(CLT mu {clt}, an approximation, not a bound)")
    finally:
        signal.alarm(0)


def gdp_row(setting, mechanism, level, z, T, C, N, q, weighting, source, data, notes="", extra=None):
    mech = accounting.SubsampledGaussian(z, q, T)
    if q == 1.0:
        mu = accounting.gdp_mu(z, T)
        eps = accounting.gdp_epsilon(mu, DELTA)
    else:
        mu, eps, why = subsampled(mech)
        notes = (notes + "; " + why).strip("; ") if why else notes
    row = dict(setting=setting, mechanism=mechanism, level=level, z=z, T=T, C=C, denominator=N, sampling_rate=q,
               weighting=weighting, formal="yes" if mu is not None else "yes (not computable here)", mu=mu, epsilon=eps, notes=notes, source=source, data=data)
    row.update(extra or {})
    rows.append(row)
    return row


def no_guarantee(setting, mechanism, level, z, T, C, N, q, weighting, source, data, notes="", extra=None):
    row = dict(setting=setting, mechanism=mechanism, level=level, z=z, T=T, C=C, denominator=N, sampling_rate=q,
               weighting=weighting, formal="no", mu=None, epsilon=None, notes=notes, source=source, data=data)
    row.update(extra or {})
    rows.append(row)
    return row


def load(path):
    with open(path) as handle:
        return json.load(handle)


# --- 1. CNN settings (EuroSAT, CIFAR-10, FEMNIST, 8 clients) read from run manifests ------------------------------------

DATASET = {"eurosat_cnn": "EuroSAT CNN", "cifar10_cnn": "CIFAR-10 CNN", "femnist_cnn": "FEMNIST CNN"}
PRIVACY_LABEL = {"global-dp": "global DP", "metric-privacy": "metric privacy", "subsampled-global-dp": "subsampled global DP (composite)",
                 "private-median": "private median (repair b)"}
CNN_DIRS = ["cia_v2/frontier", "cia_v2/composite/results", "cia_v2/mechanisms", "cia_v3/cifar10", "cia_v3/robustness",
            "cia_v4/every_round", "cia_v4/noise_channel", "cia_v5/canary_audit", "cia_v5/dispersion_inflation",
            "cia_v5/q3t", "cia_v6/attack", "cia_v6/attack_r64", "cia_v6/femnist"]
NAME = re.compile(r"__(?P<privacy>global-dp|metric-privacy|subsampled-global-dp|private-median)__(?P<agg>[a-z\-]+)__clients-(?P<n>\d+)"
                  r"__seed-\d+__nm(?P<nm>[0-9p]+)__clip(?P<clip>\w+)__rounds-(?P<T>\d+)__epochs-\d+__.*?(?P<data>eurosat_cnn|cifar10_cnn|femnist_cnn)$")
groups: dict[tuple, dict] = defaultdict(lambda: {"count": 0, "dirs": set(), "first": None})
for sub in CNN_DIRS:
    for manifest in sorted((RES / sub).rglob("manifest.json")):
        if "pilot" in manifest.parts:
            continue
        match = NAME.search(manifest.parent.name)
        if not match:
            continue
        info = load(manifest)
        z, T, C = float(info["noise_multiplier"]), int(info["rounds"] if "rounds" in info else match["T"]), float(info["hyperparams"]["clipping_norm"])
        active = len(info["active"]) if "active" in info else int(match["n"])
        q = float(info.get("sampling_rate", 1.0))
        key = (match["data"], match["privacy"], round(z, 6), T, C, active, q, sub.split("/")[0] + "/" + sub.split("/")[1])
        g = groups[key]
        g["count"] += 1
        g["first"] = g["first"] or str(manifest.relative_to(ROOT))

by_setting: dict[tuple, dict] = defaultdict(lambda: {"count": 0, "dirs": set(), "first": None})
for (data, privacy, z, T, C, active, q, directory), g in groups.items():
    key = (data, privacy, z, T, C, active, q)
    s = by_setting[key]
    s["count"] += g["count"]
    s["dirs"].add(directory)
    s["first"] = s["first"] or g["first"]


def level_label(z, active):
    ratio = z / (active * 1.0)
    return f"{ratio / BASE_RATIO:g}x"


for (data, privacy, z, T, C, active, q), s in sorted(by_setting.items()):
    if privacy == "private-median":
        continue  # handled below with its own accounting
    ratio_level = f"{z / (active * q) / BASE_RATIO:g}x"  # noise std on the average = ratio * C
    common = dict(setting=f"{DATASET[data]}, {active} active clients, {T} rounds", mechanism=PRIVACY_LABEL[privacy],
                  level=ratio_level, z=z, T=T, C=C, N=active, q=q, weighting="equal (aggregation_weighting=equal)",
                  source=CODE_CNN, data=f"{s['first']} (+{s['count'] - 1} runs; dirs: {', '.join(sorted(s['dirs']))})")
    if privacy == "metric-privacy":
        no_guarantee(**common, notes="data-dependent noise z C / (N d_t); see effective mu")
    elif privacy == "global-dp":
        gdp_row(**common, notes="full participation, public denominator N (32 active slots)")
    else:
        gdp_row(**common, notes=f"Poisson sampling q={q:g}, denominator q N = {q * active:g}; mu is the dominating mu (delta floor 1e-10)")

# private median on the CNN: q_max = 1.0 (runner.py median bounds 0.3, 0.03, 1.0), bit noise share 0.1
for (data, privacy, z, T, C, active, q), s in sorted(by_setting.items()):
    if privacy != "private-median":
        continue
    if data != "eurosat_cnn":
        continue
    q_max, share = 1.0, 0.1
    bit_std = math.sqrt((1 - share) / share) / (q_max / z)
    mu_round = math.hypot(q_max / z, 1 / bit_std)
    mu = math.sqrt(T) * mu_round
    rows.append(dict(setting=f"{DATASET[data]}, {active} active clients, {T} rounds", mechanism=PRIVACY_LABEL[privacy],
                     level=f"{z / active / BASE_RATIO:g}x", z=z, T=T, C=C, denominator=active, sampling_rate=1.0,
                     weighting="equal", formal="yes (by the cited proof)", mu=mu, epsilon=accounting.gdp_epsilon(mu, DELTA),
                     notes="q_max = 1.0 (EuroSAT private-median bounds, runner.py:51-52), median-bit budget share 0.1 "
                           "(private_metric_strategy.py:43); mu = sqrt(T) q_max / (z sqrt(0.9))",
                     source=CODE_PMED, data=f"{s['first']} (+{s['count'] - 1} runs; dirs: {', '.join(sorted(s['dirs']))})"))

# --- 2. effective mu of metric privacy on the CNNs, from the realized noise std of every round ---------------------------

def effective_mu_cnn(limit=8):
    results = []
    sel = defaultdict(list)
    for sub in ("cia_v2/frontier", "cia_v4/every_round", "cia_v3/cifar10", "cia_v6/femnist"):
        for manifest in sorted((RES / sub).rglob("manifest.json")):
            m = NAME.search(manifest.parent.name)
            if not m or m["privacy"] != "metric-privacy" or "pilot" in manifest.parts:
                continue
            info = load(manifest)
            key = (m["data"], round(float(info["noise_multiplier"]), 6), sub)
            if len(sel[key]) < limit:
                sel[key].append(manifest.parent)
    for (data, z, sub), dirs in sorted(sel.items()):
        values, files = [], []
        for d in dirs:
            run = d / f"{d.name}.json"
            if not run.exists():
                continue
            tm = load(run)["train_metrics"]
            C = float(load(d / "manifest.json")["hyperparams"]["clipping_norm"])
            stds = [tm[str(t)]["metric-dp-noise-stdv"] for t in range(1, len(tm) + 1)]
            n = int(load(run)["metadata"]["num_clients"])
            values.append(math.sqrt(sum(((C / n) / s) ** 2 for s in stds)))
            files.append(str(run.relative_to(ROOT)))
        if values:
            T = len(stds)
            results.append(dict(setting=DATASET[data], source_dir=f"results/{sub}", z=z, T=T, runs=len(values),
                                effective_mu_median=statistics.median(values), effective_mu_min=min(values),
                                effective_mu_max=max(values), global_dp_mu_same_z=accounting.gdp_mu(z, T), example_file=files[0]))
    return results


# --- 3. frozen head (levels named by global DP's mu) ---------------------------------------------------------------------

HEAD_DIRS = [("cia_v3/formal_cia/results/runs", "frozen head, EuroSAT (formal CIA)"),
             ("cia_v5/dispersion_inflation/results/head_runs", "frozen head, EuroSAT (dispersion inflation)"),
             ("cia_v6/attack/small_head", "frozen head, small federation"),
             ("cia_v4/cohort/head/results/runs", "frozen head, cohort study")]
ARM_NAME = re.compile(r"^(?P<arm>[a-z0-9\-]+?)-mu(?P<mu>[0-9.]+)(?:_n(?P<n>\d+))?_r\d+\.json$")
GDP_ARMS, MP_ARMS = ("gdp", "gdpinf"), ("mp", "mpinf", "mpinf2", "mpinf10", "mpalt", "mpclip", "mpclipinf")
head_groups: dict[tuple, list[Path]] = defaultdict(list)
for sub, _ in HEAD_DIRS:
    for path in sorted((RES / sub).glob("*.json")):
        m = ARM_NAME.match(path.name)
        if m:
            head_groups[(sub, m["arm"], float(m["mu"]), m["n"])].append(path)

head_effective = []
for (sub, arm, nominal, n), files in sorted(head_groups.items()):
    first = load(files[0])
    config = first["config"]
    z, T, C, slots = float(config["noise_multiplier"]), int(config["rounds"]), float(config["clip"]), int(config["num_slots"])
    options = first.get("options") or {}
    if isinstance(options, str):
        options = {}
    q = float(options.get("sampling_rate", 1.0)) if isinstance(options, dict) else 1.0
    label = dict(HEAD_DIRS)[sub]
    common = dict(setting=f"{label}, {slots} slots/active, {T} rounds", level=f"mu={nominal:g}", z=z, T=T, C=C, N=slots,
                  q=q, weighting="equal", source=CODE_HEAD,
                  data=f"{files[0].relative_to(ROOT)} (+{len(files) - 1} runs; client label n={n})")
    if arm in GDP_ARMS and q == 1.0:
        row = gdp_row(mechanism=f"global DP ({arm})", notes="full participation, public denominator = slots", **common)
        row["nominal_mu_check"] = abs(row["mu"] - nominal) < 1e-6 * max(1.0, nominal)
    elif arm.startswith("ss"):
        # sampling rate is not stored in the head JSONs; the driver fixes q = 0.25 (formal_cia.py:39)
        row = gdp_row(mechanism=f"Poisson-sampled global DP ({arm})", **{**common, "q": 0.25},
                      notes="q = 0.25 from experiments/frozen_head/formal_cia.py:39 (not stored in the JSON); noise std z C / (q N)")
        row["nominal_mu_check"] = None if row["mu"] is None else abs(row["mu"] - nominal) < 0.01 * nominal
    elif arm.startswith("pmed"):
        opt = first["options"]["median"]
        mu_round = math.hypot(opt["maximum"] / z, 1 / opt["bit_noise_std"])
        mu = math.sqrt(T) * mu_round
        rows.append(dict(setting=common["setting"], mechanism=f"private median ({arm})", level=common["level"], z=z, T=T, C=C,
                         denominator=slots, sampling_rate=1.0, weighting="equal", formal="yes (by the cited proof)", mu=mu,
                         epsilon=accounting.gdp_epsilon(mu, DELTA), q_max=opt["maximum"], bit_noise_std=opt["bit_noise_std"],
                         notes="mu = sqrt(T) hypot(q_max / z, 1 / bit_noise_std) from the run's recorded median parameters "
                               "(first run of the group)", source=CODE_PMED, data=common["data"]))
    elif arm in MP_ARMS or arm.startswith("mp"):
        no_guarantee(mechanism=f"metric privacy ({arm})", notes="data-dependent noise z C / (N d_t)", **common)
        mus = []
        for path in files[:64]:
            run = load(path)
            stds = run.get("noise_std_by_round")
            if stds:
                mus.append(math.sqrt(sum(((C / slots) / s) ** 2 for s in stds)))
        if mus:
            head_effective.append(dict(setting=common["setting"], arm=arm, level=common["level"], z=z, T=T, runs=len(mus),
                                       effective_mu_median=statistics.median(mus), effective_mu_min=min(mus),
                                       effective_mu_max=max(mus), global_dp_mu_same_z=accounting.gdp_mu(z, T),
                                       example_file=str(files[0].relative_to(ROOT))))
    # arms vanilla, ss-free, mpalt etc. without a guarantee statement are covered by the branches above or are noise-free

# frozen head, 480 pseudo-clients and the head's tuning runs use the same z = sqrt(T) / mu (runner.py:190).

# --- 4. Alzheimer MRI, 3 clients, 20 rounds ----------------------------------------------------------------------------

ALZ = re.compile(r"__(?P<privacy>global-dp|metric-privacy)__fedavg__clients-(?P<n>\d+)__seed-\d+__nm(?P<nm>[0-9p]+)__clip5__rounds-20__")
alz_groups: dict[tuple, dict] = defaultdict(lambda: {"count": 0, "first": None})
for sub in ("cia_v3/paper_setting", "cia_v6/a7_fixed_denominator", "cia_v6/a7_matched", "cia_v6/attack"):
    for manifest in sorted((RES / sub).rglob("manifest.json")):
        m = ALZ.search(manifest.parent.name)
        if not m:
            continue
        info = load(manifest)
        z = float(info["noise_multiplier"]) if "noise_multiplier" in info else float(m["nm"].replace("p", "."))
        denominator = info.get("noise_denominator", "realized client count")
        key = (m["privacy"], z, str(denominator), sub)
        g = alz_groups[key]
        g["count"] += 1
        g["first"] = g["first"] or str(manifest.relative_to(ROOT))
for (privacy, z, denominator, sub), g in sorted(alz_groups.items()):
    if sub == "cia_v3/paper_setting" and z not in (0.01, 0.024):
        continue  # calibration pilots outside the paper's tables
    if sub == "cia_v6/attack" and privacy == "global-dp":
        continue
    fixed = denominator == "3"
    mu_equal = accounting.gdp_mu(z, 20)
    row = dict(setting="Alzheimer MRI, 3 clients (OUT worlds: 2), 20 rounds", mechanism=PRIVACY_LABEL[privacy],
               level=f"z={z:g}", z=z, T=20, C=5.0, denominator=(3 if fixed else "realized count n_t"), sampling_rate=1.0,
               weighting="num-examples (example-weighted)", source=CODE_ALZ,
               data=f"{g['first']} (+{g['count'] - 1} runs; {sub})")
    if privacy == "metric-privacy":
        row.update(formal="no", mu=None, epsilon=None, notes="data-dependent noise; no formal guarantee")
    elif fixed:
        row.update(formal="no (example-weighted); number only under equal weights", mu=None, epsilon=None,
                   mu_if_equal_weights=mu_equal, epsilon_if_equal_weights=accounting.gdp_epsilon(mu_equal, DELTA),
                   notes="noise z C / 3 with fixed N = 3, but the average is weighted by example counts, so one client's "
                         "contribution is not bounded by C / N (and removing a client reweights the others): the formal "
                         "statement does not apply; mu_if_equal_weights is sqrt(20) / z for an equal-weight average only")
    else:
        row.update(formal="no (example-weighted and realized-count denominator)", mu=None, epsilon=None,
                   mu_if_equal_weights=mu_equal, epsilon_if_equal_weights=accounting.gdp_epsilon(mu_equal, DELTA),
                   notes="noise z C / n_t with n_t the realized client count (3 IN, 2 OUT), example-weighted: no formal "
                         "guarantee; mu_if_equal_weights assumes a fixed public N and equal weights")
    rows.append(row)

cnn_effective = effective_mu_cnn()

# --- 5. cross-check against the paper's Appendix A -------------------------------------------------------------------

check = {}
for x in (1, 2, 4, 8, 16):
    z = x * BASE_RATIO * 32
    check[f"{x}x"] = round(accounting.gdp_mu(z, 50), 1)
head_mu2 = [r for r in rows if r["mechanism"].startswith("global DP") and r["level"] == "mu=2" and r["T"] == 10]
check["frozen_head_mu2_values"] = sorted({round(r["mu"], 6) for r in head_mu2})
check["paper_appendix_A"] = {"1x": 142.9, "2x": 71.5, "4x": 35.7, "8x": 17.9, "16x": 8.9}
check["reproduces"] = all(check[k] == check["paper_appendix_A"][k] for k in check["paper_appendix_A"])

OUT.write_text(json.dumps({"delta": DELTA, "rows": rows, "metric_privacy_effective_mu_cnn": cnn_effective,
                           "metric_privacy_effective_mu_head": head_effective, "cross_check": check}, indent=1, default=str))
print(f"rows: {len(rows)} (formal: {sum(1 for r in rows if r['formal'].startswith('yes'))}); "
      f"effective-mu groups: cnn {len(cnn_effective)}, head {len(head_effective)}")
print("cross-check:", check)
