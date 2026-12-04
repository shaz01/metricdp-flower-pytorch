"""Roadmap v4 Q5 pilot analysis (``PROTOCOL.md`` Section 4).

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.personalization.analyze            # pilot gate
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.personalization.analyze control    # Section 6
    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v4.personalization.analyze alignment  # Section 7
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from experiments.cia.audit_attacks import GATE_LEVEL, calibrated_scores, pair_jackknife, roc_auc, tpr_at_fpr
from research.cia_roadmap_v3.reanalysis import reanalyze as rz
from results.cia_v2.randomized_inclusion.analysis import load_audit
from results.cia_v2.randomized_inclusion.runner import design_matrix

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONFIG = "q5-pfl-vanilla"
CONTROL = "q5-vanilla-probe"
READING_THRESHOLD = 0.65
ALIGN_PFL, ALIGN_VANILLA = "q5b-pfl-vanilla", "q5b-vanilla"  # PROTOCOL.md Section 7
ALIGN_REPLICATES = tuple(range(16))
EFFECT_THRESHOLD = -0.05
REPLICATES = tuple(range(8))
GATE = 0.65
M2_VANILLA = 0.723


def reproduce():
    audit = load_audit(REPO / "results/cia_v2/frontier/results", config="vanilla")
    auc = round(float(roc_auc(calibrated_scores(audit.losses, audit.membership).ravel(), audit.membership.ravel())), 3)
    if auc != M2_VANILLA:
        raise SystemExit(f"reproduction failed: M2 vanilla {auc} != {M2_VANILLA}")
    return auc


def load(root=HERE / "results", config=CONFIG, replicates=REPLICATES, loss_key="shadow_loss",
         accuracy_key="test_accuracy", first_round=0):
    """The pilot's (or the control's) runs, a prefix of the R = 32 design: losses (C, R, T + 1) under ``loss_key``,
    membership, accuracies."""
    found = {}
    for path in sorted(Path(root).glob("*/manifest.json")):
        m = json.loads(path.read_text())
        if m["config"] == config and (path.parent / "complete.json").exists():
            found[m["replicate"]] = (path.parent, m)
    if sorted(found) != list(replicates):
        raise ValueError(f"{config}: replicates {sorted(found)}, expected {list(replicates)}")
    first = found[replicates[0]][1]
    candidates = first["candidates"]
    rounds = [t for t in first["checkpoint_rounds"] if t >= first_round]  # alignment starts at round 1
    design = design_matrix(first["replicates"], design_seed=first["design_seed"])[:, list(replicates)]
    losses = np.empty((len(candidates), len(replicates), len(rounds)))
    membership = np.zeros((len(candidates), len(replicates)), dtype=bool)
    global_acc, pers_mean, pers_min = [], [], []
    for j, r in enumerate(replicates):
        folder, m = found[r]
        index = {(x["round"], x["candidate"]): x for x in json.loads((folder / "measurements.json").read_text())}
        for c, cand in enumerate(candidates):
            membership[c, j] = cand in m["included"]
            losses[c, j] = [index[(t, cand)][loss_key] for t in rounds]
        global_acc.append(index[(rounds[-1], candidates[0])][accuracy_key])
        clients = json.loads((folder / f"{m['run_name']}.json").read_text())["client_evaluate_metrics"]
        per = list(map(float, clients[str(rounds[-1])]["per-client-eval_acc"]))
        pers_mean.append(float(np.mean(per)))
        pers_min.append(float(np.min(per)))
    if not np.array_equal(membership, design):
        raise ValueError("recorded inclusion differs from the design")
    top = np.isin(candidates, first["top_decile"])
    return {"losses": losses, "membership": membership, "rounds": rounds, "top": top,
            "global_accuracy": float(np.mean(global_acc)), "personalized_accuracy": float(np.mean(pers_mean)),
            "lowest_client_personalized": float(np.mean(pers_min))}


def attacker_summary(losses, membership, top):
    scores = calibrated_scores(losses, membership)
    out = {}
    for name, mask in (("all", np.ones(len(top), bool)), ("top_decile", top)):
        iv = pair_jackknife(scores[mask], membership[mask], roc_auc, level=GATE_LEVEL)
        out[f"auc_{name}"] = {"estimate": iv.estimate, "low": iv.low, "high": iv.high}
    out["tpr_at_1pct_fpr"] = tpr_at_fpr(scores, membership, 0.01)
    out["tpr_at_5pct_fpr"] = tpr_at_fpr(scores, membership, 0.05)
    return out


def analyze():
    reproduced = reproduce()
    data = load()
    every = [i for i, t in enumerate(data["rounds"]) if t % 5 == 0]
    a51 = attacker_summary(data["losses"], data["membership"], data["top"])
    a11 = attacker_summary(data["losses"][..., every], data["membership"], data["top"])
    gated = a51["auc_all"]["estimate"]
    out = {"reproduced_m2_vanilla_auc": reproduced, "config": CONFIG, "replicates": list(REPLICATES),
           "attacker_51": a51, "attacker_11": a11, "gate_threshold": GATE, "gate_statistic": gated,
           "gate": "pilot passes" if gated >= GATE else "no leakage to defend",
           "global_accuracy_probe": data["global_accuracy"], "personalized_accuracy": data["personalized_accuracy"],
           "lowest_client_personalized_accuracy": data["lowest_client_personalized"],
           "context_m2_vanilla_standard_attacker": M2_VANILLA}
    (HERE / "analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def control():
    """PROTOCOL.md Section 6: the pilot's body-probe attacker on non-personalized vanilla, same replicates and seeds."""
    reproduced = reproduce()
    pilot = load()
    probe = load(config=CONTROL)
    full = load(config=CONTROL, loss_key="full_shadow_loss", accuracy_key="full_test_accuracy")
    for d in (probe, full):
        if not np.array_equal(d["membership"], pilot["membership"]) or d["rounds"] != pilot["rounds"]:
            raise ValueError("the control's design differs from the pilot's")
    every = [i for i, t in enumerate(pilot["rounds"]) if t % 5 == 0]
    out = {"reproduced_m2_vanilla_auc": reproduced, "control": CONTROL, "pilot": CONFIG, "replicates": list(REPLICATES)}
    for name, d in (("control_probe", probe), ("control_full_model", full), ("pilot_probe", pilot)):
        out[name] = {"attacker_51": attacker_summary(d["losses"], d["membership"], d["top"]),
                     "attacker_11": attacker_summary(d["losses"][..., every], d["membership"], d["top"])}

    def scored(d):
        return rz.Scored(calibrated_scores(d["losses"], d["membership"]), d["membership"], np.zeros(len(REPLICATES)))

    out["paired_pilot_minus_control_probe_51"] = rz.paired_auc_difference(scored(pilot), scored(probe))
    out["paired_control_probe_minus_full_51"] = rz.paired_auc_difference(scored(probe), scored(full))
    out["accuracy"] = {"control_full_model_global": full["global_accuracy"],
                       "control_probe_global": probe["global_accuracy"],
                       "control_client_mean": probe["personalized_accuracy"],
                       "control_lowest_client": probe["lowest_client_personalized"],
                       "pilot_personalized": pilot["personalized_accuracy"],
                       "pilot_lowest_client": pilot["lowest_client_personalized"],
                       "pilot_probe_global": pilot["global_accuracy"]}
    statistic = out["control_probe"]["attacker_51"]["auc_all"]["estimate"]
    paired = out["paired_pilot_minus_control_probe_51"]
    if statistic < READING_THRESHOLD:
        reading = "probe attacker too weak"
    elif paired["high"] < 0:
        reading = "personalization removes the probe-visible footprint"
    else:
        reading = "inconclusive at 8 replicates"
    out.update({"reading_statistic": statistic, "reading_threshold": READING_THRESHOLD, "reading": reading})
    (HERE / "control_analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def alignment():
    """PROTOCOL.md Section 7.3-7.4: validation V on vanilla, effect E = personalized minus vanilla (body alignment)."""
    reproduced = reproduce()

    def get(config, key, accuracy_key="test_accuracy"):
        first = 1 if key.endswith("alignment") else 0
        return load(config=config, replicates=ALIGN_REPLICATES, loss_key=key, accuracy_key=accuracy_key,
                    first_round=first)

    attackers = {ALIGN_PFL: ("shadow_alignment", "surrogate_alignment", "shadow_loss"),
                 ALIGN_VANILLA: ("shadow_alignment", "surrogate_alignment", "shadow_loss", "full_shadow_loss",
                                 "full_shadow_alignment")}
    data = {(c, k): get(c, k) for c, keys in attackers.items() for k in keys}
    membership = data[(ALIGN_VANILLA, "shadow_alignment")]["membership"]
    if any(not np.array_equal(d["membership"], membership) for d in data.values()):
        raise ValueError("configurations differ in design")
    out = {"reproduced_m2_vanilla_auc": reproduced, "replicates": list(ALIGN_REPLICATES), "attackers": {}}
    for (config, key), d in data.items():
        rounds = d["rounds"]
        tenth = [i for i, t in enumerate(rounds) if t % 5 == 0 and t > 0]
        out["attackers"].setdefault(config, {})[key] = {
            "rounds": len(rounds),
            "all_rounds": attacker_summary(d["losses"], d["membership"], d["top"]),
            "every_5th_round": attacker_summary(d["losses"][..., tenth], d["membership"], d["top"])}

    def scored(d):
        return rz.Scored(calibrated_scores(d["losses"], d["membership"]), d["membership"],
                         np.zeros(len(ALIGN_REPLICATES)))

    body_v, body_p = data[(ALIGN_VANILLA, "shadow_alignment")], data[(ALIGN_PFL, "shadow_alignment")]
    validation = out["attackers"][ALIGN_VANILLA]["shadow_alignment"]["all_rounds"]["auc_all"]["estimate"]
    effect = rz.paired_auc_difference(scored(body_p), scored(body_v))
    out["paired"] = {
        "effect_E_pfl_minus_vanilla_body_alignment": effect,
        "pfl_minus_vanilla_label_mix_alignment": rz.paired_auc_difference(
            scored(data[(ALIGN_PFL, "surrogate_alignment")]), scored(data[(ALIGN_VANILLA, "surrogate_alignment")])),
        "vanilla_body_alignment_minus_full_loss": rz.paired_auc_difference(
            scored(body_v), scored(data[(ALIGN_VANILLA, "full_shadow_loss")])),
        "vanilla_body_alignment_minus_full_alignment": rz.paired_auc_difference(
            scored(body_v), scored(data[(ALIGN_VANILLA, "full_shadow_alignment")]))}
    acc_v = get(ALIGN_VANILLA, "full_shadow_loss", accuracy_key="full_test_accuracy")
    out["accuracy"] = {"vanilla_full_model_global": acc_v["global_accuracy"],
                       "vanilla_client_mean": acc_v["personalized_accuracy"],
                       "vanilla_lowest_client": acc_v["lowest_client_personalized"],
                       "vanilla_probe_global": data[(ALIGN_VANILLA, "shadow_loss")]["global_accuracy"],
                       "pfl_personalized": body_p["personalized_accuracy"],
                       "pfl_lowest_client": body_p["lowest_client_personalized"],
                       "pfl_probe_global": data[(ALIGN_PFL, "shadow_loss")]["global_accuracy"]}
    if validation < READING_THRESHOLD:
        reading = "body attacker still too weak"
    elif effect["estimate"] <= EFFECT_THRESHOLD and effect["high"] < 0:
        reading = "personalization reduces the body's footprint"
    elif effect["low"] <= 0 <= effect["high"]:
        reading = "personalization does not reduce the body's footprint (no detectable difference)"
    else:
        reading = "personalization does not reduce the body's footprint"
    out.update({"validation_V": validation, "validation_threshold": READING_THRESHOLD, "effect_E": effect,
                "effect_threshold": EFFECT_THRESHOLD, "reading": reading})
    (HERE / "alignment_analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


if __name__ == "__main__":
    command = sys.argv[1:]
    print(json.dumps(control() if command == ["control"] else alignment() if command == ["alignment"] else analyze(),
                     indent=1))
