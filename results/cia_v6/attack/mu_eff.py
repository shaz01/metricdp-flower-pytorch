"""A1 item 12: the formal statement (see the proposition in the attack paper, Section 5a) and its overlay on committed measurements.

Setting. Round t releases ``sum_i clip_C(u_i)/n + N(0, sigma_t^2 I)`` with ``sigma_t = z C / (n d_t)``, ``d_t`` the largest pairwise model
distance (mean over layers of the Euclidean layer distance). Adding or removing one participant moves the sum by at most ``C/n`` in
L2, so the Gaussian mechanism has ``mu_t = (C/n) / sigma_t = d_t / z`` and T adaptively composed rounds give (Dong, Roth, Su)
``mu = sqrt(sum_t mu_t^2) = sqrt(T) d_rms / z`` with ``d_rms`` the root-mean-square of the ``d_t``.

Proposition. (i) One participant who submits ``theta + u + v`` with ``||v|| = lambda sqrt(2) s`` (random direction, ``s`` its update size)
has ``d_t >= lambda sqrt(2) s - (s + s_max)`` by the triangle inequality, so ``mu_eff(lambda) >= sqrt(T) (lambda sqrt(2) s -
s - s_max) / z`` grows linearly and without bound; the noise ``sigma_t`` falls as ``1/lambda``. (ii) With repair (a) (``d_t`` measured on
``theta + clip_C(u)``) every pairwise distance is at most ``2C``, hence ``mu_t <= 2C / z`` and ``mu_eff <= 2 C sqrt(T) / z``
for every lambda. The formal ``mu`` is a worst case over the attacker's choice; the canary audit estimates the empirical ``mu``.

This script writes ``tables/mu_eff_overlay.csv``: the predicted growth ``mu_eff(lambda) / mu_eff(0) = d_rms(lambda) / d_rms(0)`` from the
measured distance ratios (item 5, head; item 6, EuroSAT) next to the measured noise ratio and, for EuroSAT, the canary estimates.

    PYTHONPATH="$PWD" uv run --no-sync python -m results.cia_v6.attack.mu_eff
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows() -> list[dict]:
    out = []
    for r in csv.DictReader((HERE / "tables" / "dose_response.csv").open()):
        if r["arm"] != "mpinf":
            continue
        d = float(r["distance_ratio"])
        out.append({"source": f"head dose-response (mu {r['mu']})", "lambda": float(r["lambda"]), "predicted_mu_ratio": d,
                    "noise_ratio": float(r["noise_ratio"]), "implied_noise_ratio": 1.0 / d, "estimated_mu_ratio_all_iterates": "",
                    "estimated_mu_ratio_final": "", "auc": float(r["auc"])})
    canary = json.loads((HERE / "canary_under_attack.json").read_text())["configs"]
    for lv, e in canary.items():
        d = e["distance_mean"] / e["unattacked"]["distance_mean"]
        out.append({"source": f"EuroSAT canary audit ({lv})", "lambda": 10.0, "predicted_mu_ratio": d, "noise_ratio": e["noise_ratio"],
                    "implied_noise_ratio": 1.0 / d, "estimated_mu_ratio_all_iterates": e["mu_ratio_all_iterates"],
                    "estimated_mu_ratio_final": e["mu_ratio_final"], "auc": ""})
    return out


if __name__ == "__main__":
    rs = rows()
    with (HERE / "tables" / "mu_eff_overlay.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    for r in rs:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
