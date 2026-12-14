"""Tier 3 design support (CPU, seconds): noise multiplier z for epsilon 4 and 8 at delta 1e-5 (PLD, add/remove-one-client)
for candidate participation schemes, and the resulting per-coordinate noise std over C, also in units of the paper's
EuroSAT noise ratio 0.001546 ("1x"). Writes noise_options.json next to this file.
Run: uv run --no-sync python results/cia_v7/tier3/noise_options.py
"""
import json
from pathlib import Path

from metricdp_pytorch import accounting as A

UNIT = 0.001546  # results/cia_v2/randomized_inclusion/runner.py:50 (noise std / C at the 1x level)
OPTIONS = [  # name, population N, sampling rate q, rounds T
    ("EuroSAT CNN, 32 clients, full participation (current)", 32, 1.0, 50),
    ("EuroSAT CNN, 1000 clients, q = 0.05", 1000, 0.05, 300),
    ("FEMNIST, 3550 writers, q = 0.1", 3550, 0.1, 100),
]
out = []
for name, n, q, t in OPTIONS:
    for eps in (4.0, 8.0):
        z = A.noise_multiplier_for_epsilon(eps, 1e-5, sampling_rate=q, rounds=t)
        std_over_c = z / (q * n)  # noise std z C / (q N), expected cohort q N
        out.append({"option": name, "N": n, "q": q, "T": t, "epsilon": eps, "delta": 1e-5, "z": round(z, 4),
                    "expected_cohort": q * n, "noise_std_over_C": round(std_over_c, 5),
                    "in_units_of_1x": round(std_over_c / UNIT, 2)})
        print(out[-1])
Path(__file__).with_name("noise_options.json").write_text(json.dumps(out, indent=1) + "\n")
