"""Regenerate three figures for the combined paper from the committed figure scripts, with corrected text only.

    PYTHONPATH="$PWD" uv run --no-sync --with matplotlib python research/cia_paper_combined/make_figures.py

- figures/d4_threat_models.pdf: figure_d4() of results/cia_v4/paper/figures.py without its footer, which names internal
  report paths and run-set codes.
- figures/lsma_head.pdf and figures/x1_eurosat.pdf: fig5() and fig4() of research/cia_paper_draft/make_figures.py with
  neutral titles. The old LSMA title ("leaks less than global DP at 0.843 (not at 0.714)") states the decision made with
  the strongest of four attackers, but the figure plots the standard attacker, under which LSMA is also lower at 0.714.
  The old X1 title ("lifts the AUC to vanilla's level") is stronger than the R = 64 rerun supports.

Data, marks and axes are unchanged; the scripts' CSV side outputs are not rewritten. Each text change must apply exactly
once, or the script stops.
"""

from pathlib import Path
import importlib.util

import matplotlib.axes
import matplotlib.figure

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = HERE / "figures"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# d4: drop the footer
v4 = load("v4_figures", "results/cia_v4/paper/figures.py")
fig = v4.figure_d4()
footers = [t for t in fig.texts if "Pair jackknife 97.5%" in t.get_text()]
if len(footers) != 1:
    raise SystemExit(f"d4: expected one footer, found {len(footers)}")
footers[0].remove()
fig.savefig(FIG / "d4_threat_models.pdf", bbox_inches="tight")

# lsma_head and x1_eurosat: replace two titles
TITLES = {
    "On a frozen head LSMA leaks less than global DP at 0.843 (not at 0.714)":
        "Frozen EuroSAT head, standard attacker: attack AUC against accuracy",
    "One participant cuts metric privacy's noise to 15-18% and lifts the AUC to vanilla's level (T-C)":
        "One participant cuts metric privacy's noise to 15-18% of its unattacked level (T-C)",
}
used = {k: 0 for k in TITLES}
orig_set_title, orig_suptitle = matplotlib.axes.Axes.set_title, matplotlib.figure.Figure.suptitle


def swap(text):
    if text in TITLES:
        used[text] += 1
        return TITLES[text]
    return text


matplotlib.axes.Axes.set_title = lambda self, label, *a, **k: orig_set_title(self, swap(label), *a, **k)
matplotlib.figure.Figure.suptitle = lambda self, t, *a, **k: orig_suptitle(self, swap(t), *a, **k)

draft = load("draft_figures", "research/cia_paper_draft/make_figures.py")
draft.OUT = FIG / "_tmp"
draft.OUT.mkdir(exist_ok=True)
draft.table = lambda *a, **k: None
draft.fig4()
draft.fig5()
if any(n != 1 for n in used.values()):
    raise SystemExit(f"title replacements not applied exactly once: {used}")
for name in ("x1_eurosat", "lsma_head"):
    (draft.OUT / f"{name}.pdf").replace(FIG / f"{name}.pdf")
for leftover in draft.OUT.iterdir():
    leftover.unlink()
draft.OUT.rmdir()
print("wrote d4_threat_models.pdf, x1_eurosat.pdf, lsma_head.pdf")
