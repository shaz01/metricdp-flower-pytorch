"""Randomized-inclusion CIA audit runs (CIA roadmap v2, Section 2 item 3). Plans unless --execute.

EuroSAT, label-Dirichlet alpha 0.3, the seed-42 layout, 48 canonical clients, 50 rounds, FedAvg
with equal weights. Thirty-two candidates (fixed below) are IN in half of the replicates; the other
16 clients always take part. In the fixed-count design (default) every replicate includes
exactly 16 candidates, so every run has 32 active clients and a public denominator. (Owner
delegation 2026-10-17, ESCALATION.md: 32 candidates instead of the roadmap's 16, for power.)

Randomness: the layout, the initial model, the server test split and the shadow samples are
public and shared (``layout-seed`` = ``init-seed`` = 42). Each replicate draws its own
``client_seed`` and ``noise_seed`` from ``(design_seed, replicate)``, so no two runs of one
configuration share private randomness; the same replicate of two configurations shares them
(allowed across configurations, to reduce the variance of differences).

Each run scores every candidate's shadow sample (10% of its training records, stratified,
without augmentation) at rounds 0, 5, ..., 50, plus optional label-matched public surrogates.

``--dataset alzheimer`` (owner decision 8, 2026-10-20) runs the same design on Alzheimer MRI with its own layout,
candidates, model and shadow fraction (``PROFILES``); EuroSAT is the default and its plans and manifests are unchanged.

CIA roadmap v3, P0 (default-off, so committed plans and manifests are unchanged): ``--dataset cifar10`` (decision 2),
``--checkpoint-every 1`` (shadow scores at every round, standard v3 item 4) and ``--in-count 8`` or ``24`` (a balanced
design with that many candidates IN per replicate, for P3's interference check). ``--always-in-count k`` (v3 P3
follow-up, ROADMAP decision 7) keeps only the first ``k`` of the 16 non-candidate slots, so the active count can be held
fixed across IN counts.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np

from experiments.cia.inclusion import balanced_design
from experiments.reproduce.matrix import Combo
from experiments.reproduce.matrix import Hyperparams
from results.contest_at_scale.auc_frontier.alzheimer_remove import HYPERPARAMS as ALZHEIMER_HYPERPARAMS
from results.contest_at_scale.auc_frontier.eurosat_remove import HYPERPARAMS

ALPHA = 0.3
SLOTS = 48
LAYOUT_SEED = 42
ROUNDS = 50
CHECKPOINT_ROUNDS = tuple(range(0, ROUNDS + 1, 5))
SHADOW_FRACTION = 0.10
FRONTIER_RATIO = 0.001546  # noise std / clipping norm at the v1 EuroSAT frontier (WP2, WP6)
DATA_MODULE = "results.cia_v2.randomized_inclusion.data:create_data_module"
MODEL_MODULE = "experiments.reproduce.eurosat_cnn:create_model"
PRIVACY_MODES = ("vanilla", "global-dp", "metric-privacy", "private-median", "subsampled-global-dp", "lsma")  # lsma: v5 S2
# WP3's private median (A1): initial median client distance and its public bounds. v1's EuroSAT metric-privacy runs at
# 48 clients logged pairwise client distances with median 0.39-0.53, so client-to-global distances near 0.3.
MEDIAN_QUANTILE, MEDIAN_QUANTILE_MIN, MEDIAN_QUANTILE_MAX = 0.3, 0.03, 1.0
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCHEMA = 1
# v4 Q5 (results/cia_v4/personalization/PROTOCOL.md): FedRep head epochs and the body probe.
FEDREP_HEAD_EPOCHS = 1
PERSONAL_HEADS = "personal_heads"
PROBE_C, PROBE_MAX_ITER = 1.0, 2000
SCORING_MODES = ("loss", "probe", "alignment")  # v4 Q5: alignment = PROTOCOL.md Section 7's update-alignment attacker


def select_candidates(sizes, others=27):
    """The top decile by record count (5 of 48), then ``others`` of the other 43 by size quantile.

    The others are sorted by ascending size and picked at ranks ``round((k + 0.5) * 43 / others)``,
    k = 0..others-1 (Python rounding, half to even); ties break by client ID.
    """
    by_size = sorted(sizes, key=lambda t: (-sizes[t], t))
    top = tuple(by_size[:5])
    rest = sorted(by_size[5:], key=lambda t: (sizes[t], t))
    return top, tuple(rest[round((k + 0.5) * len(rest) / others)] for k in range(others))


# Fixed before any run from the seed-42 layout (partition_summary(0.3, 48, 42)): top decile 23 (1,150 records),
# 7 (1,089), 40 (917), 18 (873), 33 (864); then 27 by size quantile, 100 to 809 records. The 16-candidate panel of
# the roadmap's specification (top decile plus 1, 22, 16, 31, 47, 28, 27, 8, 29, 25, 43) is a subset.
TOP_DECILE = (23, 7, 40, 18, 33)
CANDIDATES = TOP_DECILE + (17, 1, 44, 22, 46, 39, 16, 6, 31, 20, 5, 47, 14, 28, 36, 27, 24, 2, 8, 34, 29, 35, 9, 25,
                           13, 43, 37)


# Alzheimer MRI (owner decision 8, setup chosen 2026-10-21 after results/cia_v2/alzheimer/ESCALATION.md: alpha 1.0,
# 100 rounds). Fixed before any gated run from the seed-42 layout with at least 10 records per client
# (partition_summary(1.0, 48, 42, min_records=10)) by the same rule: top decile 4 (311 records), 29 (255), 31 (236),
# 22 (223), 15 (208); then 27 by size quantile, 19 to 203 records.
ALZHEIMER_TOP_DECILE = (4, 29, 31, 22, 15)
ALZHEIMER_CANDIDATES = ALZHEIMER_TOP_DECILE + (11, 21, 2, 38, 12, 37, 10, 13, 6, 35, 42, 47, 24, 9, 20, 27, 5, 39, 23, 45,
                                               32, 18, 43, 41, 30, 26, 0)

# CIFAR-10 (roadmap v3 decision 2, P0). Fixed before any run from the seed-42 layout with at least 10 records per client
# (results/cia_v3/infra/tables/cifar10_partition_summary.json) by the same rule: top decile 26 (2,454 records), 27
# (2,098), 36 (1,773), 12 (1,765), 45 (1,704); then 27 by size quantile, 269 to 1,699 records.
CIFAR10_TOP_DECILE = (26, 27, 36, 12, 45)
CIFAR10_CANDIDATES = CIFAR10_TOP_DECILE + (24, 11, 16, 37, 5, 23, 2, 1, 17, 3, 6, 21, 25, 40, 46, 14, 34, 15, 30, 0, 42, 7,
                                           19, 9, 20, 41, 33)


# FEMNIST by writer (roadmap v6 version 1.1, item 10). Fixed before any run from the seed-42 writer layout
# (results.cia_v6.femnist.data.partition_summary()): top decile 30 (405 records), 15 (394), 46 (393), 21 (360), 10 (350);
# then 27 by size quantile (select_candidates), 137 to 327 records.
FEMNIST_TOP_DECILE = (30, 15, 46, 21, 10)
FEMNIST_CANDIDATES = FEMNIST_TOP_DECILE + (25, 39, 8, 35, 1, 29, 34, 43, 31, 17, 47, 40, 6, 12, 14, 45, 9, 41, 11, 23, 22,
                                           13, 3, 0, 2, 38, 19)


CANARY_UNOBSERVED = 200  # v5 X2
CANARY_SEED = 2026120406  # v5 X2: public to the auditor, separate from every noise seed

@dataclass(frozen=True)
class DatasetProfile:
    """What differs between datasets; the design (slots, alpha, layout seed, rounds, R) does not."""

    name: str
    data_module: str
    model_module: str
    hyperparams: Hyperparams
    top_decile: tuple[int, ...]
    candidates: tuple[int, ...]
    shadow_fraction: float
    median_quantile: tuple[float, float, float]  # private median: initial, minimum, maximum
    alpha: float = ALPHA
    rounds: int = ROUNDS
    checkpoint_every: int = 5  # Alzheimer: every 10 of 100 rounds, so the attacker sees 11 checkpoints as on EuroSAT


PROFILES = {
    "eurosat": DatasetProfile("eurosat", DATA_MODULE, MODEL_MODULE, HYPERPARAMS, TOP_DECILE, CANDIDATES,
                              SHADOW_FRACTION, (MEDIAN_QUANTILE, MEDIAN_QUANTILE_MIN, MEDIAN_QUANTILE_MAX)),
    # Shadow fraction 25%: at 10% the smallest candidates get 1 image (median 8); at 25%, 3 (median 20). Private
    # median: the calibration's metric-privacy runs logged median pairwise client distances of 0.50-0.65 (EuroSAT
    # about 0.46), so EuroSAT's 0.3 in [0.03, 1.0] scales to 0.4 in [0.04, 1.3] (results/cia_v2/alzheimer/STATE.md).
    "alzheimer": DatasetProfile("alzheimer", DATA_MODULE, "experiments.reproduce.paper_cnn:create_model",
                                ALZHEIMER_HYPERPARAMS, ALZHEIMER_TOP_DECILE, ALZHEIMER_CANDIDATES, 0.25, (0.4, 0.04, 1.3),
                                alpha=1.0, rounds=100, checkpoint_every=10),
    # EuroSAT's hyperparameters (the same values as results/contest_at_scale/dirichlet_comparison's CIFAR-10 runs) and
    # shadow fraction. The private-median settings are EuroSAT's placeholders: no v3 package runs private median here.
    # v5 S4: EuroSAT's partition, candidates and hyperparameters, plus a fixed per-client feature transform.
    "eurosat_skew": DatasetProfile("eurosat_skew", DATA_MODULE, MODEL_MODULE, HYPERPARAMS, TOP_DECILE, CANDIDATES,
                                   SHADOW_FRACTION, (MEDIAN_QUANTILE, MEDIAN_QUANTILE_MIN, MEDIAN_QUANTILE_MAX)),
    "cifar10": DatasetProfile("cifar10", DATA_MODULE, "experiments.reproduce.cifar10_cnn:create_model", HYPERPARAMS,
                              CIFAR10_TOP_DECILE, CIFAR10_CANDIDATES, SHADOW_FRACTION,
                              (MEDIAN_QUANTILE, MEDIAN_QUANTILE_MIN, MEDIAN_QUANTILE_MAX)),
    # v6 item 10: EuroSAT's hyperparameters and shadow fraction; writers are the clients (alpha is unused).
    "femnist": DatasetProfile("femnist", DATA_MODULE, "experiments.reproduce.femnist_cnn:create_model", HYPERPARAMS,
                              FEMNIST_TOP_DECILE, FEMNIST_CANDIDATES, SHADOW_FRACTION,
                              (MEDIAN_QUANTILE, MEDIAN_QUANTILE_MIN, MEDIAN_QUANTILE_MAX)),
}


def design_matrix(replicates, *, design_seed, fixed_count=True, in_count=None):
    """``(len(CANDIDATES), replicates)`` inclusion matrix, rows in ``CANDIDATES`` order.

    ``in_count`` (v3 P0) other than half the candidates gives ``block_design``; the default is the committed design.
    """
    candidates = len(CANDIDATES)
    if in_count is None or in_count == candidates // 2:
        return balanced_design(candidates, replicates, seed=design_seed, fixed_count=fixed_count)
    if not fixed_count:
        raise ValueError("an IN count needs the fixed-count design")
    return block_design(candidates, replicates, in_count, seed=design_seed)


def block_design(candidates, replicates, in_count, *, seed):
    """Every replicate includes exactly ``in_count`` candidates; every candidate is IN in ``replicates * in_count /
    candidates`` replicates.

    For ``in_count`` below half, each block of ``candidates / in_count`` replicates splits a fresh random permutation of
    the candidates into groups of ``in_count``, so each candidate is IN once per block. Above half, the design is the
    complement of the ``candidates - in_count`` design with the same seed.
    """
    if not 0 < in_count < candidates:
        raise ValueError("in_count must be between 0 and the number of candidates")
    if 2 * in_count > candidates:
        return ~block_design(candidates, replicates, candidates - in_count, seed=seed)
    block = candidates // in_count
    if candidates % in_count or replicates % block:
        raise ValueError(f"in_count {in_count} needs it to divide {candidates} and replicates divisible by {block}")
    rng = np.random.default_rng(seed)
    design = np.zeros((candidates, replicates), dtype=bool)
    for start in range(0, replicates, block):
        for offset, group in enumerate(np.split(rng.permutation(candidates), block)):
            design[group, start + offset] = True
    check_design(design, in_count)
    return design


def check_design(design, in_count):
    """Refuse a design whose replicates do not each include ``in_count`` candidates, whose candidates are not IN equally
    often, or that repeats a replicate."""
    candidates, replicates = design.shape
    if (design.sum(axis=0) != in_count).any():
        raise ValueError(f"every replicate must include exactly {in_count} candidates")
    if (design.sum(axis=1) * candidates != replicates * in_count).any():
        raise ValueError(f"every candidate must be IN in {replicates * in_count / candidates:g} replicates")
    if len({column.tobytes() for column in design.T}) != replicates:
        raise ValueError("two replicates include the same candidates")


def replicate_seeds(design_seed, replicate):
    """``(client_seed, noise_seed)`` of one replicate: independent draws, shared across configurations."""
    client_seed, noise_seed = np.random.SeedSequence([int(design_seed), int(replicate)]).generate_state(2)
    return int(client_seed), int(noise_seed)


@dataclass(frozen=True, kw_only=True)
class InclusionRun(Combo):
    config: str
    replicate: int
    replicates: int
    design_seed: int
    included: tuple[int, ...]
    active: tuple[int, ...]
    client_seed: int
    noise_seed: int
    noise_ratio: float
    sampling_rate: float = 1.0  # CIA v2 B1: Poisson client sampling (subsampled-global-dp only)
    contribution_cap: int = 0  # CIA v2 B5: records per client per round (0 = off)
    logit_tau: float = 0.0  # CIA v2 B5: logit-adjusted local loss (0 = off)
    dataset: str = "eurosat"
    alpha: float = ALPHA  # the profile's (EuroSAT 0.3, Alzheimer 1.0); other values for the AZ diagnosis only
    in_count: int = len(CANDIDATES) // 2  # v3 P0: candidates IN per replicate
    checkpoint_every: int = 0  # v3 P0: shadow scoring interval (0 = the profile's)
    always_in_count: int | None = None  # v3 P3 follow-up: non-candidate slots that take part (None = all)
    personalization: str = "none"  # v4 Q5: "fedrep" keeps heads local and scores a body probe
    scoring: str = "loss"  # v4 Q5: "probe" (control) or "alignment" (PROTOCOL.md Section 7) scoring; training unchanged
    class_logging: bool = False  # v5 S2: per-class shadow losses and per-class mean test log-probabilities
    local_steps: int = 0  # v5 S2 pilot: optimizer steps per local training (per class under LSMA); 0 = epochs
    lsma_warm_rounds: int = 0  # v5 S2 warm-start pilot: global DP rounds before LSMA
    inflation_lambda: float = 0.0  # v5 X1 (T-C): the first always-in non-candidate inflates the distance (0 = off)
    inflation_mode: str = "always"  # v5 X1: "always" or "alternate" (odd rounds)
    distance_on_clipped: bool = False  # v5 X1 repair (a): metric privacy's distance on clipped models
    canary_count: int = 0  # v5 X2: observed canaries (0 = off)
    canary_in_distance: bool = False  # v5 X2: metric privacy's d_t includes the canaries
    layout_seed: int = LAYOUT_SEED  # v7 E4: partition, init, server split and shadow samples (default: the original 42)

    @property
    def inflation_client(self):
        """v5 X1: the attacker, the lowest-numbered non-candidate slot, active in every replicate."""
        return min(set(range(SLOTS)) - set(self.profile.candidates))

    @property
    def checkpoints(self):
        return checkpoint_rounds(self.hyperparams.rounds, self.checkpoint_every or self.profile.checkpoint_every)

    @property
    def profile(self):
        return PROFILES[self.dataset]

    def runner_args(self, **kwargs):
        profile = {"alpha": self.alpha, "clients": SLOTS, "partition_seed": self.layout_seed, "active": list(self.active)}
        if self.dataset != "eurosat":
            profile["dataset"] = self.dataset
        args = (*super().runner_args(**kwargs),
                "--partition-profile", json.dumps(profile, sort_keys=True),
                "--layout-seed", str(self.layout_seed), "--init-seed", str(self.layout_seed),
                "--client-seed", str(self.client_seed), "--noise-seed", str(self.noise_seed),
                # 2026-10-22: a failed client stops the run (Flower would aggregate the others silently).
                "--require-all-clients")
        if self.privacy == "private-median":
            # The fixed active count is public, so it is the mechanism's slot denominator.
            initial, minimum, maximum = self.profile.median_quantile
            args = (*args, "--num-slots", str(self.num_clients), "--median-quantile", str(initial),
                    "--median-quantile-min", str(minimum), "--median-quantile-max", str(maximum))
        if self.privacy == "subsampled-global-dp":
            args = (*args, "--sampling-rate", repr(self.sampling_rate))
        if self.contribution_cap:
            args = (*args, "--contribution-cap", str(self.contribution_cap))
        if self.logit_tau:
            args = (*args, "--logit-adjustment-tau", repr(self.logit_tau))
        if self.inflation_lambda:  # v5 X1
            if self.inflation_client not in self.active:
                raise ValueError("the inflating client must be active")
            args = (*args, "--inflation-client", str(self.inflation_client), "--inflation-lambda",
                    repr(self.inflation_lambda), "--inflation-mode", self.inflation_mode)
        if self.distance_on_clipped:  # v5 X1 repair (a)
            args = (*args, "--metric-distance-on-clipped")
        if self.canary_count:  # v5 X2
            args = (*args, "--canary-count", str(self.canary_count), "--canary-unobserved", str(CANARY_UNOBSERVED),
                    "--canary-seed", str(CANARY_SEED))
            if self.canary_in_distance:
                args = (*args, "--canary-in-distance")
        if self.personalization == "fedrep":  # v4 Q5
            args = (*args, "--personalization", "fedrep", "--head-epochs", str(FEDREP_HEAD_EPOCHS),
                    "--personal-state-dir", str(Path(kwargs["output_dir"]) / PERSONAL_HEADS))
        if self.local_steps:  # v5 S2 pilot
            args = (*args, "--local-steps", str(self.local_steps))
        if self.lsma_warm_rounds:  # v5 S2 warm-start pilot
            args = (*args, "--lsma-warm-rounds", str(self.lsma_warm_rounds))
        return (*args, "--log-noise-diagnostics") if self.privacy != "vanilla" else args


def build_runs(*, config, privacy, noise_ratio, replicates, design_seed, replicate_subset=None, rounds=None,
               dataset="eurosat", alpha=None, contribution_cap=0, logit_tau=0.0, sampling_rate=1.0, in_count=None,
               checkpoint_every=0, always_in_count=None, personalization="none", scoring="loss",
               inflation_lambda=0.0, inflation_mode="always", distance_on_clipped=False, canary_count=0,
               canary_in_distance=False,
               class_logging=False, local_steps=0, lsma_warm_rounds=0, layout_seed=LAYOUT_SEED):
    if privacy not in PRIVACY_MODES:
        raise ValueError(f"privacy must be one of {PRIVACY_MODES}")
    if personalization not in ("none", "fedrep"):
        raise ValueError("personalization must be 'none' or 'fedrep'")
    if scoring not in SCORING_MODES:
        raise ValueError(f"scoring must be one of {SCORING_MODES}")
    if inflation_lambda < 0 or inflation_mode not in ("always", "alternate"):
        raise ValueError("inflation_lambda must be >= 0 and inflation_mode 'always' or 'alternate'")
    if distance_on_clipped and privacy != "metric-privacy":
        raise ValueError("distance_on_clipped applies to metric-privacy only")
    if canary_in_distance and (privacy != "metric-privacy" or not canary_count):
        raise ValueError("canary_in_distance needs metric-privacy and canaries")
    if canary_count and privacy not in ("global-dp", "metric-privacy"):
        raise ValueError("canaries need global-dp or metric-privacy")
    if privacy == "vanilla" and noise_ratio:
        raise ValueError("vanilla takes no noise")
    if privacy == "lsma" and noise_ratio < 0:
        raise ValueError("LSMA takes a noise ratio >= 0 (0: no server noise, counts still noised)")
    if privacy not in ("vanilla", "lsma") and not noise_ratio > 0:
        raise ValueError("DP runs need a positive noise ratio")
    if (privacy == "subsampled-global-dp") != (sampling_rate != 1.0) or not 0 < sampling_rate <= 1:
        raise ValueError("subsampled-global-dp needs a sampling rate in (0, 1), and only it takes one")
    profile = PROFILES[dataset]
    rounds = profile.rounds if rounds is None else rounds
    alpha = profile.alpha if alpha is None else alpha
    in_count = len(profile.candidates) // 2 if in_count is None else in_count
    if checkpoint_every < 0:
        raise ValueError("checkpoint_every must be positive (0 = the profile's)")
    design = design_matrix(replicates, design_seed=design_seed, in_count=in_count)
    selected = range(replicates) if replicate_subset is None else sorted(set(replicate_subset))
    always_in = sorted(set(range(SLOTS)) - set(profile.candidates))
    if always_in_count is not None:
        if not 0 <= always_in_count <= len(always_in):
            raise ValueError(f"always_in_count must be between 0 and {len(always_in)}")
        always_in = always_in[:always_in_count]
    runs = []
    for j in selected:
        if not 0 <= j < replicates:
            raise ValueError(f"replicate {j} outside the design")
        included = tuple(sorted(c for c, row in zip(profile.candidates, design) if row[j]))
        active = tuple(sorted(always_in + list(included)))
        client_seed, noise_seed = replicate_seeds(design_seed, j)
        runs.append(InclusionRun(
            name_prefix=f"ri-{config}-d{design_seed}-rep{j:02d}", num_clients=len(active), partition="non-iid",
            privacy=privacy, aggregation="fedavg", seed=layout_seed,
            # Noise std r C on the released average, independent of the active count (compute_stdv divides by it;
            # B1 divides by the expected sample q N, so its multiplier is r q N).
            noise_multiplier=noise_ratio * len(active) * sampling_rate, hyperparams=replace(profile.hyperparams, rounds=rounds),
            data_module=profile.data_module, model_module=profile.model_module, aggregation_weighting="equal",
            config=config, replicate=j, replicates=replicates, design_seed=design_seed, included=included, active=active,
            client_seed=client_seed, noise_seed=noise_seed, noise_ratio=noise_ratio, dataset=dataset, alpha=alpha,
            contribution_cap=contribution_cap, logit_tau=logit_tau, sampling_rate=sampling_rate, in_count=in_count,
            checkpoint_every=checkpoint_every, always_in_count=always_in_count, personalization=personalization,
            scoring=scoring, inflation_lambda=inflation_lambda, inflation_mode=inflation_mode,
            distance_on_clipped=distance_on_clipped, canary_count=canary_count,
            canary_in_distance=canary_in_distance,
            class_logging=class_logging, local_steps=local_steps, lsma_warm_rounds=lsma_warm_rounds,
            layout_seed=layout_seed,
        ))
    return runs


def without_augmentation(dataset):
    """The same records with any training augmentation switched off (through Subset wrappers)."""
    from torch.utils.data import Subset

    if isinstance(dataset, Subset):
        return Subset(without_augmentation(dataset.dataset), dataset.indices)
    transform = getattr(dataset, "transform", None)
    if dataclasses.is_dataclass(transform) and getattr(transform, "augment", False):
        clone = copy.copy(dataset)
        clone.transform = dataclasses.replace(transform, augment=False)
        return clone
    return dataset


def _num_classes(model):
    from torch import nn

    return [module for module in model.modules() if isinstance(module, nn.Linear)][-1].out_features


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def checkpoint_rounds(rounds, every=5):
    """Rounds 0, ``every``, 2 ``every``, ... up to ``rounds``, plus the last round."""
    return sorted({r for r in range(0, rounds + 1, every)} | {rounds})


def manifest(run, surrogates):
    pinned = _manifest(run, surrogates)
    if run.privacy == "private-median":
        initial, minimum, maximum = run.profile.median_quantile
        pinned["median_quantile"] = {"initial": initial, "minimum": minimum, "maximum": maximum,
                                     "num_slots": run.num_clients}
    if run.dataset != "eurosat":
        pinned["dataset"] = run.dataset
    if run.alpha != ALPHA:
        pinned["alpha"] = run.alpha
    local = {key: value for key, value in (("contribution_cap", run.contribution_cap), ("logit_tau", run.logit_tau))
             if value}
    if local:  # B5 only, so earlier manifests stay unchanged
        pinned["local_training"] = local
    if run.privacy == "subsampled-global-dp":  # B1 only
        pinned["sampling_rate"] = run.sampling_rate
    if run.in_count != len(run.profile.candidates) // 2:  # v3 P3 only
        pinned["in_count"] = run.in_count
    if run.always_in_count is not None:  # v3 P3 follow-up only
        pinned["always_in_count"] = run.always_in_count
    if run.personalization != "none":  # v4 Q5 only
        pinned["personalization"] = {"method": run.personalization, "head_epochs": FEDREP_HEAD_EPOCHS,
                                     "probe": {"model": "multinomial logistic regression", "C": PROBE_C,
                                               "max_iter": PROBE_MAX_ITER, "split_seed": run.layout_seed}}
    if run.inflation_lambda:  # v5 X1 only
        pinned["inflation"] = {"client": run.inflation_client, "lambda": run.inflation_lambda,
                               "mode": run.inflation_mode,
                               "size": "lambda sqrt(2) x own update size (mean layer-wise metric)"}
    if run.distance_on_clipped:  # v5 X1 repair (a) only
        pinned["distance_on_clipped"] = True
    if run.canary_count:  # v5 X2 only
        pinned["canaries"] = {"observed": run.canary_count, "unobserved": CANARY_UNOBSERVED, "seed": CANARY_SEED,
                              "in_distance": run.canary_in_distance}
    if run.local_steps:  # v5 S2 pilot only
        pinned["local_steps"] = run.local_steps
    if run.lsma_warm_rounds:  # v5 S2 warm-start pilot only
        pinned["lsma_warm_rounds"] = run.lsma_warm_rounds
    if run.class_logging:  # v5 S2 only
        pinned["class_logging"] = "per-class shadow losses and per-class mean test log-probabilities per checkpoint"
    if run.scoring != "loss":  # v4 Q5 control and Section 7 only
        pinned["scoring"] = {"method": "body probe and full model",
                             "probe": {"model": "multinomial logistic regression", "C": PROBE_C,
                                       "max_iter": PROBE_MAX_ITER, "split_seed": run.layout_seed}}
        if run.scoring == "alignment":
            pinned["scoring"].update({"method": "update alignment (body), body probe and full model",
                                      "surrogate_pool": "probe-evaluation half"})
    return pinned


def _manifest(run, surrogates):
    return {"schema": SCHEMA, "run_name": run.run_name(), "config": run.config, "privacy": run.privacy,
            "noise_ratio": run.noise_ratio, "noise_multiplier": run.noise_multiplier, "replicate": run.replicate,
            "replicates": run.replicates, "design_seed": run.design_seed, "candidates": list(run.profile.candidates),
            "top_decile": list(run.profile.top_decile),
            "included": list(run.included), "active": list(run.active), "slots": SLOTS,
            "layout_seed": run.layout_seed, "init_seed": run.layout_seed, "client_seed": run.client_seed,
            "noise_seed": run.noise_seed,
            "checkpoint_rounds": run.checkpoints,
            "shadow_fraction": run.profile.shadow_fraction, "shadow_augmentation": False, "surrogates": surrogates,
            "hyperparams": asdict(run.hyperparams), "score_direction": "lower loss indicates IN"}


def _adjusted_loss(model, loader, device, log_prior, tau):
    """C1's defense-aware attacker: the logit-adjusted loss ``CE(softmax(log p + tau log pi_c))`` that clients trained on
    under logit adjustment (B5), with the candidate's label prior ``pi_c`` estimated from its own shadow sample."""
    import torch
    from torch import nn

    from metricdp_pytorch.utils.device import to_device

    model.to(device)
    model.eval()
    adjustment = tau * log_prior.to(device)
    total, count = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = to_device(images, device), to_device(labels, device)
            log_probabilities = model(images).clamp_min(torch.finfo(torch.float32).tiny).log()
            total += nn.functional.cross_entropy(log_probabilities + adjustment, labels, reduction="sum").item()
            count += len(labels)
    return total / count


def _shadow_log_prior(loader, num_classes):
    """Add-one-smoothed label prior of a candidate's shadow sample (what the attacker holds)."""
    import torch

    from experiments.cia.datasets.shadow import _labels_from_dataset

    counts = torch.bincount(torch.tensor(_labels_from_dataset(loader.dataset)), minlength=num_classes).float()
    return ((counts + 1) / (counts.sum() + num_classes)).log()


def _class_losses(model, loader, device, classes):
    """v5 S2: mean loss of the loader's class-``c`` records per class (None where it has none)."""
    import torch

    from metricdp_pytorch.utils.device import to_device

    model.to(device)
    model.eval()
    total, count = np.zeros(classes), np.zeros(classes)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = to_device(images, device), to_device(labels, device)
            losses = -torch.log(model(images).gather(1, labels[:, None]).clamp_min(1e-12))[:, 0]
            np.add.at(total, labels.cpu().numpy(), losses.cpu().numpy())
            np.add.at(count, labels.cpu().numpy(), 1)
    return [float(t / n) if n else None for t, n in zip(total, count)]


def _class_logprob_means(model, loader, device):
    """v5 S2: per-class mean log-probability over the public test loader (the sample-size attacker's probe)."""
    import torch

    from metricdp_pytorch.utils.device import to_device

    model.to(device)
    model.eval()
    total, count = None, 0
    with torch.no_grad():
        for images, _ in loader:
            logp = torch.log(model(to_device(images, device)).clamp_min(1e-12))
            total = logp.sum(0) if total is None else total + logp.sum(0)
            count += len(images)
    return (total / count).cpu().tolist()


def _loss_and_accuracy(model, loader, device):
    import torch

    from experiments.reproduce.paper_loss import sparse_categorical_cross_entropy
    from metricdp_pytorch.utils.device import to_device

    model.to(device)
    model.eval()
    total, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = to_device(images, device), to_device(labels, device)
            probabilities = model(images)
            total += sparse_categorical_cross_entropy(probabilities, labels, reduction="sum").item()
            correct += int((probabilities.argmax(dim=1) == labels).sum())
            count += len(labels)
    return total / count, correct / count


def evaluation_sets(batch_size, surrogates, profile=PROFILES["eurosat"], surrogate_pool=None, layout_seed=LAYOUT_SEED):
    """Public test loader, and per candidate its shadow loader and optional surrogate loader. ``surrogate_pool``
    (v4 Q5 Section 7), a function of the test loader, restricts the surrogates to those test indices."""
    from torch.utils.data import DataLoader, Subset

    from experiments.cia.datasets.shadow import ShadowDataModule, _labels_from_dataset
    from results.cia_v2.randomized_inclusion.surrogate import label_matched_indices

    base = _base_module(profile.name, layout_seed)
    _, test_loader = base.server_loaders(batch_size=batch_size, seed=layout_seed)
    test_labels = np.asarray(_labels_from_dataset(test_loader.dataset))
    pool = None if surrogate_pool is None else np.asarray(surrogate_pool(test_loader))
    sets = {}
    for candidate in profile.candidates:
        shadow = ShadowDataModule(base, num_clients=SLOTS, target_partition_id=candidate,
                                  shadow_fraction=profile.shadow_fraction, partition_mode="non-iid",
                                  partition_profile="auto")
        records = without_augmentation(shadow.target_shadow_loader(batch_size=batch_size, seed=layout_seed).dataset)
        loaders = {"shadow": DataLoader(records, batch_size=batch_size, shuffle=False)}
        if surrogates:
            counts = np.bincount(_labels_from_dataset(records))
            target_counts, seed = dict(enumerate(counts.tolist())), layout_seed + candidate
            chosen = (label_matched_indices(test_labels, target_counts=target_counts, seed=seed) if pool is None
                      else pooled_label_matched(test_labels, pool, target_counts, seed))
            loaders["surrogate"] = DataLoader(Subset(test_loader.dataset, chosen.tolist()),
                                              batch_size=batch_size, shuffle=False)
        sets[candidate] = loaders
    return test_loader, sets


def pooled_label_matched(labels, pool, target_counts, seed):
    """v4 Q5 Section 7: label-matched indices drawn from ``pool`` only (indices into ``labels``)."""
    from results.cia_v2.randomized_inclusion.surrogate import label_matched_indices

    pool = np.asarray(pool)
    return pool[label_matched_indices(np.asarray(labels)[pool], target_counts=target_counts, seed=seed)]


def _base_module(dataset="eurosat", layout_seed=LAYOUT_SEED):
    from results.cia_v2.randomized_inclusion.data import base_module

    return base_module(ALPHA, partition_seed=layout_seed, dataset=dataset)


def execute_run(run, output, max_parallel_clients, surrogates=False):
    """Train one replicate, score every candidate at every checkpoint, then delete the checkpoints."""
    import os
    import subprocess
    import sys
    import time

    import torch

    from experiments.cia.iter_combos import iter_combos
    from metricdp_pytorch.model_module import load_model
    from metricdp_pytorch.utils.device import resolve_device

    folder = output / run.run_name()
    folder.mkdir(parents=True, exist_ok=True)
    pinned = manifest(run, surrogates)
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != pinned:
        raise ValueError(f"Manifest mismatch: {folder}; use a separate output directory")
    atomic_json(path, pinned)
    if (folder / "complete.json").exists():
        return
    revision = os.environ.get("METRICDP_SOURCE_COMMIT") or subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
    ).stdout.strip()
    device = resolve_device()
    atomic_json(folder / "provenance.json", {"commit": revision, "python": sys.version, "device": str(device)})
    rounds = tuple(pinned["checkpoint_rounds"])
    started = time.monotonic()
    # A partial evaluation may have consumed checkpoints: always retrain the whole run.
    for _, success, paths in iter_combos([run], output_dir=folder, max_parallel_clients=max_parallel_clients,
                                         force=True, log=print, checkpoint_rounds=rounds):
        if not success:
            raise RuntimeError(f"Training failed: {run.run_name()}")
        trained = time.monotonic()
        check_every_client_trained(folder / f"{run.run_name()}.json", len(run.active))
        aligned = run.scoring == "alignment"
        test_loader, sets = evaluation_sets(run.hyperparams.batch_size, surrogates, run.profile,
                                            surrogate_pool=(lambda loader: probe_halves(loader, run.layout_seed)[1]) if aligned else None,
                                            layout_seed=run.layout_seed)
        probed = run.personalization == "fedrep" or run.scoring != "loss"
        probe_split = probe_halves(test_loader, run.layout_seed) if probed else None
        previous = None
        rows = []
        for round_number, checkpoint in zip(rounds, paths, strict=True):
            model = load_model(run.model_module)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            if probe_split is not None:  # v4 Q5: the released body only, through a public linear probe
                new = probe_rows(model, test_loader, probe_split, sets, device, round_number, run,
                                 full=run.personalization == "none")
                if aligned:  # v4 Q5 Section 7: from round 1 on, the update since the previous checkpoint
                    if previous is not None:
                        values = update_alignment(previous, model, test_loader, probe_split, sets, device,
                                                  full=run.personalization == "none")
                        for row in new:
                            row.update(values[row["candidate"]])
                    previous = model
                rows.extend(new)
                atomic_json(folder / "measurements.json", rows)
                checkpoint.unlink()
                continue
            test_loss, test_accuracy = _loss_and_accuracy(model, test_loader, device)
            class_logprob = _class_logprob_means(model, test_loader, device) if run.class_logging else None
            for candidate, loaders in sets.items():
                row = {"round": round_number, "candidate": candidate, "included": candidate in run.included,
                       "test_loss": test_loss, "test_accuracy": test_accuracy}
                for view, loader in loaders.items():
                    row[f"{view}_loss"], row[f"{view}_accuracy"] = _loss_and_accuracy(model, loader, device)
                if run.class_logging:  # v5 S2 only
                    row["shadow_class_losses"] = _class_losses(model, loaders["shadow"], device, _num_classes(model))
                    row["test_class_logprob"] = class_logprob
                if run.logit_tau:  # C1: only runs trained with logit adjustment carry the defense-aware score
                    prior = _shadow_log_prior(loaders["shadow"], _num_classes(model))
                    row["shadow_adjusted_loss"] = _adjusted_loss(model, loaders["shadow"], device, prior, run.logit_tau)
                rows.append(row)
            atomic_json(folder / "measurements.json", rows)
            checkpoint.unlink()  # only after every candidate at this round is persisted
        if run.personalization == "fedrep":
            import shutil

            shutil.rmtree(folder / PERSONAL_HEADS, ignore_errors=True)  # local heads are never kept or committed
        atomic_json(folder / "complete.json", {"complete": True, "training_seconds": round(trained - started, 1),
                                               "evaluation_seconds": round(time.monotonic() - trained, 1)})


def body_features(model, loader, device):
    """Inputs of the model's last linear layer (the released body's features) and labels, over ``loader``."""
    import torch

    head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    captured = []
    handle = head.register_forward_hook(lambda module, inputs, output: captured.append(inputs[0].detach().cpu()))
    labels = []
    model.to(device).eval()
    try:
        with torch.no_grad():
            for images, y in loader:
                model(images.to(device))
                labels.append(torch.as_tensor(y))
    finally:
        handle.remove()
    return torch.cat(captured).numpy().astype(np.float64), torch.cat(labels).numpy()


def probe_halves(test_loader, layout_seed=LAYOUT_SEED):
    """Stratified halves of the public test split (probe fitting, probe evaluation), fixed by the layout seed."""
    from experiments.cia.datasets.shadow import _labels_from_dataset

    labels = np.asarray(_labels_from_dataset(test_loader.dataset))
    rng = np.random.default_rng(layout_seed)
    fit, evaluate = [], []
    for c in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == c))
        fit.extend(members[0::2].tolist())
        evaluate.extend(members[1::2].tolist())
    return np.array(sorted(fit)), np.array(sorted(evaluate))


def fit_probe(features, labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=PROBE_C, max_iter=PROBE_MAX_ITER)).fit(features,
                                                                                                         labels)


def probe_loss_and_accuracy(probe, features, labels):
    probabilities = np.clip(probe.predict_proba(features), 1e-12, 1.0)
    columns = {c: i for i, c in enumerate(probe.classes_)}
    picked = np.array([probabilities[i, columns[y]] if y in columns else 1e-12 for i, y in enumerate(labels)])
    return float(-np.log(picked).mean()), float(np.mean(probe.predict(features) == labels))


def probe_rows(model, test_loader, split, sets, device, round_number, run, full=False):
    """v4 Q5: one checkpoint scored through a probe fitted on the probe-fitting half of the public test split.
    ``full`` (the non-personalized control) also scores the full released model, as in v2, under ``full_*`` keys."""
    features, labels = body_features(model, test_loader, device)
    fit, evaluate = split
    probe = fit_probe(features[fit], labels[fit])
    test_loss, test_accuracy = probe_loss_and_accuracy(probe, features[evaluate], labels[evaluate])
    full_test = _loss_and_accuracy(model, test_loader, device) if full else None
    rows = []
    for candidate, loaders in sets.items():
        row = {"round": round_number, "candidate": candidate, "included": candidate in run.included,
               "test_loss": test_loss, "test_accuracy": test_accuracy, "scoring": "body probe"}
        if full:
            row["full_test_loss"], row["full_test_accuracy"] = full_test
        for view, loader in loaders.items():
            f, y = body_features(model, loader, device)
            row[f"{view}_loss"], row[f"{view}_accuracy"] = probe_loss_and_accuracy(probe, f, y)
            if full:
                row[f"full_{view}_loss"], row[f"full_{view}_accuracy"] = _loss_and_accuracy(model, loader, device)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- v4 Q5 Section 7: update-alignment attacker

def _parameters(model):
    """(body, all) parameter lists; the head is the last linear layer, as in FedRep (PROTOCOL.md Section 2)."""
    import torch

    head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    head_ids = {id(p) for p in head.parameters()}
    everything = list(model.parameters())
    return [p for p in everything if id(p) not in head_ids], everything


def _flat(parameters):
    import torch

    return torch.cat([p.detach().flatten() for p in parameters])


def _cosine(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return 0.0 if na == 0.0 or nb == 0.0 else float((a @ b) / (na * nb))


def probe_logits(probe, features):
    """The fitted scaler + multinomial logistic regression as a torch map from body features to logits."""
    import torch

    scaler, linear = probe[0], probe[-1]
    kw = {"dtype": features.dtype, "device": features.device}
    mean, scale = torch.as_tensor(scaler.mean_, **kw), torch.as_tensor(scaler.scale_, **kw)
    weight, bias = torch.as_tensor(linear.coef_, **kw), torch.as_tensor(linear.intercept_, **kw)
    logits = ((features - mean) / scale) @ weight.T + bias
    if len(linear.classes_) == 2:  # binary: scikit-learn keeps one row, P(class 1) = sigmoid(z) = softmax([0, z])
        logits = torch.cat([torch.zeros_like(logits), logits], dim=1)
    return logits


def probe_gradient(model, probe, loader, device):
    """Gradient, with respect to the body parameters, of the probe's mean cross-entropy on ``loader``'s records."""
    import torch
    import torch.nn.functional as F

    body, _ = _parameters(model)
    head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    columns = {int(c): i for i, c in enumerate(probe[-1].classes_)}
    model.to(device).eval()
    captured = []
    handle = head.register_forward_hook(lambda module, inputs, output: captured.append(inputs[0]))
    total, count = [torch.zeros_like(p) for p in body], 0
    try:
        with torch.enable_grad():
            for images, labels in loader:
                captured.clear()
                model(images.to(device))
                labels = [int(y) for y in labels]
                keep = [i for i, y in enumerate(labels) if y in columns]
                if not keep:
                    continue
                features = captured[0][torch.as_tensor(keep, device=device)]
                target = torch.as_tensor([columns[labels[i]] for i in keep], device=device)
                loss = F.cross_entropy(probe_logits(probe, features), target, reduction="sum")
                for t, g in zip(total, torch.autograd.grad(loss, body, allow_unused=True)):
                    if g is not None:
                        t += g
                count += len(keep)
    finally:
        handle.remove()
    return torch.cat([t.flatten() for t in total]) / max(count, 1)


def full_gradient(model, loader, device):
    """Gradient, with respect to every parameter, of the model's own mean loss on ``loader``'s records."""
    import torch

    from experiments.reproduce.paper_loss import sparse_categorical_cross_entropy

    _, everything = _parameters(model)
    model.to(device).eval()
    total, count = [torch.zeros_like(p) for p in everything], 0
    with torch.enable_grad():
        for images, labels in loader:
            labels = torch.as_tensor(labels).to(device)
            loss = sparse_categorical_cross_entropy(model(images.to(device)), labels, reduction="sum")
            for t, g in zip(total, torch.autograd.grad(loss, everything, allow_unused=True)):
                if g is not None:
                    t += g
            count += len(labels)
    return torch.cat([t.flatten() for t in total]) / max(count, 1)


def update_alignment(previous, current, test_loader, split, sets, device, full=False):
    """PROTOCOL.md Section 7.2: per candidate and view, cos(-g, Delta), where Delta is the released body's change
    from ``previous`` to ``current`` and g the gradient at ``previous`` of the candidate's records' loss through a
    probe fitted (Section 3) on ``previous``'s features of the probe-fitting half. ``full`` (non-personalized runs)
    adds the full model's alignment on the shadow records, with the model's own head and all parameters."""
    features, labels = body_features(previous, test_loader, device)
    fit, _ = split
    probe = fit_probe(features[fit], labels[fit])
    (body_prev, all_prev), (body_cur, all_cur) = _parameters(previous), _parameters(current)
    delta = _flat(body_cur) - _flat(body_prev)
    delta_full = _flat(all_cur) - _flat(all_prev) if full else None
    out = {}
    for candidate, loaders in sets.items():
        values = {}
        for view, loader in loaders.items():
            values[f"{view}_alignment"] = _cosine(-probe_gradient(previous, probe, loader, device), delta)
        if full:
            values["full_shadow_alignment"] = _cosine(-full_gradient(previous, loaders["shadow"], device), delta_full)
        out[candidate] = values
    return out


def check_every_client_trained(result_path, active):
    """Refuse a run in which a round aggregated fewer than ``active`` clients (a client's training failed, e.g. out of
    GPU memory): Flower aggregates the rest silently, which would change who took part. Found 2026-10-22 on Alzheimer."""
    metrics = json.loads(Path(result_path).read_text())["train_metrics"]
    # B1 samples a subset per round and logs its size. A collapsed round (every update had zero norm; the strategy
    # kept the previous model) logs no client list, although every client trained (2026-10-24, Alzheimer).
    short = {t: len(m.get("client-ids", [])) for t, m in metrics.items()
             if len(m.get("client-ids", [])) != m.get("subsampled-dp-sampled-clients", active)
             and not any(key.endswith("aggregation-collapsed") and value == 1.0 for key, value in m.items())}
    if short:
        raise RuntimeError(f"{len(short)} rounds aggregated fewer than {active} clients, e.g. {sorted(short.items())[:3]}")


def _worker(run, targets, output, max_parallel_clients, surrogates=False):
    """Child-process entry point for the shared stall-guarded executor (``targets`` unused)."""
    del targets
    execute_run(run, output, max_parallel_clients, surrogates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="configuration name (part of run names)")
    parser.add_argument("--privacy", choices=PRIVACY_MODES, required=True)
    parser.add_argument("--dataset", choices=tuple(PROFILES), default="eurosat")
    parser.add_argument("--in-count", type=int, help="v3 P3: candidates IN per replicate (default: half, 16)")
    parser.add_argument("--always-in-count", type=int,
                        help="v3 P3 follow-up: non-candidate slots that take part (default: all 16)")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="v3: score shadow samples every N rounds (default: the profile's, 5 on EuroSAT)")
    parser.add_argument("--alpha", type=float, help="label-Dirichlet alpha (default: the dataset profile's)")
    parser.add_argument("--rounds", type=int, help="training rounds (default: the dataset profile's)")
    parser.add_argument("--noise-ratio", type=float, default=0.0, help="noise std / clipping norm (DP only)")
    parser.add_argument("--replicates", type=int, required=True)
    parser.add_argument("--design-seed", type=int, required=True)
    parser.add_argument("--replicate-subset", type=int, nargs="+", help="train only these replicates (sharding)")
    parser.add_argument("--surrogates", action="store_true", help="also score label-matched public surrogates")
    parser.add_argument("--contribution-cap", type=int, default=0, help="B5: records per client per round (0 = off)")
    parser.add_argument("--sampling-rate", type=float, default=1.0, help="B1: client sampling rate q (subsampled-global-dp)")
    parser.add_argument("--logit-adjustment-tau", type=float, default=0.0, help="B5: logit-adjusted local loss")
    parser.add_argument("--personalization", choices=("none", "fedrep"), default="none",
                        help="v4 Q5: FedRep-style local heads; checkpoints scored with a body probe")
    parser.add_argument("--scoring", choices=SCORING_MODES, default="loss",
                        help="v4 Q5: probe (control) or alignment (PROTOCOL.md Section 7); training unchanged")
    parser.add_argument("--inflation-lambda", type=float, default=0.0,
                        help="v5 X1 (T-C): the first always-in non-candidate inflates metric privacy's distance")
    parser.add_argument("--inflation-mode", choices=("always", "alternate"), default="always")
    parser.add_argument("--distance-on-clipped", action="store_true", help="v5 X1 repair (a)")
    parser.add_argument("--canary-count", type=int, default=0, help="v5 X2: observed canaries (0 = off)")
    parser.add_argument("--canary-in-distance", action="store_true", help="v5 X2: canaries in metric privacy's d_t")
    parser.add_argument("--class-logging", action="store_true", help="v5 S2: per-class shadow losses and test log-probs")
    parser.add_argument("--local-steps", type=int, default=0, help="v5 S2 pilot: local optimizer steps (0 = epochs)")
    parser.add_argument("--lsma-warm-rounds", type=int, default=0, help="v5 S2 warm start: global DP rounds, then LSMA")
    parser.add_argument("--layout-seed", type=int, default=LAYOUT_SEED,
                        help="v7 E4: seed of the partition, server test split and shadow samples (default 42)")
    parser.add_argument("--smoke-rounds", type=int, help="1-5 rounds into an --output outside results/")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-parallel-clients", type=int, default=8)
    parser.add_argument("--stall-minutes", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rounds = args.rounds
    if args.smoke_rounds is not None:
        if not 1 <= args.smoke_rounds <= 5:
            parser.error("--smoke-rounds must be between 1 and 5")
        if (PROJECT_ROOT / "results") in args.output.resolve().parents:
            parser.error("--smoke-rounds requires an --output outside results/")
        rounds = args.smoke_rounds
    runs = build_runs(config=args.config, privacy=args.privacy, noise_ratio=args.noise_ratio,
                      replicates=args.replicates, design_seed=args.design_seed,
                      replicate_subset=args.replicate_subset, rounds=rounds, dataset=args.dataset, alpha=args.alpha,
                      contribution_cap=args.contribution_cap, logit_tau=args.logit_adjustment_tau,
                      sampling_rate=args.sampling_rate, in_count=args.in_count,
                      checkpoint_every=args.checkpoint_every, always_in_count=args.always_in_count,
                      personalization=args.personalization, scoring=args.scoring,
                      inflation_lambda=args.inflation_lambda, inflation_mode=args.inflation_mode,
                      distance_on_clipped=args.distance_on_clipped, canary_count=args.canary_count,
                      canary_in_distance=args.canary_in_distance,
                      class_logging=args.class_logging, local_steps=args.local_steps,
                      lsma_warm_rounds=args.lsma_warm_rounds, layout_seed=args.layout_seed)
    print(json.dumps({"runs": len(runs), "execute": args.execute, "rounds": runs[0].hyperparams.rounds if runs else rounds,
                      "complete": sum((args.output / r.run_name() / "complete.json").exists() for r in runs),
                      "plan": [{"run_name": r.run_name(), "included": r.included, "client_seed": r.client_seed,
                                "noise_seed": r.noise_seed, "noise_multiplier": r.noise_multiplier} for r in runs]},
                     indent=2))
    if args.execute:
        from functools import partial

        from results.cia_frontier.signature_suppression.runner import execute_shared

        execute_shared(runs, [], args.output, args.max_parallel_clients, stall_minutes=args.stall_minutes,
                       worker=partial(_worker, surrogates=args.surrogates))


if __name__ == "__main__":
    main()
