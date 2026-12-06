# LSMA design (roadmap v5 package S0)

Written 2026-12-04 by Agent L, before any LSMA run. Source: `research/cia_roadmap_v5/ROADMAP.md` Sections 2-4 (S0).
Code: `metricdp_pytorch/lsma.py` (aggregation, count release, accountant), the `lsma` strategy in
`metricdp_pytorch/strategy_factory.py` (default off), tests `tests/test_lsma.py`. The S1 head screen that uses it is
`results/cia_v5/lsma/` (protocol fixed there before any run).

## 1. Mechanism

Notation: client `i`, class `c` (`K = 10` classes), `n_{i,c}` its class-`c` record count, `A_i = {c : n_{i,c} >= s}`
the classes it *holds*, `pi` fixed public class weights (uniform, `pi_c = 1/K`).

1. **Once, before round 1 (count release).** Each client sends its holder indicator vector `1[c in A_i]`. The server
   releases `n~_c = max(m, n_c + N(0, s_n^2))` with `n_c = |{i : c in A_i}|` among the clients that take part, and the
   floor `m`. These counts never change during training.
2. **Each round `t`.** For each `c in A_i`, client `i` computes a class-`c` contribution `u_{i,c}` from the current
   global model using only its class-`c` records, and clips it: `clip(u_{i,c}, C)`. Records of classes not in `A_i`
   (fewer than `s` records) are not used.
3. **Server.** For each class, `G_c = (sum_{i : c in A_i} clip(u_{i,c}, C) + N(0, (z C)^2 I)) / n~_c`; the released
   update is `theta + eta_s sum_c pi_c G_c`.

Contributions `u_{i,c}`:
- **one-step (`lsma1`, ROADMAP 4.1):** `u_{i,c} = -g_{i,c}`, the mean gradient of the loss over client `i`'s class-`c`
  records at the current model;
- **class-sliced (`lsmak`, ROADMAP S0 item 4, needed for multi-epoch local training):** `u_{i,c} = theta_local -
  theta` after `k` minibatch SGD steps from `theta` on class-`c` records only (batches of `b` drawn by cycling a fresh
  permutation of the class-`c` records); the same `k` for every class and client.

Parameters fixed here (public, data-independent): `s = 4` (Q4's PN threshold, the 25th percentile of nonzero class
counts of the 48-client layout), `m = 4`, `s_n = 2 sqrt(10)` (the count release costs `mu = 0.5`, Section 3), uniform
`pi`.

**Contrast with what failed.** FedAvg adds each client's record-weighted update, so how many records of class `c` a
client has sets how much class `c` moves. PN and logit adjustment rebalance *inside* a client and then *sum* over
clients: holding class `c` still adds class-`c` mass (Q4's presence channel). LSMA *averages* over the holders of `c`:
holding `c` adds one more estimate of the same class average, not more mass.

**Control (arm 5 of S1).** Identical to LSMA except that each class sum is divided by the fixed slot count `N`
(the active client count of the design, 32) instead of `n~_c`: per-class clipping without across-client
normalization. Holding `c` then adds mass `1/N` to class `c`, as in PN.

## 2. The argument: what an attacker can still see

**Model (Pufferfish, as for PN; Kifer and Machanavajjhala 2014).** Records are iid within a class across clients (true
by construction of a label-Dirichlet split: the split assigns record indices to clients at random within each class);
the secret is whether the target's data took part; the label mix is known to the attacker. Condition on the released
counts `n~`.

**One-step contributions.** `g_{i,c}` is the mean of `n_{i,c}` iid per-record gradients with mean `mu_c(theta)` and
covariance `Sigma_c(theta)`, so `E[g_{i,c}] = mu_c` for every client whatever its size, and `Cov[g_{i,c}] =
Sigma_c / n_{i,c}`. Ignoring clipping (Section 4.2 of the roadmap: clipping is rare at the chosen `C`, and it is the
same function for every holder), with `H_c` the holders of `c` in a world and `|H_c| = n_c`:

    E[G_c]   = (n_c / n~_c) mu_c
    Cov[G_c] = (sum_{i in H_c} Sigma_c / n_{i,c} + z^2 C^2 I) / n~_c^2.

The IN world has `n_c` holders and releases `n~_c^IN = n_c + eta`; the OUT world has `n_c - 1` and `n~_c^OUT = n_c - 1
+ eta'`. The mean channel: `n_c / n~_c` has the same distribution in both worlds up to the floor (the count noise is
centred on the true holder count), so **the expected update does not depend on whether the target takes part**: the
mean shift that drives the FedAvg attacker (the target's records pulling the model towards its label mix) is gone. What
remains are two second-order channels:

1. **Sample size.** Removing the target removes one estimate of `mu_c`. With `v_c = mean_{i in H_c} 1/n_{i,c}` and `r_c
   = z^2 C^2 / (tr(Sigma_c) v_c)` (noise to sampling-variance ratio), the per-coordinate variance ratio OUT/IN is about

       V_OUT / V_IN = (n_c / (n_c - 1))^2 ((n_c - 1) v_c^OUT + r_c v_c) / (n_c v_c^IN + r_c v_c)

   which is `n_c / (n_c - 1)` without noise (`r_c = 0`) and `(n_c / (n_c - 1))^2` when noise dominates. So `Delta =
   log(V_OUT / V_IN)` lies between `1/n_c` and `2/n_c` (first order), larger when the target is a small client of the
   class (its `1/n_{i,c}` is above `v_c`, so its own term is large) and when the class has few holders.
2. **The count.** `n~_c` is released once with noise `s_n`; the target shifts its mean by 1. A single Gaussian
   observation with shift 1 and sd `s_n` gives `d' = 1 / s_n` per held class: `0.16` at `s_n = 2 sqrt(10)`, or `d' =
   sqrt(|A_i|) / s_n <= 0.5` over all ten classes. The attacker sees `n~` only through its effect on the scale of each
   class's update, `n_c / n~_c`, which is confounded with `mu_c`; `d' <= 0.5` is an upper bound for this channel.

**Best achievable `d'` from the variance channel.** An attacker that estimates the variance of class `c`'s average from
`k` independent scalar projections (for example the change of a class-wise logit over `T` rounds: `k ~ T - 1`) has
`Var[log s^2] ~ 2/k`, so between the IN and OUT worlds

    d'_c ~ |Delta_c| sqrt(k / 2) ~ (a / n_c) sqrt(k / 2),   a in [1, 2],

and over the target's held classes, with independent projections, `d' ~ sqrt(sum_{c in A_i} d'_c^2)`. In S1's design
(`T = 10`, so `k ~ 9` per class from one logit; holders among the 32 active clients `n_c ~ 15-21` from the layout's
22-31 holders at `s = 4`): `d'_c ~ (0.05-0.13) x 2.1 ~ 0.10-0.28` per class, `d' ~ 0.2-0.5` for a target holding 3-5
classes, AUC `Phi(d'/sqrt 2) ~ 0.56-0.64` for an attacker that knew `V_IN` and `V_OUT` exactly. The calibrated
attacker has to learn both from 15 references per world whose variance levels also move with the other candidates'
participation, so the realized AUC should be lower. **Targets predicted to stay exposed:** those holding a class with
very few holders (`n_c <= 3`: `Delta >= 0.3-0.7`, `d'_c >= 1`; at `n_c = 1` the class empties when the target
leaves), and small clients of a class (large `1/n_{i,c}`). In S1's panel **no candidate holds a class with at most 3
holders** (the layout's fewest holders of a class at `s = 4` is 22 of 48), so the rare-class row is empty by
construction; the attacker of Section 2 item 2c measures the sample-size channel directly.

**Class-sliced contributions.** `k` SGD steps on `n_{i,c}` records are no longer an unbiased estimate of a
client-independent quantity: with few records the steps revisit the same records, and `E[u_{i,c}]` depends on
`n_{i,c}` (more fitting of fewer records). Removing the target then shifts the class average by `(E[u | n_target,c] -
mean_i E[u | n_{i,c}]) / n_c`, a first-order mean channel of size `O(1/n_c)` times the curvature of the `k`-step map.
It vanishes as `k -> 1` (one step is the unbiased case) and grows with `k` and the local learning rate. This is why the
one-step variant is the one the argument covers; the class-sliced variant is a practical approximation, chosen only if
it buys accuracy (S1 tuning, Section 5; S2 pilot).

## 3. Formal statement (frozen head)

Per round, the released quantity is a post-processing of the noised class sums `S_c + xi_c`, `xi_c ~ N(0, z^2 C^2 I)`,
given the released counts `n~`. Adding or removing client `i` changes `S_c` by at most `C` (L2) for each `c in A_i` and
leaves the others unchanged, so the stacked vector `(S_1, ..., S_K)` has L2 sensitivity `C sqrt(|A_i|) <= C sqrt(K)`.
One round is therefore `sqrt(K) / z`-GDP (worst case: a client holding every class), and by composition with the count
release (the indicator vector has L2 sensitivity `sqrt(|A_i|) <= sqrt(K)`, noise `s_n`):

    mu_LSMA = sqrt(K) sqrt(1 / s_n^2 + T / z^2)      (client-level, removal/addition adjacency)

against global DP's `mu_GDP = sqrt(T) / z` (FedAvg with update clipping at `C` and fixed denominator). At the same
noise multiplier `z`, LSMA's guarantee is `sqrt(K) ~ 3.16x` weaker in `mu` (plus the count release). The floor `m`
does not enter: conditioning on the released `n~` (adaptive composition) makes the denominators public constants for
the rounds. A client holding `|A_i| < K` classes has the smaller `mu` with `|A_i|` in place of `K`; the guarantee
stated is the worst case. Equalizing `mu` would need `z_LSMA = sqrt(K) z_GDP` (ignoring the count release). As the
roadmap requires (Section 2 item 4), this is **reported, not gated**: S1 reports `mu_LSMA` next to `mu_GDP` at matched
accuracy. Alternative noted and not used: clipping the client's whole per-class vector jointly to `C` would give
global DP's sensitivity, but it scales each class contribution by a client-dependent factor (`~1/sqrt(|A_i|)`), which
re-introduces a participation-dependent class mass.

**Unit-test identities (Section 5):** the accountant reproduces `mu_GDP` for `K = 1` and no count release, and its
`mu` grows as `sqrt(|A|)`.

## 4. The CNN variant (S2)

Clients train 5 local epochs in the CNN regime, so S2 uses the class-sliced variant by default: each client, for each
held class, runs the same number of local steps `k` on batches of that class only, from the current global model, and
returns one clipped delta per class; the server averages per class over `n~_c` and combines with `pi`. Alternative:
one local step per round with more rounds (closer to Section 2, slower). S2's pilot chooses between them on accuracy at
50 rounds (ROADMAP S2). The client side (per-class deltas returned as a stacked parameter list with the held classes
in the fit metrics) is built in S2, only if G-S1 passes; S0 provides the server aggregation and its tests.

Batch-normalization and other running statistics: the EuroSAT CNN has none (`experiments/reproduce` model); if a
model has them, they are averaged like any other parameter (a channel the argument does not cover; S2 states it).

## 5. Implementation and tests

- `metricdp_pytorch/lsma.py`: `holder_sets(counts, s)`, `release_counts(holders, s_n, m, rng)`,
  `aggregate(contributions, counts_released, clip, noise_multiplier, rng, pi=None, denominator=None)` (the server step;
  `denominator` set to a fixed `N` gives arm 5's control), `lsma_mu(K, z, T, s_n)`.
- `metricdp_pytorch/strategy_factory.py`: `--privacy lsma` builds `LSMAStrategy`, a FedAvg subclass whose
  `aggregate_fit` reads per-class stacked deltas; not used by any committed manifest (default off).
- `tests/test_lsma.py`: (i) a client holding only class `c` moves only `G_c` (the other class averages are unchanged
  when it is added); (ii) with every client's per-record contributions iid within class, removing a client leaves the
  expected update unchanged (Monte Carlo, mean difference within 4 standard errors; FedAvg in the same test shifts by
  more than 10 standard errors); (iii) the noise added to each class sum has standard deviation `z C` and the released
  counts have sd `s_n` and the floor `m` (empirical moments), and `lsma_mu` matches Section 3.
- Variant choice for the head (S1): both `lsma1` and `lsmak` are tuned on the tuning layout (accuracy only, no attack
  scoring; `results/cia_v5/lsma/PROTOCOL.md` Section 3); S1 runs the variant with the higher mean tuned accuracy over
  the noise settings.
