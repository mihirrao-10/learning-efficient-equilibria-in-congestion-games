# Experimental design

## Research question

How do decentralized learning dynamics affect equilibrium selection and social
welfare in finite atomic congestion games, and can discrete marginal-externality
tolls steer independently learning agents toward more efficient outcomes?

## Preregistered hypotheses

The pipeline records these hypotheses before reading aggregate results:

1. Asynchronous strict better response reaches a pure equilibrium, but its basin
   of attraction need not select the socially best equilibrium.
2. Full-information Hedge reduces time-averaged external regret and the empirical
   CCE gap even when its last pure actions continue to fluctuate.
3. Stateless independent Q-learning is less stable because its update receives
   experienced feedback only in a nonstationary multi-agent environment.
4. Marginal-externality tolls generally reduce true social latency by making
   social latency an exact potential, while toll revenue remains a separate
   transfer metric.
5. Initialization, update order, and information feedback affect which outcome is
   selected when an instance admits several equilibria.

The generated `docs/RESULTS.md` states what the runs actually show, including
departures from these hypotheses.

## Suites

The quick suite uses seeds `11, 29, 47`, a horizon of 180 rounds, and 80 randomly
sampled invariant checks. It is a reduced end-to-end pipeline test.

The full suite uses 20 fixed seeds (`11` through `797`, listed explicitly in
`configs/full.yaml`), a horizon of 500 rounds, and 300 invariant samples. Every
learning-rule comparison crosses:

- Pigou, parallel-links, and grid benchmarks;
- best response, fictitious play, Hedge, and independent Q-learning;
- untolled and marginal-externality-tolled perceived games.

The same benchmark/seed pair receives the same initial profile across algorithms
and toll conditions. Separate deterministic child seeds drive schedules,
tie-breaking, action sampling, and exploration. All randomness comes from an
explicit `numpy.random.Generator`; no module-level random state is used.

The common initial profile is displayed as step zero so initialization remains
auditable, but it is not treated as a learner-generated round. Each configured
horizon therefore contains exactly that many evaluated play rounds. External
regret, empirical CCE, and the post-initialization running-average latency exclude
step zero; their step-zero plot value is only an initialization marker.

## Required analyses

1. **Mathematical invariants.** Random games, profiles, and unilateral deviations
   test both potential identities, strict better-response descent, and optimized
   versus direct reference calculations.
2. **Equilibrium selection.** Multiple paired initial profiles are run on Pigou,
   parallel links, Braess, and the grid; terminal exploitability, latency, and
   convergence time are compared with exact solutions where feasible.
3. **Pigou scaling.** Symmetry-reduced exact enumeration evaluates populations
   `N = 5, 10, 20, 50, 100, 200`, with a `4/3` nonatomic reference line shown only
   as a reference—not as a finite-game measurement.
4. **Braess paradox.** Exact finite-population analyses compare the central edge
   present, removed, and present with marginal-externality tolls.
5. **Learning-rule comparison.** Paired trajectories report instantaneous and
   running-average true social latency, perceived exploitability, potential,
   cumulative/average external regret, empirical CCE gap, action frequencies,
   and edge loads.
6. **Tolling ablation.** Every principal algorithm is evaluated with and without
   tolls while true latency, generalized cost, toll revenue, and perceived-game
   metrics remain separate.
7. **Information feedback.** Interpretations are conditioned on model access:
   exact counterfactuals, opponent beliefs, full-information loss vectors, or
   experienced rewards only.
8. **Scaling profile.** Short secondary runs vary agents, action counts, and
   graph size and report wall-clock measurements on the recorded platform.

## Aggregation and uncertainty

Trajectories that stop early (notably best response after reaching pure Nash) are carried forward
at their terminal value solely for aligned plots. Each plotted aggregate is an
arithmetic mean across paired seeds. Shaded bands are pointwise
normal-approximation **95% confidence intervals for the mean**, computed as
`mean +/- 1.96 * sample_standard_deviation / sqrt(number_of_seeds)`. A single-seed
quick diagnostic has a zero-width band and is never described as uncertainty.

The public JSON keeps every seed's downsampled trajectory as well as aggregate
curves, terminal route frequencies, edge loads, seeds, suite configuration,
configuration hash, dependency versions, UTC timestamp, and Git commit when
available. Exact tables and compact selected runs are checked in; large raw
round-by-round files are not.
