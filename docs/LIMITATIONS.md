# Limitations

- **Finite action sets.** Agents choose from explicit path sets. Grid and random
  instances use bounded free-flow `k`-shortest simple paths, so omitted routes can
  matter in a larger routing problem.
- **Finite populations.** The code analyzes atomic unsplittable agents. The Pigou
  `4/3` quantity is a nonatomic reference approached by a finite sequence, not a
  theorem that every finite instance attains exactly `4/3`.
- **Latency family.** Public constructors use monotone nonnegative constant,
  affine, and polynomial costs. They do not model queues, spillback, time-varying
  demand, or stochastic travel time.
- **Enumeration.** General exact analysis grows as the product of action counts and
  refuses above a configurable threshold. Symmetry reduction is exact only when
  origins, destinations, and ordered path sets are identical.
- **Fictitious-play beliefs.** Expected costs are exact under the standard product
  of empirical opponent marginals. They do not preserve empirical correlation
  among opponents.
- **Hedge feedback.** Hedge receives every counterfactual action cost after each
  round, a stronger information assumption than experienced-feedback Q-learning.
- **Q-learning.** The implementation is a singleton-state repeated-game
  specialization. Independent learners make one another's rewards nonstationary;
  no general convergence theorem is claimed.
- **Tolls.** Discrete marginal-externality tolls make true social latency an exact
  potential for unilateral moves. A local minimum can still fail to be the global
  optimum, and the project does not model toll acceptance, redistribution, or
  heterogeneous value of time.
- **Statistical scope.** Confidence intervals summarize algorithmic seed variation
  for fixed synthetic benchmarks. They are not estimates about a real transport
  population.
