# Learning Efficient Equilibria in Congestion Games

> Generated from `results/aggregate/full.json` (configuration hash `5e274a266b166662`).

## One-line description

A reproducible algorithmic-game-theory study of equilibrium selection, no-regret learning, independent reinforcement learning, exact welfare, and mechanism-designed tolls in atomic congestion networks.

## Resume bullets

- Built a typed Python package implementing asynchronous best response, exact-belief fictitious play, log-space Hedge, and stateless independent Q-learning, plus exact pure-Nash, social-optimum, price-of-anarchy, and price-of-stability analysis; validated 300 sampled potential/cost identities with maximum numerical error 3.55e-15.
- Designed and ran 480 reproducible algorithm/benchmark/toll trials using 20 paired seeds and a 500-round horizon; marginal-externality tolls lowered terminal mean true latency in 11 of 12 matched cells and left 1 unchanged, with backend-free interactive visualizations and generated 95% confidence bands.

## Technology

Python 3.11+ · NumPy · NetworkX · Matplotlib · PyYAML · pytest · Ruff · mypy · vanilla JavaScript · custom SVG · GitHub Actions · GitHub Pages

## Homepage-card description

A computational study of how best response, fictitious play, no-regret learning, and independent Q-learning select equilibria in congestion games, with exact welfare analysis and marginal-externality tolls.

## Numeric evidence snapshot

- Best response ended at pure Nash in 180 of 180 configured selection runs (`best_response_selection[*].final_profile_is_pure_nash`).
- The exact N=200 Pigou worst-equilibrium ratio was 1.3333 untolled and 1 tolled (`pigou_scaling`).
- The `full` experiment suite runtime was 185.027 seconds (`metadata.suite_runtime_seconds`).

## Likely technical interview questions

### Why is asynchronous best response guaranteed to terminate here?

In a finite untolled congestion game, every unilateral private-cost change equals the corresponding Rosenthal-potential change. A strict improvement therefore strictly decreases a potential over a finite profile space. With marginal-externality tolls, true social latency plays the analogous potential role.

### Why do toll payments not appear in social latency?

They are transfers between agents and the mechanism, not time or resource loss. The implementation reports true latency, toll revenue, and generalized private cost separately.

### What does Hedge converge to?

The defensible object is low external regret and therefore a small empirical coarse-correlated-equilibrium deviation gap for the time-averaged joint distribution. The last sampled pure profile need not be Nash.

### How is fictitious play exact rather than heuristic?

Each player tracks every opponent's empirical action frequencies. Edge-use probabilities induce a Poisson-binomial distribution for the other-user count; expected route cost is then the sum of exact expected edge costs.

### What information differs across the four learners?

Best response uses exact unilateral counterfactuals, fictitious play uses empirical opponent beliefs plus the model, Hedge observes every action's counterfactual cost, and Q-learning updates only the chosen action from experienced reward.

### Do marginal-externality tolls guarantee the global optimum?

No. They make unilateral generalized-cost changes match social-latency changes, so social latency is a potential. A pure equilibrium is therefore a unilateral local minimum, which need not be the global minimum in every finite instance.

### How are the public numbers kept consistent?

The experiment runner serializes seeds, configuration hash, environment, exact references, run summaries, and downsampled trajectories. One validated generator builds the website JSON, this resume material, and the results report from that same source file.
