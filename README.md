# Learning Efficient Equilibria in Congestion Games

[![CI](https://github.com/mihirrao-10/learning-efficient-equilibria-in-congestion-games/actions/workflows/ci.yml/badge.svg)](https://github.com/mihirrao-10/learning-efficient-equilibria-in-congestion-games/actions/workflows/ci.yml)
[![Pages](https://github.com/mihirrao-10/learning-efficient-equilibria-in-congestion-games/actions/workflows/pages.yml/badge.svg)](https://github.com/mihirrao-10/learning-efficient-equilibria-in-congestion-games/actions/workflows/pages.yml)

**Live case study:** <https://mihirrao-10.github.io/learning-efficient-equilibria-in-congestion-games/>

![Braess equilibrium loads and exact finite-population Pigou results](results/figures/hero-network.svg)

A reproducible computational study of how decentralized learning selects outcomes
in finite atomic congestion games, and whether discrete marginal-externality tolls
can improve true social welfare. This is an algorithmic-game-theory and
multi-agent-learning project, not a traffic forecast.

## Research question

> How do decentralized learning dynamics affect equilibrium selection and social
> welfare in congestion games, and can marginal-externality tolls steer
> independently learning agents toward more efficient outcomes?

The project combines a typed Python package, exact finite-game analysis, four
different learning models, paired-seed experiments, generated publication
figures, and a backend-free interactive website. Exact equilibrium claims and
empirical learning observations are kept separate throughout.

## Main findings

All values below are generated from
[`results/aggregate/full.json`](results/aggregate/full.json), configuration hash
`5e274a266b166662`:

- All **300** sampled invariant checks passed at tolerance `1e-10`; the largest
  potential-identity or optimized/reference discrepancy was `3.55e-15`.
- Asynchronous strict best response ended at a pure Nash equilibrium in **180 of
  180** selection runs, but the parallel-link and grid games selected
  welfare-distinct equilibria across seeds.
- Hedge's mean maximum average external regret declined from the first plotted
  positive-round checkpoint to round 500 in **6 of 6** conditions; the median
  reduction was **84.13%**. This is a time-average regret/empirical-CCE result,
  not last-profile Nash convergence.
- Marginal-externality tolls lowered terminal mean true social latency in **11 of
  12** algorithm/benchmark cells and left one unchanged; the unweighted mean
  relative change was **-6.59%**. Toll transfers are excluded from social
  latency.
- At `N=200`, exact Pigou analysis gives worst-equilibrium latency `200` versus
  optimum `150` (PoA `4/3`); with tolls, worst equilibrium and optimum are both
  `150` (PoA `1`).
- In the eight-agent Braess instance, the central edge raises the exact worst
  pure-equilibrium latency from `12` to `16`; removing the edge or retaining it
  with marginal tolls restores a worst-equilibrium latency of `12`.
- Q-learning evidence is mixed: its unweighted mean final CCE gap was `0.0777`
  versus Hedge's `0.0628`, while its mean terminal exploitability was lower
  (`0.0336` versus `0.4254`). No general independent-Q convergence theorem is
  claimed.

See [the generated results report](docs/RESULTS.md) for exact tables, all toll
ablations, uncertainty definitions, information assumptions, and runtime
measurements.

## Mathematical model

Agent `i` selects one valid directed path `a_i` from a finite action set. Edge
`e` has integer load `n_e(a)` and latency `c_e(n_e)`, optionally evaluated at
normalized load `n_e/N`. The implementation reports separately:

```text
C_i(a) = sum of true edge latencies on agent i's path
T_i(a) = sum of toll payments on agent i's path
G_i(a) = C_i(a) + T_i(a)
SC(a)  = sum_i C_i(a)                    # excludes toll transfers
```

For the untolled game, Rosenthal's exact potential is

```text
Phi(a) = sum_e sum_{j=1}^{n_e(a)} c_e(j).
```

Current-profile exploitability is the largest unilateral generalized-cost
improvement. External regret compares realized cumulative generalized cost with
the best fixed path in hindsight. Its per-round maximum is exactly the empirical
cost-based coarse-correlated-equilibrium deviation gap used here.

The discrete marginal-externality toll is

```text
tau_e(k) = (k - 1) [c_e(k) - c_e(k - 1)].
```

It makes a player's unilateral generalized-cost change equal the corresponding
change in true social latency. Thus social latency is an exact potential for the
marginal-toll game. This aligns local incentives, but a unilateral local minimum
need not be the global optimum in every finite instance.

Full derivations and sign conventions are in [docs/THEORY.md](docs/THEORY.md).

## Learning algorithms and information

| Algorithm | Learner information | Correct interpretation |
|---|---|---|
| Asynchronous best response | Full model and exact unilateral counterfactuals | Strict potential descent; one player updates at a time |
| Fictitious play | Empirical action frequencies for each opponent and the model | Exact expected route costs under product beliefs via Poisson-binomial dynamic programming |
| Hedge / multiplicative weights | Full counterfactual generalized-cost vector | Stable log-space full-information no-regret learning |
| Independent Q-learning | Experienced reward for the selected action only | Stateless repeated-game specialization with epsilon-greedy exploration |

The common paired initialization is displayed as step zero but excluded from the
configured `T` learner rounds, regret, empirical CCE, and post-initialization
running averages. Offline counterfactual evaluation never enters Q-learning's
update.

## Benchmarks

- **Pigou:** constant route `1` versus normalized congestion route `x=k/N`;
  exact symmetry-reduced scaling for `N = 5, 10, 20, 50, 100, 200`.
- **Braess:** normalized four-node directed network with the zero-cost central
  edge present, removed, and present with marginal tolls.
- **Parallel links:** three heterogeneous affine links with two exact untolled
  pure-equilibrium load states of different welfare at `N=6`.
- **Directed grid:** a 3-by-4 bidirected network, two origin-destination classes,
  and four bounded shortest-simple-path actions per player.
- **Seeded random affine networks:** strongly connected directed robustness
  instances with capped path sets and monotone nonnegative costs.

Human-readable benchmark definitions are in [`configs/`](configs/), with typed
constructors in [`src/efficient_equilibria/benchmarks/`](src/efficient_equilibria/benchmarks/).

## Exact analysis

`analyze_exact` enumerates every labelled action profile only when the profile
count is below an explicit threshold. `analyze_symmetric_loads` exactly collapses
permutations of homogeneous agents into action-load compositions. Both return all
pure equilibria, all social optima, equilibrium load summaries, exact PoA, and
exact PoS. Threshold refusal is explicit; no heuristic is labelled exact.

## Install

Python 3.11 or newer is required.

```bash
git clone https://github.com/mihirrao-10/learning-efficient-equilibria-in-congestion-games.git
cd learning-efficient-equilibria-in-congestion-games
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install ".[dev]"
```

Or use:

```bash
make setup
```

## Reproduce

```bash
make test          # complete pytest suite
make coverage      # branch-aware coverage and HTML report
make lint          # Ruff
make typecheck     # strict mypy
make check         # lint, strict mypy, and branch-aware coverage
make quick         # 3 seeds, 180 rounds, complete reduced site pipeline
make experiments   # 20 seeds, 500 rounds, final checked-in results
make figures       # SVG + PNG publication figures from full.json
make site          # regenerate checked browser data + generated result docs
```

Equivalent direct commands:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m pytest --cov=efficient_equilibria --cov-report=term-missing
.venv/bin/python -m ruff check src tests scripts
.venv/bin/python -m mypy src
.venv/bin/python -m efficient_equilibria run --config configs/quick.yaml
.venv/bin/python -m efficient_equilibria figures --results results/aggregate/quick.json
.venv/bin/python -m efficient_equilibria site --results results/aggregate/quick.json
.venv/bin/python -m efficient_equilibria run --config configs/full.yaml
.venv/bin/python -m efficient_equilibria figures --results results/aggregate/full.json
.venv/bin/python -m efficient_equilibria site --results results/aggregate/full.json
```

The result metadata records seeds, configuration hash, dependency and Python
versions, UTC timestamp, platform, suite runtime, and Git commit when one exists.
The repository keeps aggregate/downsampled evidence and one compact selected run
per condition rather than large raw trajectories.

## Python API

```python
from efficient_equilibria.algorithms import AlgorithmConfig, run_hedge
from efficient_equilibria.benchmarks import make_pigou_game
from efficient_equilibria.exact import analyze_symmetric_loads

game = make_pigou_game(population=10, tolled=True)
exact = analyze_symmetric_loads(game)
run = run_hedge(game, AlgorithmConfig(horizon=500, seed=11))

print(exact.price_of_anarchy)
print(run.trajectory[-1].empirical_cce_gap)
```

The CLI can also print an exact benchmark analysis:

```bash
.venv/bin/python -m efficient_equilibria analyze braess --population 8 --central-edge
```

## Repository layout

```text
.
├── .github/workflows/       # Python 3.11 CI and GitHub Pages deployment
├── configs/                 # suite and benchmark YAML
├── docs/                    # theory, experiments, generated results, limitations, resume
├── results/
│   ├── aggregate/           # quick/full public result payloads
│   ├── figures/             # generated SVG and PNG figures
│   ├── metadata/            # reproducibility envelopes
│   └── selected-runs/       # compact representative trajectories
├── scripts/                 # direct pipeline entry points
├── site/                    # standalone static GitHub Pages artifact
├── src/efficient_equilibria/
│   ├── algorithms/          # BR, fictitious play, Hedge, independent Q
│   ├── benchmarks/          # Pigou, Braess, parallel, grid, random
│   ├── experiments/         # deterministic runner and aggregation
│   └── visualization/       # figures, networks, browser data, generated prose
└── tests/                   # unit, invariant, algorithm, pipeline, and publication tests
```

## Static website

`site/` contains only HTML, CSS, JavaScript, one social-preview image, and
precomputed JSON. The browser replays checked trajectories generated by the
Python experiment pipeline; it does not rerun stochastic learning in JavaScript.
`make site` deterministically rebuilds the browser payloads and generated result
documentation from `results/aggregate/full.json`. The site needs no Python
backend, database, API key, or external data service at runtime.

Serve the project locally from the repository root so relative data URLs behave
the same way they do under the GitHub Pages project subpath:

```bash
python3 -m http.server 8000 --directory site
```

Then open <http://localhost:8000/>. The static theory and checked default Pigou
snapshot remain readable without JavaScript or if a generated data file cannot
be loaded. GitHub Actions deploys the checked `site/` directory as-is rather than
rerunning the experiment suite during the Pages job, so run `make site` and
`make check` before committing regenerated results or site code.

With the local server running and Chrome or Chromium installed, the dependency-free
browser check exercises all 32 generated conditions at the initial, middle, and
final checkpoints in every replay view. It also checks the five maintained
viewports, keyboard focus, contrast, reduced motion, no-JavaScript and missing-data
fallbacks, screenshots, and print output:

```bash
.venv/bin/python scripts/browser_qa.py \
  --url http://localhost:8000/ \
  --output /tmp/congestion-site-qa
```

## Limitations

This study uses finite path sets, atomic populations, fixed monotone latency
models, synthetic networks, and an exponential exact-enumeration boundary.
Product-form fictitious-play beliefs discard empirical opponent correlation.
Hedge assumes full-information counterfactual feedback. Independent Q-learning
is stateless and faces a nonstationary multi-agent environment. Confidence bands
describe seed variation for configured synthetic games, not a real transport
population. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Documentation

- [Theory and derivations](docs/THEORY.md)
- [Experimental hypotheses and controls](docs/EXPERIMENTS.md)
- [Generated full-suite results](docs/RESULTS.md)
- [Limitations](docs/LIMITATIONS.md)
- [References](docs/REFERENCES.md)
- [Resume and interview material](docs/RESUME.md)

## References

The conceptual foundation is Yoav Shoham and Kevin Leyton-Brown's *Multiagent
Systems*, especially §§6.4, 7.2, 7.4, 7.5, and Chapter 10. The project also cites
Rosenthal on congestion-game potentials, Roughgarden and Tardos on selfish
routing, Freund and Schapire on multiplicative weights, Watkins and Dayan on
Q-learning, and primary no-regret/CCE and Braess sources. Full bibliographic
details and verified chapter references are in [docs/REFERENCES.md](docs/REFERENCES.md).

## License

[MIT](LICENSE)
