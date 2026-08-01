# Theory and implemented definitions

This project studies a finite **atomic, unsplittable network-congestion game**. Agent
`i` chooses one path `a_i` from a finite path set between its own origin and
destination. An action profile is `a = (a_1, ..., a_N)`. Every directed edge `e`
has a nonnegative latency `c_e(k)` at integer load `k`; selected benchmarks may
evaluate the same function at normalized load `x = k/N`.

The notation is cost-minimizing throughout. Code-level tolerances affect floating
point comparisons only; they do not change the definitions below.

## Loads, private costs, and welfare

The number of agents using edge `e` is

```text
n_e(a) = |{i : e is in a_i}|.
```

Agent `i`'s true latency, toll payment, and generalized private cost are

```text
C_i(a) = sum_{e in a_i} c_e(n_e(a)),
T_i(a) = sum_{e in a_i} tau_e(n_e(a)),
G_i(a) = C_i(a) + T_i(a).
```

Total true social latency is

```text
SC(a) = sum_i C_i(a) = sum_e n_e(a) c_e(n_e(a)).
```

Tolls are transfers. `SC` therefore excludes toll revenue, while total generalized
cost and total toll revenue are reported separately.

## Rosenthal potential and pure equilibrium

In the untolled game, Rosenthal's exact potential is

```text
Phi(a) = sum_e sum_{j=1}^{n_e(a)} c_e(j).
```

Suppose agent `i` moves from path `p` to `q`, holding every opponent fixed. Edges
that are on both paths cancel. On an edge the agent leaves, both private cost and
potential lose `c_e(n_e)`; on an edge it joins, both gain `c_e(n_e + 1)`. Hence

```text
C_i(q, a_-i) - C_i(p, a_-i)
  = Phi(q, a_-i) - Phi(p, a_-i).
```

Every strict better-response move strictly decreases `Phi`. Because the pure
profile space is finite, asynchronous strict better response terminates at a pure
Nash equilibrium. This is a termination statement, not a welfare guarantee: a
local minimum of the potential need not minimize `SC`.

The implemented current-profile exploitability is

```text
epsilon(a) = max_i [G_i(a) - min_{a_i'} G_i(a_i', a_-i)].
```

For an untolled game `G_i = C_i`. A profile is a pure Nash equilibrium when
`epsilon(a)` is at most the documented numerical tolerance (`1e-9` in exact
analysis). “Approximate pure Nash” refers only to a positive but small value of
this current-profile quantity.

## Exact welfare ratios

For a finite instance with pure-equilibrium set `E` and globally optimal social
latency `SC*`, the exact pure-equilibrium ratios are

```text
PoA = max_{a in E} SC(a) / SC*,
PoS = min_{a in E} SC(a) / SC*.
```

The general analyzer enumerates every labelled profile below an explicit safety
threshold. For homogeneous path sets, a symmetry-reduced analyzer enumerates all
action-load compositions and still evaluates exact equilibrium and welfare
conditions. A threshold refusal is never relabelled as an approximate result.

## External regret and empirical CCE

For a trajectory `a^1, ..., a^T`, agent `i`'s cumulative external regret is

```text
R_i(T) = sum_t G_i(a^t)
         - min_{a_i'} sum_t G_i(a_i', a^t_-i).
```

The empirical distribution `mu_T` assigns mass `1/T` to each observed joint
profile, counting repeats. Its cost-based coarse-correlated-equilibrium deviation
gap is

```text
epsilon_CCE(mu_T)
  = max_i [E_mu G_i(a)
           - min_{a_i'} E_mu G_i(a_i', a_-i)].
```

The implementation reports this signed maximum exactly as defined above; a
negative value means every fixed action was more expensive than realized play.
Directly expanding the empirical expectations gives

```text
epsilon_CCE(mu_T) = max_i R_i(T) / T.
```

Thus sublinear external regret makes the **time-average empirical joint
distribution** an approximate CCE. It does not imply that the last pure profile
converges, that a Nash equilibrium is reached, or that welfare is optimal. The
implementation reports all of those objects separately.

## Discrete marginal-externality tolls

For load `k >= 1`, each user of edge `e` pays

```text
tau_e(k) = (k - 1) [c_e(k) - c_e(k - 1)].
```

The perceived edge cost telescopes:

```text
c_e(k) + tau_e(k)
  = k c_e(k) - (k - 1)c_e(k - 1).
```

Consequently the generalized-cost potential of the tolled game is

```text
sum_e sum_{j=1}^{n_e(a)} [c_e(j) + tau_e(j)]
  = sum_e n_e(a)c_e(n_e(a))
  = SC(a).
```

For every unilateral deviation,

```text
G_i(a_i', a_-i) - G_i(a)
  = SC(a_i', a_-i) - SC(a).
```

The test suite verifies both this identity and the untolled Rosenthal identity on
random profiles and deviations. The mechanism aligns unilateral private
incentives with local changes in true social latency. It does **not** imply that
every local minimum of `SC` is a global optimum in every finite game.

## Learning models and information

- **Asynchronous best response** uses the complete game model and exact unilateral
  counterfactual costs. Only one agent updates at a time.
- **Fictitious play** uses the complete game model and empirical marginal beliefs
  over each opponent's actions. For each edge it computes the exact
  Poisson-binomial distribution of other users under the product belief; expected
  path cost then follows by linearity of expectation.
- **Hedge** observes the full counterfactual generalized-cost vector after each
  realized round. It updates stable log weights using costs normalized by a known
  finite game-cost bound.
- **Independent Q-learning** is the singleton-state specialization of tabular
  Q-learning. Each learner updates only the selected action from its experienced
  reward `-G_i`; full counterfactuals are used afterward only for evaluation.

Experiment trajectories expose the paired exogenous initialization at step zero,
then record exactly `T` learner rounds. Regret and empirical-CCE calculations use
only those `T` rounds, never the unsampled initialization.

Independent learners face a nonstationary environment because their opponents are
learning too. The single-agent Q-learning convergence theorem therefore is not
claimed for these runs.
