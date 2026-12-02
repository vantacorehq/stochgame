<p align="center">
  <img src="banner.gif" alt="stochgame" width="100%">
</p>

<p align="center">
  <a href="https://github.com/vantacorehq/stochgame/actions/workflows/ci.yml"><img src="https://github.com/vantacorehq/stochgame/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/deps-numpy%20only-brightgreen" alt="numpy only">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT"></a>
</p>

# stochgame

Stochastic games: zero-sum Nash, Shapley values, replicator dynamics, and a reproducible match runner.
**Single file, one dependency: `numpy`.**

## Quick start

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install numpy
git clone https://github.com/vantacorehq/stochgame.git
cd stochgame
python stochgame.py selftest
python stochgame.py demo
```

Or install NumPy in an existing environment and copy `stochgame.py` into your project.

## What's inside

| Block | Contents |
|---|---|
| Solvers | Exact LP for zero-sum games, support enumeration for bimatrix Nash equilibria, `nash_gap` |
| `StochasticGame` | N players, S states, transition and reward tensors, terminal states |
| Planning | Shapley value iteration for two-player zero-sum stochastic games |
| Agents | Random, Q-learning, Minimax-Q, regret matching, Tit-for-Tat, Grim Trigger, Pavlov |
| Simulation | `play`, round-robin `tournament`, replicator dynamics |
| Games | Prisoner's dilemma, stag hunt, chicken, rock-paper-scissors, matching pennies, commons, random games |

## Examples

### Two Q-learners

```python
import stochgame as sg

game = sg.commons()
agents = [sg.QLearner(), sg.QLearner()]
result = sg.play(game, agents, episodes=300, horizon=50, seed=42)
print(result.returns[-30:].mean(axis=0))
```

### Tournament

```python
names, matrix = sg.tournament(
    sg.prisoners_dilemma(),
    {"TFT": sg.TitForTat, "ALLD": lambda: sg.Always(1), "Pavlov": sg.Pavlov},
)
print(sg.format_matrix(names, matrix))
```

### Solve a zero-sum stochastic game

```python
values, policies = sg.shapley(sg.random_game(4, 3, 3, seed=7))
```

### Enumerate bimatrix Nash equilibria

```python
for row, column in sg.nash_equilibria(sg.CHICKEN, sg.CHICKEN.T):
    print(row.round(2), column.round(2))
```

### Write a custom agent

Subclass `Agent`, implement `act(state)`, and optionally implement `observe(state, actions, reward, next_state, done)`.

```python
class Sulky(sg.Agent):
    name = "Sulky"

    def reset(self):
        self.bad = 0

    def new_episode(self):
        self.bad = 0

    def act(self, state):
        return 1 if self.bad >= 2 else 0

    def observe(self, state, actions, reward, next_state, done):
        self.bad = self.bad + 1 if actions[1 - self.me] == 1 else 0
```

## Development

```bash
python -m pip install numpy pytest
python -m pytest -q
python stochgame.py selftest
```

## Repository layout

```
stochgame.py          # engine
test_stochgame.py     # automated tests
banner.gif            # README banner
.github/workflows/    # CI
```

## References

- Shapley (1953), *Stochastic games*
- Littman (1994), *Markov games as a framework for multi-agent reinforcement learning*
- Axelrod (1984), *The Evolution of Cooperation*

## License

[MIT](LICENSE)
