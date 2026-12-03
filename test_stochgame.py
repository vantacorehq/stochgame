import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stochgame as sg  # noqa: E402


def test_selftest():
    sg.selftest()


def test_nash_gap_zero_at_pd_equilibrium():
    x = y = np.array([0.0, 1.0])  # (defect, defect)
    assert sg.nash_gap(sg.PD, sg.PD.T, x, y) == pytest.approx(0.0)


def test_shapley_matches_matrix_game_value():
    V, _ = sg.shapley(sg.matrix_game(sg.PENNIES))
    assert V[0] == pytest.approx(0.0, abs=1e-9)


def test_invalid_transition_rows_rejected():
    P = np.full((1, 2, 2, 1), 2.0)  # rows sum to 2
    R = np.zeros((1, 2, 2, 2))
    with pytest.raises(ValueError):
        sg.StochasticGame(P, R)


def test_play_shapes_and_zero_sum():
    g = sg.matrix_game(sg.PENNIES)
    res = sg.play(g, [sg.RandomAgent(), sg.RandomAgent()], episodes=5, horizon=10)
    assert res.returns.shape == (5, 2)
    assert res.freq.shape == (5, 2, 2)
    assert np.allclose(res.returns.sum(1), 0.0)


def test_play_is_reproducible():
    def run():
        return sg.play(sg.commons(), [sg.QLearner(), sg.QLearner()],
                       episodes=20, horizon=30, seed=42).returns
    assert np.array_equal(run(), run())


def test_custom_agent_in_tournament():
    class Sulky(sg.Agent):
        name = "Sulky"

        def reset(self): self.bad = 0
        def new_episode(self): self.bad = 0
        def act(self, s): return 1 if self.bad >= 2 else 0
        def observe(self, s, acts, r, s2, done):
            self.bad = self.bad + 1 if acts[1 - self.me] == 1 else 0

    names, M = sg.tournament(sg.prisoners_dilemma(), {"TFT": sg.TitForTat, "Sulky": Sulky},
                             episodes=3, horizon=20)
    assert names == ["TFT", "Sulky"]
    assert M.shape == (2, 2)
    assert M[0, 0] == pytest.approx(3.0)  # TFT vs TFT: full cooperation


def test_solver_rejects_empty_and_non_finite_payoff_matrices():
    with pytest.raises(ValueError):
        sg.solve_zero_sum(np.empty((0, 2)))
    with pytest.raises(ValueError):
        sg.solve_zero_sum(np.array([[np.nan]]))


def test_stochastic_game_rejects_negative_transition_probabilities():
    P = np.full((2, 2, 2, 2), 0.5)
    P[0, 0, 0] = [-0.1, 1.1]
    R = np.zeros((2, 2, 2, 2))
    with pytest.raises(ValueError):
        sg.StochasticGame(P, R)


def test_stochastic_game_validates_start_gamma_terminal_and_actions():
    P = np.ones((1, 2, 2, 1))
    R = np.zeros((1, 2, 2, 2))
    with pytest.raises(ValueError):
        sg.StochasticGame(P, R, start=[0.0])
    with pytest.raises(ValueError):
        sg.StochasticGame(P, R, gamma=1.0)
    with pytest.raises(ValueError):
        sg.StochasticGame(P, R, terminal=[False, True])
    game = sg.StochasticGame(P, R)
    with pytest.raises(ValueError):
        game.step((-1, 0), np.random.default_rng(0))
    with pytest.raises(ValueError):
        game.step((0,), np.random.default_rng(0))
    with pytest.raises(ValueError):
        game.step((True, 0), np.random.default_rng(0))
    with pytest.raises(ValueError):
        sg.StochasticGame(P, R, gamma=True)
    with pytest.raises(ValueError):
        sg.StochasticGame(P, R, terminal=[2])
    with pytest.raises(ValueError):
        sg.StochasticGame(P * 1.000001, R)

    terminal_game = sg.StochasticGame(P, R, terminal=[True])
    with pytest.raises(ValueError):
        terminal_game.step((0, 0), np.random.default_rng(0))



def test_stochastic_game_owns_immutable_model_arrays():
    P = np.ones((1, 2, 2, 1))
    R = np.zeros((1, 2, 2, 2))
    game = sg.StochasticGame(P, R)
    P[0, 0, 0, 0] = 0.0
    R[0, 0, 0, 0] = 99.0
    assert game.P[0, 0, 0, 0] == 1.0
    assert game.R[0, 0, 0, 0] == 0.0
    with pytest.raises(ValueError):
        game.P[0, 0, 0, 0] = 0.5
    with pytest.raises(ValueError):
        game.start[0] = 0.0


def test_shapley_rejects_non_zero_sum_rewards():
    P = np.ones((1, 2, 2, 1))
    R = np.ones((1, 2, 2, 2))
    game = sg.StochasticGame(P, R)
    with pytest.raises(ValueError):
        sg.shapley(game)


@pytest.mark.parametrize("kwargs", [
    {"episodes": 0},
    {"horizon": 0},
    {"episodes": True},
])
def test_play_rejects_invalid_run_dimensions(kwargs):
    with pytest.raises(ValueError):
        sg.play(sg.matrix_game(sg.PENNIES), [sg.RandomAgent(), sg.RandomAgent()], **kwargs)


def test_play_handles_episodes_that_start_in_terminal_states():
    P = np.ones((1, 1, 1, 1))
    R = np.zeros((1, 1, 1, 2))
    game = sg.StochasticGame(P, R, terminal=[True])
    result = sg.play(game, [sg.Always(0), sg.Always(0)], episodes=3, horizon=5)
    assert result.steps.tolist() == [0, 0, 0]
    assert np.all(result.returns == 0.0)


def test_tournament_uses_actual_steps_when_games_terminate_early():
    P = np.zeros((2, 1, 1, 2))
    P[0, 0, 0, 1] = 1.0
    P[1, 0, 0, 1] = 1.0
    R = np.zeros((2, 1, 1, 2))
    R[0, 0, 0, 0] = 10.0
    game = sg.StochasticGame(P, R, start=[1.0, 0.0], terminal=[False, True])
    names, matrix = sg.tournament(
        game,
        {"Always": lambda: sg.Always(0)},
        episodes=2,
        horizon=10,
    )
    assert names == ["Always"]
    assert matrix[0, 0] == pytest.approx(10.0)


def test_tournament_rejects_invalid_inputs():
    game = sg.prisoners_dilemma()
    with pytest.raises(ValueError):
        sg.tournament(game, {})
    with pytest.raises(ValueError):
        sg.tournament(game, {"agent": sg.RandomAgent}, horizon=0)
    three_player = sg.StochasticGame(
        np.ones((1, 2, 2, 2, 1)),
        np.zeros((1, 2, 2, 2, 3)),
    )
    with pytest.raises(ValueError):
        sg.tournament(three_player, {"agent": sg.RandomAgent})


def test_replicator_rejects_invalid_initial_population_and_parameters():
    with pytest.raises(ValueError):
        sg.replicator(sg.PD, [0.0, 0.0])
    with pytest.raises(ValueError):
        sg.replicator(sg.PD, [1.0, 0.0], dt=float("nan"))
    with pytest.raises(ValueError):
        sg.replicator(sg.PD, [1.0, 0.0], steps=-1)
    assert sg.replicator(sg.PD, [1.0, 0.0], steps=0).shape == (1, 2)


def test_nash_solver_rejects_malformed_payoff_matrices():
    with pytest.raises(ValueError):
        sg.nash_equilibria(np.ones((2, 2)), np.ones((3, 2)))
    with pytest.raises(ValueError):
        sg.nash_equilibria(np.array([[np.nan]]), np.zeros((1, 1)))


def test_format_matrix_handles_empty_and_rejects_shape_mismatch():
    assert sg.format_matrix([], np.empty((0, 0))) == "(no agents)"
    with pytest.raises(ValueError):
        sg.format_matrix(["A", "B"], np.zeros((1, 1)))


@pytest.mark.parametrize("levels", [0, -1, True, 1.5])
def test_commons_rejects_invalid_level_counts(levels):
    with pytest.raises(ValueError):
        sg.commons(levels=levels)


@pytest.mark.parametrize("name,value", [
    ("p_grow", -0.1),
    ("p_grow", 1.1),
    ("p_grow", float("nan")),
    ("p_revive", -0.1),
    ("p_revive", 1.1),
    ("p_revive", float("inf")),
    ("p_revive", True),
])
def test_commons_rejects_invalid_transition_probabilities(name, value):
    with pytest.raises(ValueError):
        sg.commons(**{name: value})


def test_commons_accepts_single_level_and_probability_boundaries():
    game = sg.commons(levels=1, p_grow=0.0, p_revive=1.0)
    assert game.S == 1
    assert np.allclose(game.P.sum(-1), 1.0)
