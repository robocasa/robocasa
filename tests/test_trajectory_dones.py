"""Check terminal flags during state-to-observation dataset conversion."""

from unittest.mock import Mock

import numpy as np
import pytest

from robocasa.scripts.dataset_scripts.dataset_states_to_obs import extract_trajectory


@pytest.mark.parametrize(
    "done_mode, expected",
    [(0, [0, 1, 0]), (1, [0, 0, 1]), (2, [0, 1, 1]), (1, [1])],
)
def test_trajectory_termination_modes(done_mode, expected):
    env = Mock()
    env.env.get_ep_meta.return_value = {}
    env.reset_to.side_effect = lambda state: {"position": state["states"]}
    env.get_reward.return_value = 0.0
    env.is_success.side_effect = [{"task": False}, {"task": True}, {"task": False}]
    states = np.arange(len(expected)).reshape(-1, 1)
    trajectory = extract_trajectory(
        env, {"states": states[0]}, states, np.zeros_like(states), done_mode
    )
    np.testing.assert_array_equal(trajectory["dones"], expected)
