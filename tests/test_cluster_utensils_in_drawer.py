from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robocasa.environments.kitchen.composite.organizing_utensils import (
    cluster_utensils_in_drawer as task,
)


def test_cluster_utensils_respects_the_instructed_sides():
    # A quarter turn puts the drawer's left/right axis along world y.
    drawer = SimpleNamespace(pos=np.array([1.2, -2.0, 0.8]), rot=np.pi / 2)
    names = ["drawer_fork", "counter_fork", "drawer_spoon", "counter_spoon"]
    data = SimpleNamespace(site_xpos=np.zeros((1, 3)))
    env = SimpleNamespace(
        drawer=drawer,
        fixtures={},
        obj_body_id={name: i for i, name in enumerate(names)},
        sim=SimpleNamespace(data=data),
        robots=[SimpleNamespace(eef_site_id={"right": 0})],
        fork_side="left",
        spoon_side="right",
    )

    def succeeds(*xs):
        data.body_xpos = np.array([drawer.pos + [0, x, 0] for x in xs])
        return task.ClusterUtensilsInDrawer._check_success(env)

    with patch.object(task.OU, "obj_inside_of", return_value=True):
        assert succeeds(-0.18, -0.12, 0.18, 0.12)
        assert not succeeds(0.18, 0.12, -0.18, -0.12)
        assert not succeeds(-0.18, -0.12, -0.08, -0.03)
        assert not succeeds(-0.03, 0.03, 0.18, 0.12)
        assert not succeeds(-0.18, -0.12, -0.03, 0.03)
        assert not succeeds(-0.18, -0.03, 0.18, 0.12)

        env.fork_side, env.spoon_side = "right", "left"
        assert succeeds(0.18, 0.12, -0.18, -0.12)
