import unittest

import mujoco
import numpy as np
import robosuite

from robocasa.models.fixtures import HingeCabinet, SingleCabinet


class TestCabinetDoors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = robosuite.make(
            "Kitchen",
            robots="PandaOmron",
            layout_ids=2,
            style_ids=2,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            seed=0,
        )
        cls.env.reset()
        cls.model = cls.env.sim.model._model
        cls.cabinets = [
            fxtr
            for fxtr in cls.env.fixtures.values()
            if isinstance(fxtr, (SingleCabinet, HingeCabinet))
        ]
        cls.joints = [
            cls.model.joint(name)
            for cab in cls.cabinets
            for name in cab.door_joint_names
        ]

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def _release(self, degrees):
        """Angles (degrees) of all doors 2 s after they were let go at rest."""
        data = mujoco.MjData(self.model)
        data.qpos[:] = self.env.sim.data.qpos
        # park the robot away from the doors
        data.qpos[self.model.joint("mobilebase0_joint_mobile_forward").qposadr] -= 20
        for joint in self.joints:
            sign = np.sign(joint.range.sum())
            data.qpos[joint.qposadr] = sign * np.radians(degrees)
        mujoco.mj_step(self.model, data, int(2 / self.model.opt.timestep))
        return [abs(np.degrees(data.qpos[j.qposadr[0]])) for j in self.joints]

    def test_door_shuts_itself_when_left_ajar(self):
        for degrees in (5, 15, 20):
            self.assertLess(max(self._release(degrees)), 1)

    def test_door_stays_when_left_open(self):
        for degrees in (30, 60, 85):
            np.testing.assert_allclose(self._release(degrees), degrees, atol=1)

    def test_door_does_not_touch_its_cabinet(self):
        excluded = {(s >> 16, s & 0xFFFF) for s in self.model.exclude_signature}
        for joint in self.joints:
            door = joint.bodyid[0]
            pair = (self.model.body_parentid[door], door)
            self.assertIn(tuple(sorted(pair)), excluded)

    def test_door_weighs_as_much_as_a_board(self):
        for cab in self.cabinets:
            mass = sum(
                self.model.body_subtreemass[self.model.joint(name).bodyid[0]]
                for name in cab.door_joint_names
            )
            self.assertAlmostEqual(mass / (cab.size[0] * cab.size[2]), 12.6, delta=0.2)


if __name__ == "__main__":
    unittest.main()
