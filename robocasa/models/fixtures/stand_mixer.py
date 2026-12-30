import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from robosuite.utils.mjcf_utils import find_elements

from robocasa.models.fixtures import Fixture


class StandMixer(Fixture):
    """
    Stand mixer fixture class
    """

    def __init__(
        self,
        xml="fixtures/stand_mixers/StandMixer003",
        name="stand_mixer",
        mirror_placement=False,
        *args,
        **kwargs,
    ):
        super().__init__(
            xml=xml, name=name, duplicate_collision_geoms=False, *args, **kwargs
        )
        self.mirror_placement = mirror_placement

        self._button_head_lock = False
        self._speed_dial_knob_value = 0.0
        self._head_value = 0.0

        # Joint name mapping
        prefix = self._get_joint_prefix()
        self._joint_names = {
            "button_head_lock": f"{prefix}button_head_lock_joint",
            "bowl": f"{prefix}bowl_joint",
            "knob_speed": f"{prefix}knob_speed_joint",
            "head": f"{prefix}head_joint",
        }
        self._head_lock_name = f"{prefix}head_lock"
        self._add_head_lock()

    def _add_head_lock(self):
        """
        Adds the pin that holds the closed head of a mixer with a push button until the button is pressed.
        A lever (a hinge, or a slide of several cm) stays where it is put, so mixers with a lever get no pin.
        """
        btn = self._joint_names["button_head_lock"]
        elem = find_elements(self.worldbody, tags="joint", attribs={"name": btn})
        if elem.get("type") != "slide" or self._joint_infos[btn]["range"][1] > 0.02:
            return
        # holds the head joint at 0 when update_state switches it on; with the default solref a robot can tear it loose
        ET.SubElement(
            self.equality,
            "joint",
            name=self._head_lock_name,
            joint1=self._joint_names["head"],
            active="false",
            solref="0.004 1",
        )

    def _get_joint_prefix(self):
        return f"{self.naming_prefix}"

    def get_reset_region_names(self):
        return ("bowl",)

    def set_speed_dial_knob(self, env, knob_val):
        """
        Sets the speed of the stand mixer

        Args:
            knob_val (float): normalized value between 0 and 1 (max speed)
        """
        self._speed_dial_knob_value = np.clip(knob_val, 0.0, 1.0)
        jn = self._joint_names["knob_speed"]
        self.set_joint_state(
            env=env,
            min=self._speed_dial_knob_value,
            max=self._speed_dial_knob_value,
            joint_names=[jn],
        )

    def set_head_pos(self, env, head_val=1.0):
        """
        Sets the position of the head

        Args:
            head_val (float): normalized value between 0 (closed) and 1 (open)
        """
        self._head_value = np.clip(head_val, 0.0, 1.0)
        jn = self._joint_names["head"]

        self.set_joint_state(
            env=env,
            min=self._head_value,
            max=self._head_value,
            joint_names=[jn],
        )
        self.update_state(env)  # a locked head would be pulled shut again

    def update_state(self, env):
        """
        Update the state of the stand mixer
        """
        # read the button that releases the head
        btn = self._joint_names["button_head_lock"]
        if btn in env.sim.model.joint_names:
            pos = self.get_joint_state(env, [btn])[btn]
            self._button_head_lock = pos > 0.5

        # sync positions back into internal values
        mapping = {
            "_speed_dial_knob_value": "knob_speed",
            "_head_value": "head",
        }
        for attr, key in mapping.items():
            jn = self._joint_names[key]
            if jn in env.sim.model.joint_names:
                setattr(self, attr, self.get_joint_state(env, [jn])[jn])

        # the pin holds the head while it is closed and the button is not pressed
        lock_id = mujoco.mj_name2id(
            env.sim.model._model, mujoco.mjtObj.mjOBJ_EQUALITY, self._head_lock_name
        )
        if lock_id >= 0:  # models recorded before the pin was added do not have it
            env.sim.data.eq_active[lock_id] = (
                self._head_value < 0.01 and not self._button_head_lock
            )

    def check_item_in_bowl(self, env, obj_name, partial_check=False):
        """
        Check if an object is in the bowl of the stand mixer.
        """
        obj = env.objects[obj_name]
        sites = self.get_int_sites(relative=False)
        if partial_check:
            pts = [env.sim.data.body_xpos[env.obj_body_id[obj.name]].copy()]
            tol = 0.0
        else:
            pos = env.sim.data.body_xpos[env.obj_body_id[obj.name]]
            quat = env.sim.data.body_xquat[env.obj_body_id[obj.name]]
            pts = obj.get_bbox_points(trans=pos, rot=quat)
            tol = 1e-2

        for (_, (p0, px, py, pz)) in sites.items():
            u, v, w = px - p0, py - p0, pz - p0
            mid = p0 + 0.5 * (pz - p0)
            all_in = True
            for q in pts:
                cu, cv, cw = np.dot(u, q), np.dot(v, q), np.dot(w, q)
                if not (
                    (np.dot(u, p0) - tol <= cu <= np.dot(u, px) + tol)
                    and (np.dot(v, p0) - tol <= cv <= np.dot(v, py) + tol)
                    and (np.dot(w, p0) - tol <= cw <= np.dot(w, mid) + tol)
                ):
                    all_in = False
                    break
            if all_in:
                return True
        return False

    def get_state(self, env):
        """
        Returns a dictionary representing the state of the stand mixer.
        """
        st = {}
        for name, jn in self._joint_names.items():
            if jn in env.sim.model.joint_names:
                st[name] = getattr(self, f"_{name}_value", None)
        return st

    @property
    def nat_lang(self):
        return "stand mixer"
