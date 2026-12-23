"""
Motion primitives that let a vision-language model drive the PandaOmron robot
through tool calls.

Everything here uses only what a policy is allowed to see: the three camera
images and the proprioceptive state returned by RoboCasaGymEnv. No simulator
state (object poses, fixture state, success signal) is read or exposed.

Conventions (verified empirically against the default PandaOmron controller):
  * arm position action: delta in the robot base frame, +x forward, +y left,
    +z up; ~1.2 cm per control step at full scale
  * arm rotation action: axis-angle delta about the base-frame axes;
    ~0.1 rad per control step at full scale
  * base_motion = [forward, left, yaw (CCW), torso up], active only when
    control_mode = 1; the arm action is zeroed while the base moves
  * control frequency is 20 Hz
"""

import gc

import numpy as np
import robosuite.utils.transform_utils as T

CONTROL_FREQ = 20

# per-call limits, so a single bad tool call cannot burn the whole episode
MAX_ARM_TRANSLATION = 0.30  # m
MAX_ARM_ROTATION = 90.0  # deg
MAX_BASE_TRANSLATION = 1.5  # m
MAX_BASE_ROTATION = 180.0  # deg
MAX_TORSO_DELTA = 0.4  # m
MAX_WAIT_STEPS = 200

# A primitive gives up once it has made no progress for this many control steps.
# Kept short because every step counts against the episode's step budget.
ARM_STALL_STEPS = 10
BASE_STALL_STEPS = 12
TORSO_STALL_STEPS = 8
SETTLE_STEPS = 2


class EpisodeOver(Exception):
    """Raised from inside a primitive when the episode must stop immediately."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _quat_err_axisangle(q_target, q_current):
    """Rotation vector taking q_current to q_target, expressed in the base frame."""
    dq = T.quat_multiply(q_target, T.quat_inverse(q_current))
    if dq[3] < 0:
        dq = -dq
    return T.quat2axisangle(dq)


def _yaw(quat):
    return T.mat2euler(T.quat2mat(quat))[2]


class RobotToolExecutor:
    """
    Wraps a RoboCasaGymEnv and exposes closed-loop motion primitives.

    Args:
        env: RoboCasaGymEnv (from gym.make("robocasa/<Task>", ...))
        max_env_steps (int): control-step budget for the episode
        frame_hook (callable): called with the observation dict after every
            control step (used for video recording)
    """

    def __init__(self, env, max_env_steps, frame_hook=None):
        self.env = env
        self.max_env_steps = max_env_steps
        self.frame_hook = frame_hook
        self.obs = None
        self.steps = 0
        self.success = False
        self.gripper_closed = False

    # ------------------------------------------------------------------ #
    # low level
    # ------------------------------------------------------------------ #
    def _release_old_render_context(self):
        """
        Work around a robosuite teardown bug that blinds the cameras.

        A hard reset builds a new simulator and rendering context, but the old
        context is only destroyed later, whenever Python's garbage collector runs.
        Its destructor frees its GL buffers without making its own GL context
        current, so it deletes the buffers of the new context instead, and every
        camera image from then on is noise or black. Freeing the old buffers here,
        with the old context current, makes that late destructor a no-op.
        """
        raw = self.env.unwrapped
        while not hasattr(raw, "sim") and hasattr(raw, "env"):
            raw = raw.env
        sim = getattr(raw, "sim", None)
        ctx = getattr(sim, "_render_context_offscreen", None)
        if ctx is not None and getattr(raw, "hard_reset", False):
            ctx.gl_ctx.make_current()
            ctx.con.free()

    def _arm_joints_at_limit(self):
        """
        1-based numbers of the arm joints within 0.05 rad of a limit. Joint angles are
        proprioception (a real arm reads them from its encoders); they are not part of
        the standard policy observation, so this is read from the robot model.
        """
        try:
            raw = self.env.unwrapped
            while not hasattr(raw, "robots") and hasattr(raw, "env"):
                raw = raw.env
            robot = raw.robots[0]
            q = raw.sim.data.qpos[robot._ref_arm_joint_pos_indexes]
            limits = raw.sim.model.jnt_range[robot._ref_arm_joint_indexes]
        except Exception:
            return []
        return [
            i + 1
            for i, (qi, (lo, hi)) in enumerate(zip(q, limits))
            if lo != hi and not (lo + 0.05 < qi < hi - 0.05)
        ]

    def reset(self, seed=None):
        self._release_old_render_context()
        self.obs, _ = self.env.reset(seed=seed)
        # run any pending destructors now, not at a random point mid-episode
        gc.collect()
        self.steps = 0
        self.success = False
        self.gripper_closed = False
        if self.frame_hook is not None:
            self.frame_hook(self.obs)
        return self.obs

    def _state(self):
        o = self.obs
        return dict(
            eef_pos=np.array(o["state.end_effector_position_relative"], dtype=float),
            eef_quat=np.array(o["state.end_effector_rotation_relative"], dtype=float),
            base_pos=np.array(o["state.base_position"], dtype=float),
            base_quat=np.array(o["state.base_rotation"], dtype=float),
            gripper_qpos=np.array(o["state.gripper_qpos"], dtype=float),
        )

    def _step(self, arm_pos=None, arm_rot=None, base=None, base_mode=False):
        if self.steps >= self.max_env_steps:
            raise EpisodeOver("step_budget_exhausted")
        action = {
            "action.end_effector_position": np.zeros(3, dtype=np.float32),
            "action.end_effector_rotation": np.zeros(3, dtype=np.float32),
            "action.gripper_close": np.array(
                [1.0 if self.gripper_closed else 0.0], dtype=np.float32
            ),
            "action.base_motion": np.zeros(4, dtype=np.float32),
            "action.control_mode": np.array(
                [1.0 if base_mode else 0.0], dtype=np.float32
            ),
        }
        if arm_pos is not None:
            action["action.end_effector_position"][:] = np.clip(arm_pos, -1, 1)
        if arm_rot is not None:
            action["action.end_effector_rotation"][:] = np.clip(arm_rot, -1, 1)
        if base is not None:
            action["action.base_motion"][:] = np.clip(base, -1, 1)

        self.obs, _, _, _, info = self.env.step(action)
        self.steps += 1
        if self.frame_hook is not None:
            self.frame_hook(self.obs)
        # the success flag ends the episode (standard eval behavior) but is
        # never reported back to the model
        if info["success"]:
            self.success = True
            raise EpisodeOver("success")

    def _settle(self, n=SETTLE_STEPS):
        for _ in range(n):
            self._step()

    # ------------------------------------------------------------------ #
    # what the model sees
    # ------------------------------------------------------------------ #
    def proprio_text(self):
        s = self._state()
        eef = s["eef_pos"]
        rpy = np.degrees(T.mat2euler(T.quat2mat(s["eef_quat"])))
        width = float(np.abs(s["gripper_qpos"]).sum())
        return (
            f"gripper position in base frame (m): x={eef[0]:+.3f} (forward), "
            f"y={eef[1]:+.3f} (left), z={eef[2]:+.3f} (up)\n"
            f"gripper orientation in base frame (roll, pitch, yaw deg): "
            f"{rpy[0]:+.0f}, {rpy[1]:+.0f}, {rpy[2]:+.0f}\n"
            f"gripper opening: {width * 100:.1f} cm "
            f"(commanded {'closed' if self.gripper_closed else 'open'})\n"
            f"base pose in world: x={s['base_pos'][0]:+.2f} m, y={s['base_pos'][1]:+.2f} m, "
            f"heading={np.degrees(_yaw(s['base_quat'])):+.0f} deg, "
            f"torso height={s['base_pos'][2]:.2f} m (range 0.70 to 1.04)\n"
            f"time used: {self.steps}/{self.max_env_steps} control steps "
            f"({self.steps / CONTROL_FREQ:.0f}s of {self.max_env_steps / CONTROL_FREQ:.0f}s)"
        )

    # ------------------------------------------------------------------ #
    # primitives (each returns a short text result for the model)
    # ------------------------------------------------------------------ #
    def move_arm(self, dx, dy, dz, rot_x_deg=0.0, rot_y_deg=0.0, rot_z_deg=0.0):
        d = np.array([dx, dy, dz], dtype=float)
        norm = np.linalg.norm(d)
        if norm > MAX_ARM_TRANSLATION:
            d *= MAX_ARM_TRANSLATION / norm
        rotvec = np.radians(np.array([rot_x_deg, rot_y_deg, rot_z_deg], dtype=float))
        ang = np.linalg.norm(rotvec)
        if ang > np.radians(MAX_ARM_ROTATION):
            rotvec *= np.radians(MAX_ARM_ROTATION) / ang
            ang = np.radians(MAX_ARM_ROTATION)

        s0 = self._state()
        target_pos = s0["eef_pos"] + d
        if ang > 1e-6:
            target_quat = T.quat_multiply(T.axisangle2quat(rotvec), s0["eef_quat"])
        else:
            target_quat = s0["eef_quat"]

        max_steps = int(20 + np.linalg.norm(d) / 0.006 + ang / 0.04)
        best_err, stalled, status = np.inf, 0, "timed out before reaching the target"
        for _ in range(max_steps):
            s = self._state()
            pos_err = target_pos - s["eef_pos"]
            rot_err = _quat_err_axisangle(target_quat, s["eef_quat"])
            err = np.linalg.norm(pos_err) + 0.1 * np.linalg.norm(rot_err)
            if np.linalg.norm(pos_err) < 0.008 and np.linalg.norm(rot_err) < 0.05:
                status = "reached target"
                break
            # stop early if we are no longer making progress (contact / joint limit)
            if err < best_err - 0.002:
                best_err, stalled = err, 0
            else:
                stalled += 1
                if stalled >= ARM_STALL_STEPS:
                    if np.linalg.norm(pos_err) < 0.015 and np.linalg.norm(rot_err) < 0.09:
                        status = "reached target"
                    else:
                        at_limit = self._arm_joints_at_limit()
                        if at_limit:
                            status = (
                                "stopped early: the arm is at a joint limit (joint "
                                + ", ".join(str(j) for j in at_limit)
                                + ") and cannot continue in this direction; move the base or torso, or approach with a different gripper orientation"
                            )
                        else:
                            status = "stopped early: arm is no longer making progress and is not at a joint limit, so it is either pressing against something or stretched to the edge of its reach"
                    break
            self._step(arm_pos=pos_err / 0.03, arm_rot=rot_err / 0.2)

        s1 = self._state()
        moved = s1["eef_pos"] - s0["eef_pos"]
        rotated = np.degrees(_quat_err_axisangle(s1["eef_quat"], s0["eef_quat"]))
        return (
            f"move_arm: {status}. Actual gripper displacement (m): "
            f"dx={moved[0]:+.3f}, dy={moved[1]:+.3f}, dz={moved[2]:+.3f}; "
            f"rotation (deg): {rotated[0]:+.0f}, {rotated[1]:+.0f}, {rotated[2]:+.0f}"
        )

    def set_gripper(self, closed):
        self.gripper_closed = bool(closed)
        prev, still = float(np.abs(self._state()["gripper_qpos"]).sum()), 0
        for i in range(15):
            self._step()
            width = float(np.abs(self._state()["gripper_qpos"]).sum())
            still = still + 1 if abs(width - prev) < 0.0005 else 0
            prev = width
            if i >= 3 and still >= 2:
                break
        width = float(np.abs(self._state()["gripper_qpos"]).sum())
        return (
            f"set_gripper: commanded {'closed' if closed else 'open'}; "
            f"finger opening is now {width * 100:.1f} cm"
        )

    def move_base(self, forward, left, rotate_deg):
        # Translate first, then rotate in place. The two are not blended because
        # the reported base position is not the center of rotation, so turning
        # shifts it and a combined controller would fight itself.
        d = np.array([forward, left], dtype=float)
        norm = np.linalg.norm(d)
        if norm > MAX_BASE_TRANSLATION:
            d *= MAX_BASE_TRANSLATION / norm
            norm = MAX_BASE_TRANSLATION
        dyaw = np.radians(np.clip(rotate_deg, -MAX_BASE_ROTATION, MAX_BASE_ROTATION))

        s0 = self._state()
        yaw0 = _yaw(s0["base_quat"])
        c, s_ = np.cos(yaw0), np.sin(yaw0)
        moved, status = np.zeros(2), []

        if norm > 1e-3:
            target_xy = s0["base_pos"][:2] + np.array(
                [c * d[0] - s_ * d[1], s_ * d[0] + c * d[1]]
            )
            best_err, stalled, outcome = np.inf, 0, "timed out"
            for _ in range(int(30 + norm / 0.004)):
                s = self._state()
                yaw = _yaw(s["base_quat"])
                err_world = target_xy - s["base_pos"][:2]
                cy, sy = np.cos(yaw), np.sin(yaw)
                err_base = np.array(
                    [
                        cy * err_world[0] + sy * err_world[1],
                        -sy * err_world[0] + cy * err_world[1],
                    ]
                )
                err = np.linalg.norm(err_base)
                if err < 0.02:
                    outcome = "reached target"
                    break
                if err < best_err - 0.003:
                    best_err, stalled = err, 0
                else:
                    stalled += 1
                    if stalled >= BASE_STALL_STEPS:
                        outcome = "stopped early, probably blocked by an obstacle"
                        break
                # hold the starting heading while translating
                yaw_hold = _wrap_angle(yaw0 - yaw)
                self._step(
                    base=[err_base[0] / 0.10, err_base[1] / 0.10, yaw_hold / 0.25, 0.0],
                    base_mode=True,
                )
            dw = self._state()["base_pos"][:2] - s0["base_pos"][:2]
            moved = np.array([c * dw[0] + s_ * dw[1], -s_ * dw[0] + c * dw[1]])
            status.append(f"translation {outcome}")

        # track the heading as an accumulated angle so 180 deg turns are unambiguous
        yaw_travelled, prev_yaw = 0.0, _yaw(self._state()["base_quat"])
        if abs(dyaw) > 1e-3:
            best_err, stalled, outcome = np.inf, 0, "timed out"
            for _ in range(int(30 + abs(dyaw) / 0.02)):
                yaw = _yaw(self._state()["base_quat"])
                yaw_travelled += _wrap_angle(yaw - prev_yaw)
                prev_yaw = yaw
                yaw_err = dyaw - yaw_travelled
                if abs(yaw_err) < np.radians(2):
                    outcome = "reached target"
                    break
                if abs(yaw_err) < best_err - 0.005:
                    best_err, stalled = abs(yaw_err), 0
                else:
                    stalled += 1
                    if stalled >= BASE_STALL_STEPS:
                        outcome = "stopped early, probably blocked by an obstacle"
                        break
                self._step(base=[0.0, 0.0, yaw_err / 0.25, 0.0], base_mode=True)
            status.append(f"rotation {outcome}")
        self._settle()

        return (
            f"move_base: {'; '.join(status) or 'nothing to do'}. Actual base motion: "
            f"forward={moved[0]:+.2f} m, left={moved[1]:+.2f} m, "
            f"then rotation={np.degrees(yaw_travelled):+.0f} deg"
        )

    def move_torso(self, dz):
        dz = float(np.clip(dz, -MAX_TORSO_DELTA, MAX_TORSO_DELTA))
        z0 = self._state()["base_pos"][2]
        target = z0 + dz
        best_err, stalled, status = np.inf, 0, "timed out before reaching the target"
        for _ in range(int(20 + abs(dz) / 0.008)):
            err = target - self._state()["base_pos"][2]
            if abs(err) < 0.01:
                status = "reached target"
                break
            if abs(err) < best_err - 0.002:
                best_err, stalled = abs(err), 0
            else:
                stalled += 1
                if stalled >= TORSO_STALL_STEPS:
                    status = (
                        "stopped early: torso is at its "
                        + ("lowest" if dz < 0 else "highest")
                        + " position and cannot go further"
                    )
                    break
            self._step(base=[0.0, 0.0, 0.0, err / 0.05], base_mode=True)
        self._settle()
        z1 = self._state()["base_pos"][2]
        return f"move_torso: {status}. Torso height changed by {z1 - z0:+.2f} m (now {z1:.2f} m)"

    def wait(self, seconds):
        n = int(np.clip(round(seconds * CONTROL_FREQ), 1, MAX_WAIT_STEPS))
        for _ in range(n):
            self._step()
        return f"wait: held still for {n / CONTROL_FREQ:.1f} s"
