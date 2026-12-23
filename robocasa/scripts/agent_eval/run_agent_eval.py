"""
Evaluate a vision-language model, acting on its own, as a robot policy on
RoboCasa tasks. The model sees the three robot cameras plus proprioception and
controls the robot through tool calls (see robot_tools.py). It gets no
simulator state and no success signal.

Quick start (one episode):

    export ANTHROPIC_API_KEY=...
    python -m robocasa.scripts.agent_eval.run_agent_eval --tasks OpenCabinet

Check the simulator / tool / video pipeline without any API calls:

    python -m robocasa.scripts.agent_eval.run_agent_eval --tasks OpenCabinet --dry-run

See README.md in this directory for the full set of options.
"""

import argparse
import base64
import io
import json
import os
import time
import traceback

import gymnasium as gym
import imageio
import numpy as np
from PIL import Image

import robocasa  # noqa: F401  (registers the robocasa/<Task> gym environments)
from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
from robocasa.utils.dataset_registry_utils import get_task_horizon
from robocasa.scripts.agent_eval.robot_tools import EpisodeOver, RobotToolExecutor

DEFAULT_MODEL = "claude-fable-5-2"

CAMERAS = [
    ("video.robot0_agentview_left", "left shoulder camera"),
    ("video.robot0_agentview_right", "right shoulder camera"),
    ("video.robot0_eye_in_hand", "wrist camera"),
]

SYSTEM_PROMPT = """\
You are controlling a mobile manipulator in a simulated kitchen. Your job is to \
complete the task you are given by calling the motion tools.

The robot: a 7-DoF Franka Panda arm with a parallel-jaw gripper (max opening about \
8 cm), mounted on a wheeled omnidirectional base with a height-adjustable torso.

What you observe after every action:
- Three RGB images: a left shoulder camera and a right shoulder camera (both mounted \
on the robot and looking at the workspace in front of it from either side) and a \
wrist camera mounted on the gripper looking along the fingers. A shoulder camera is sometimes \
blocked by a nearby cabinet or appliance; rely on the other views when that happens.
- Proprioception: gripper pose relative to the robot base, finger opening, base \
pose, torso height, and the time used so far.
You get no other information about the scene: no object positions and no depth. \
Judge distances and progress from the images.

How success is judged: the simulator checks the task's success condition after every \
control step, and the episode ends immediately, by itself, the moment the condition \
is met. You never see the condition or its thresholds, but as long as you are still \
being asked to act, the task is NOT yet judged complete, whatever it looks like in \
the images. The checks are strict and geometric: a door or drawer must be opened or \
closed essentially all the way, objects must be clearly inside or on their target, \
motions such as scrubbing or stirring must be large and repeated, and after releasing \
an object the gripper must move well clear of it (30 cm or more). If the task looks \
done but the episode continues, work out which part may be falling short and do it \
more thoroughly.

Coordinate frame: all arm and base motions are expressed in the robot base frame. \
+x is forward (the direction the robot faces), +y is to the robot's left, +z is up. \
The frame moves with the base.

How to work:
- Motions are closed-loop and blocking. Each tool reports what actually happened, \
which can differ from what you asked for when the robot hits something or runs out \
of reach. A move that stops early is useful contact feedback.
- The arm reaches roughly 0.3 to 0.8 m in front of the base. Drive the base to bring \
things into reach, and raise the torso (it starts at its lowest height) to reach higher.
- The episode has a fixed time budget, shown in every observation. Every motion and \
every wait spends it, so prefer purposeful moves over many tiny corrections, but \
slow down for the final approach to a grasp.
- You may call several tools in one turn; they run in order and you see the cameras \
again after the last one.
- There is no tool for declaring success: keep working until the episode ends. It \
ends automatically on success or when time runs out. Call `give_up` only if you \
conclude the task cannot be completed.
"""

TOOLS = [
    {
        "name": "move_arm",
        "description": (
            "Move the gripper by a relative offset in the robot base frame, optionally "
            "rotating it at the same time. Translation is limited to 0.30 m per call and "
            "rotation to 90 degrees per call. Rotations are about the base-frame axes "
            "through the gripper (right-hand rule): rot_z_deg turns the gripper about "
            "the vertical axis, rot_y_deg pitches it, rot_x_deg rolls it about the "
            "forward axis. Returns the displacement actually achieved."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "dx": {"type": "number", "description": "forward (+) / backward (-), meters"},
                "dy": {"type": "number", "description": "left (+) / right (-), meters"},
                "dz": {"type": "number", "description": "up (+) / down (-), meters"},
                "rot_x_deg": {"type": "number", "description": "rotation about the forward axis, degrees (default 0)"},
                "rot_y_deg": {"type": "number", "description": "rotation about the left axis, degrees (default 0)"},
                "rot_z_deg": {"type": "number", "description": "rotation about the up axis, degrees (default 0)"},
            },
            "required": ["dx", "dy", "dz"],
        },
    },
    {
        "name": "set_gripper",
        "description": "Open or close the gripper. Returns the resulting finger opening, which stays above zero when something is held.",
        "input_schema": {
            "type": "object",
            "properties": {
                "state": {"type": "string", "enum": ["open", "closed"]},
            },
            "required": ["state"],
        },
    },
    {
        "name": "move_base",
        "description": (
            "Drive the base: first translate by an offset in the current base frame "
            "(up to 1.5 m per call), then rotate in place (positive is counter-clockwise "
            "seen from above, i.e. turning left). The arm may sway while the base "
            "moves. Returns the motion actually achieved; "
            "the base stops early if it is blocked."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "forward": {"type": "number", "description": "forward (+) / backward (-), meters"},
                "left": {"type": "number", "description": "left (+) / right (-), meters"},
                "rotate_deg": {"type": "number", "description": "turn left (+) / right (-), degrees"},
            },
            "required": ["forward", "left", "rotate_deg"],
        },
    },
    {
        "name": "move_torso",
        "description": "Raise (+) or lower (-) the torso, which lifts the whole arm and the cameras. The torso height ranges from 0.70 m to 1.04 m and starts at 0.70 m, its lowest position, so at the start it can only be raised.",
        "input_schema": {
            "type": "object",
            "properties": {
                "dz": {"type": "number", "description": "height change in meters"},
            },
            "required": ["dz"],
        },
    },
    {
        "name": "wait",
        "description": "Hold still for some time (up to 10 s), for example while water runs or an appliance operates.",
        "input_schema": {
            "type": "object",
            "properties": {
                "seconds": {"type": "number"},
            },
            "required": ["seconds"],
        },
    },
    {
        "name": "give_up",
        "description": (
            "End the episode as a failure. Call this only when you conclude the task cannot be "
            "completed. Never call it because the task looks done: a completed task ends the "
            "episode by itself."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "one or two sentences on what happened"},
            },
            "required": ["summary"],
        },
    },
]


# ---------------------------------------------------------------------- #
# model backends
# ---------------------------------------------------------------------- #
class AnthropicBackend:
    """Claude through the Anthropic SDK (first-party API, Bedrock, or Vertex)."""

    def __init__(self, args):
        import anthropic

        self.anthropic = anthropic
        if args.provider == "anthropic":
            # reads ANTHROPIC_API_KEY (and ANTHROPIC_BASE_URL, if set) from the environment
            self.client = anthropic.Anthropic()
        elif args.provider == "bedrock":
            # reads AWS credentials and AWS_REGION from the environment
            self.client = anthropic.AnthropicBedrock()
        elif args.provider == "vertex":
            self.client = anthropic.AnthropicVertex(
                project_id=os.environ["ANTHROPIC_VERTEX_PROJECT_ID"],
                region=os.environ.get("CLOUD_ML_REGION", "global"),
            )
        self.model = args.model
        self.effort = args.effort
        self.max_tokens = args.max_tokens

    # the conversation is resent in full each turn, so a truncated reply can be dropped
    retry_on_max_tokens = True

    def respond(self, messages):
        """
        Returns (assistant_content, tool_calls, log) where assistant_content is
        appended to the conversation unchanged (thinking blocks must be passed
        back exactly as received).
        """
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            # cache the growing conversation prefix; without this every turn
            # re-bills all earlier images at the full input price
            cache_control={"type": "ephemeral"},
            # return readable reasoning summaries for the transcript
            thinking={"type": "adaptive", "display": "summarized"},
        )
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        # streaming avoids HTTP timeouts on long turns; the SDK retries
        # rate limits and transient errors on its own
        with self.client.messages.stream(**kwargs) as stream:
            response = stream.get_final_message()

        tool_calls, text, thinking = [], [], []
        for block in response.content:
            if block.type == "tool_use":
                tool_calls.append((block.id, block.name, block.input))
            elif block.type == "text":
                text.append(block.text)
            elif block.type == "thinking" and block.thinking:
                thinking.append(block.thinking)
        usage = response.usage
        log = dict(
            model=response.model,
            stop_reason=response.stop_reason,
            text="\n".join(text),
            thinking="\n".join(thinking),
            usage=dict(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_input_tokens=usage.cache_read_input_tokens or 0,
                cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
            ),
        )
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            log["refusal_category"] = getattr(details, "category", None)
        return response.content, tool_calls, log


class OpenAIBackend:
    """An OpenAI model (e.g. gpt-6.3-astra) through the Responses API.

    The conversation is kept on the API side and chained with previous_response_id, so
    each turn sends only the new tool results and images, and the model's reasoning
    items carry over between turns without being handled here.
    """

    EFFORT = {"max": "xhigh"}  # the Responses API has no "max" level

    def __init__(self, args):
        import openai

        # reads OPENAI_API_KEY (and OPENAI_BASE_URL, if set) from the environment
        self.client = openai.OpenAI()
        self.model = args.model
        self.effort = args.effort
        self.max_tokens = args.max_tokens
        self.tools = [
            dict(type="function", name=t["name"], description=t["description"], parameters=t["input_schema"])
            for t in TOOLS
        ]
        self.previous_id = None

    @staticmethod
    def _convert(message):
        """One user message in this harness's block format -> Responses API input items."""
        content = message["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        outputs, parts = [], []
        for block in content:
            if block["type"] == "tool_result":
                text = "\n".join(b["text"] for b in block["content"] if b["type"] == "text")
                outputs.append(dict(type="function_call_output", call_id=block["tool_use_id"], output=text))
            elif block["type"] == "text":
                parts.append(dict(type="input_text", text=block["text"]))
            elif block["type"] == "image":
                src = block["source"]
                parts.append(dict(type="input_image", image_url=f"data:{src['media_type']};base64,{src['data']}"))
        if parts:
            outputs.append(dict(role="user", content=parts))
        return outputs

    def respond(self, messages):
        """Same contract as AnthropicBackend.respond."""
        if len(messages) == 1:
            self.previous_id = None  # first turn of a new episode
        kwargs = dict(
            model=self.model,
            instructions=SYSTEM_PROMPT,
            tools=self.tools,
            input=self._convert(messages[-1]),
            max_output_tokens=self.max_tokens,
            reasoning=dict(effort=self.EFFORT.get(self.effort, self.effort), summary="auto"),
        )
        if self.previous_id is not None:
            kwargs["previous_response_id"] = self.previous_id
        response = self.client.responses.create(**kwargs)
        self.previous_id = response.id

        content, tool_calls, text, thinking, refused = [], [], [], [], False
        for item in response.output:
            if item.type == "function_call":
                try:
                    tool_input = json.loads(item.arguments or "{}")
                except json.JSONDecodeError:
                    tool_input = {}
                tool_calls.append((item.call_id, item.name, tool_input))
                content.append(dict(type="tool_use", id=item.call_id, name=item.name, input=tool_input))
            elif item.type == "message":
                for part in item.content:
                    if part.type == "output_text":
                        text.append(part.text)
                    elif part.type == "refusal":
                        refused = True
                        text.append(part.refusal)
            elif item.type == "reasoning":
                thinking += [s.text for s in (item.summary or [])]
        if text:
            content.insert(0, dict(type="text", text="\n".join(text)))

        if refused:
            stop_reason = "refusal"
        elif response.status == "incomplete":
            reason = getattr(response.incomplete_details, "reason", None)
            stop_reason = "max_tokens" if reason == "max_output_tokens" else f"incomplete:{reason}"
        else:
            stop_reason = "tool_use" if tool_calls else "end_turn"
        usage = response.usage
        cached = getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0
        log = dict(
            model=response.model,
            stop_reason=stop_reason,
            text="\n".join(text),
            thinking="\n".join(thinking),
            usage=dict(
                input_tokens=usage.input_tokens - cached,
                output_tokens=usage.output_tokens,
                cache_read_input_tokens=cached,
                cache_creation_input_tokens=0,
            ),
        )
        return content, tool_calls, log


class ScriptedBackend:
    """No API calls: replays a fixed tool sequence to exercise the whole pipeline."""

    SCRIPT = [
        [("move_arm", dict(dx=0.10, dy=0.0, dz=-0.05))],
        [("set_gripper", dict(state="closed")), ("set_gripper", dict(state="open"))],
        [("move_arm", dict(dx=0.0, dy=0.05, dz=0.0, rot_z_deg=30))],
        [("move_base", dict(forward=-0.3, left=0.0, rotate_deg=0))],
        [("move_base", dict(forward=0.0, left=0.3, rotate_deg=0))],
        [("move_base", dict(forward=0.0, left=0.0, rotate_deg=-90))],
        [("move_base", dict(forward=0.2, left=-0.2, rotate_deg=45))],
        [("move_torso", dict(dz=0.15))],
        [("move_arm", dict(dx=0.6, dy=0.0, dz=0.0))],  # likely to hit something
        [("wait", dict(seconds=1.0))],
        [("give_up", dict(summary="scripted dry run"))],
    ]

    def __init__(self, args):
        self.model = "scripted-dry-run"
        self.turn = 0

    def respond(self, messages):
        calls = self.SCRIPT[min(self.turn, len(self.SCRIPT) - 1)]
        self.turn += 1
        content, tool_calls = [], []
        for i, (name, tool_input) in enumerate(calls):
            tool_id = f"dryrun_{self.turn}_{i}"
            content.append(dict(type="tool_use", id=tool_id, name=name, input=tool_input))
            tool_calls.append((tool_id, name, tool_input))
        log = dict(model=self.model, stop_reason="tool_use", text="", thinking="", usage={})
        return content, tool_calls, log


# ---------------------------------------------------------------------- #
# helpers
# ---------------------------------------------------------------------- #
def encode_image(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=90)
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


class CorruptFrameError(RuntimeError):
    """A camera image came back from the simulator as noise instead of a rendering."""


# Mean absolute horizontal pixel difference per camera. Real renders scored 2 to 8 over
# about 3,000 frames; frames from the intermittent renderer failure (pure noise, seen in
# 2 of the first 18 live episodes) scored 19 to 65. An all-black image scores 0.
CORRUPT_FRAME_SCORE = 12.0
# The same failure can also return an all-black image. Real camera images had a pixel
# standard deviation of 11 or more; black frames had about 1.
FLAT_FRAME_STD = 3.0
CORRUPT_FRAME_RETRIES = 2
MAX_TOKENS_RETRIES = 2


def frame_noise_score(img):
    gray = np.asarray(img, dtype=np.float32).mean(axis=2)
    return float(np.abs(np.diff(gray, axis=1)).mean())


def frame_is_flat(img):
    # the rendering failure gives a black image (mean about 1); a camera that is merely
    # blocked by a plain surface is not black and must not trigger a rebuild
    gray = np.asarray(img, dtype=np.float32).mean(axis=2)
    return float(gray.std()) < FLAT_FRAME_STD and float(gray.mean()) < 10.0


def observation_blocks(obs, executor, frame_dir=None, turn=0):
    """Camera images + proprioception as message content blocks."""
    for key, label in CAMERAS:
        score = frame_noise_score(obs[key])
        if score > CORRUPT_FRAME_SCORE:
            raise CorruptFrameError(
                f"{label} image is corrupt at turn {turn} (noise score {score:.0f}); "
                "the model would be acting blind"
            )
        if frame_is_flat(obs[key]):
            raise CorruptFrameError(
                f"{label} image is blank at turn {turn}; the model would be acting blind"
            )
    blocks = [{"type": "text", "text": "Current observation.\n" + executor.proprio_text()}]
    for key, label in CAMERAS:
        blocks.append({"type": "text", "text": f"{label}:"})
        blocks.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": encode_image(obs[key]),
                },
            }
        )
    if frame_dir is not None:
        frame = np.concatenate([obs[key] for key, _ in CAMERAS], axis=1)
        Image.fromarray(frame).save(os.path.join(frame_dir, f"turn_{turn:03d}.jpg"))
    return blocks


def run_tool(executor, name, tool_input):
    """Validate the model's arguments and run one primitive. Returns result text."""

    def num(key, default=None):
        value = tool_input.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"'{key}' must be a number, got {value!r}")
        if not np.isfinite(value):
            raise ValueError(f"'{key}' must be finite")
        return float(value)

    if not isinstance(tool_input, dict):
        raise ValueError("tool input must be a JSON object")
    if name == "move_arm":
        return executor.move_arm(
            num("dx"), num("dy"), num("dz"),
            num("rot_x_deg", 0.0), num("rot_y_deg", 0.0), num("rot_z_deg", 0.0),
        )
    if name == "set_gripper":
        state = tool_input.get("state")
        if state not in ("open", "closed"):
            raise ValueError("'state' must be 'open' or 'closed'")
        return executor.set_gripper(closed=(state == "closed"))
    if name == "move_base":
        return executor.move_base(num("forward"), num("left"), num("rotate_deg"))
    if name == "move_torso":
        return executor.move_torso(num("dz"))
    if name == "wait":
        return executor.wait(num("seconds"))
    raise ValueError(f"unknown tool '{name}'")


class VideoRecorder:
    def __init__(self, path, skip):
        self.writer = imageio.get_writer(path, fps=max(1, round(20 / skip)))
        self.skip = skip
        self.count = 0

    def __call__(self, obs):
        if self.count % self.skip == 0:
            self.writer.append_data(
                np.concatenate([obs[key] for key, _ in CAMERAS], axis=1)
            )
        self.count += 1

    def close(self):
        self.writer.close()


# ---------------------------------------------------------------------- #
# one episode
# ---------------------------------------------------------------------- #
def run_episode(env, backend, task, seed, out_dir, args):
    os.makedirs(out_dir, exist_ok=True)
    frame_dir = os.path.join(out_dir, "frames")
    os.makedirs(frame_dir, exist_ok=True)
    for name in os.listdir(frame_dir):  # frames left by an earlier, aborted attempt
        os.remove(os.path.join(frame_dir, name))
    if os.path.exists(os.path.join(out_dir, "error.txt")):
        os.remove(os.path.join(out_dir, "error.txt"))
    recorder = None
    if not args.no_video:
        recorder = VideoRecorder(os.path.join(out_dir, "video.mp4"), args.video_skip)

    max_env_steps = int(round(get_task_horizon(task) * args.horizon_scale))
    executor = RobotToolExecutor(env, max_env_steps, frame_hook=recorder)
    obs = executor.reset(seed=seed)
    instruction = obs["annotation.human.task_description"]
    print(f"[{task} seed={seed}] instruction: {instruction} | budget: {max_env_steps} steps")

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": f"Task: {instruction}"}]
            + observation_blocks(obs, executor, frame_dir, turn=0),
        }
    ]
    usage_total = dict(
        input_tokens=0, output_tokens=0,
        cache_read_input_tokens=0, cache_creation_input_tokens=0,
    )
    end_reason, finish_call, turn, no_tool_turns, max_tokens_turns = None, None, 0, 0, 0
    start = time.time()
    transcript = open(os.path.join(out_dir, "transcript.jsonl"), "w")

    try:
        while end_reason is None:
            if turn >= args.max_turns:
                end_reason = "max_turns"
                break
            turn += 1
            content, tool_calls, log = backend.respond(messages)
            messages.append({"role": "assistant", "content": content})
            for key in usage_total:
                usage_total[key] += log["usage"].get(key, 0)

            record = dict(turn=turn, env_steps_before=executor.steps, **log, tool_calls=[])
            if log["stop_reason"] == "refusal":
                end_reason = "model_refusal"
            elif log["stop_reason"] == "max_tokens":
                # the model spent its whole output budget thinking and never acted
                max_tokens_turns += 1
                if max_tokens_turns > MAX_TOKENS_RETRIES or not getattr(backend, "retry_on_max_tokens", False):
                    end_reason = "model_max_tokens"
                else:
                    # drop the truncated reply and ask again with a nudge
                    messages.pop()
                    prior = messages[-1]["content"]
                    if isinstance(prior, str):
                        prior = [{"type": "text", "text": prior}]
                    messages[-1]["content"] = list(prior) + [
                        {
                            "type": "text",
                            "text": "Your previous reply ran out of output budget before calling a tool. Decide quickly and act.",
                        }
                    ]
            elif not tool_calls:
                # the model answered in text only; ask once more, then give up
                no_tool_turns += 1
                if no_tool_turns >= 2:
                    end_reason = "model_stopped_calling_tools"
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Continue by calling a motion tool, or call give_up if the task cannot be completed.",
                        }
                    )
            else:
                results = []
                for tool_id, name, tool_input in tool_calls:
                    result = dict(type="tool_result", tool_use_id=tool_id)
                    if end_reason is not None:
                        text = "not executed: the episode has ended"
                    elif name == "give_up":
                        finish_call = tool_input if isinstance(tool_input, dict) else {}
                        end_reason = "model_gave_up"
                        text = "episode ended"
                    else:
                        try:
                            text = run_tool(executor, name, tool_input)
                        except ValueError as e:
                            text = f"invalid tool call: {e}"
                            result["is_error"] = True
                        except EpisodeOver as e:
                            end_reason = e.reason
                            text = "the episode has ended"
                    result["content"] = [{"type": "text", "text": text}]
                    results.append(result)
                    record["tool_calls"].append(dict(name=name, input=tool_input, result=text))
                    print(f"  turn {turn:3d} step {executor.steps:5d}  {name}({json.dumps(tool_input)}) -> {text}")
                if end_reason is None:
                    # all tool results first, then one fresh look at the scene
                    results += observation_blocks(executor.obs, executor, frame_dir, turn)
                    messages.append({"role": "user", "content": results})
            record["env_steps_after"] = executor.steps
            transcript.write(json.dumps(record) + "\n")
            transcript.flush()
    finally:
        transcript.close()
        if recorder is not None:
            recorder.close()

    result = dict(
        task=task,
        seed=seed,
        instruction=instruction,
        success=bool(executor.success),
        end_reason=end_reason,
        model_summary=(finish_call or {}).get("summary"),
        env_steps=executor.steps,
        max_env_steps=max_env_steps,
        model_turns=turn,
        usage=usage_total,
        wall_time_s=round(time.time() - start, 1),
        model=backend.model,
        effort=getattr(backend, "effort", None),
        split=args.split,
        image_size=args.image_size,
    )
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(
        f"[{task} seed={seed}] success={result['success']} end={end_reason} "
        f"steps={executor.steps} turns={turn} usage={usage_total}"
    )
    return result


# ---------------------------------------------------------------------- #
# main
# ---------------------------------------------------------------------- #
def summarize(out_root):
    results = []
    for dirpath, _, filenames in os.walk(out_root):
        if "result.json" in filenames:
            with open(os.path.join(dirpath, "result.json")) as f:
                results.append(json.load(f))
    per_task = {}
    for r in results:
        t = per_task.setdefault(r["task"], dict(successes=0, episodes=0))
        t["episodes"] += 1
        t["successes"] += int(r["success"])
    usage = {}
    for r in results:
        for k, v in r["usage"].items():
            usage[k] = usage.get(k, 0) + v
    summary = dict(
        episodes=len(results),
        successes=sum(int(r["success"]) for r in results),
        success_rate=(sum(int(r["success"]) for r in results) / len(results)) if results else None,
        per_task=dict(sorted(per_task.items())),
        usage=usage,
    )
    # written through a temp file so parallel shards never leave a half-written summary
    tmp = os.path.join(out_root, f"summary.json.tmp{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(summary, f, indent=2)
    os.replace(tmp, os.path.join(out_root, "summary.json"))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", nargs="+", default=None, help="task names, e.g. OpenCabinet CloseFridge")
    parser.add_argument("--task-set", default=None, help="a key of TASK_SET_REGISTRY, e.g. target50, atomic_seen")
    parser.add_argument("--episodes", type=int, default=1, help="episodes per task")
    parser.add_argument(
        "--shard", default=None, metavar="I/N",
        help="run only every Nth task starting at the Ith (0-based), e.g. 0/8; for running N processes in parallel on one --out-dir",
    )
    parser.add_argument("--seed", type=int, default=0, help="episode i uses seed + i")
    parser.add_argument("--split", default="pretrain", choices=["pretrain", "target", "all"], help="kitchen scene / object split")
    parser.add_argument("--out-dir", default="agent_eval_results")
    parser.add_argument("--image-size", type=int, default=512, help="camera resolution sent to the model")
    parser.add_argument("--horizon-scale", type=float, default=1.0, help="episode step budget = task horizon x this")
    parser.add_argument("--max-turns", type=int, default=150, help="cap on model turns per episode")
    parser.add_argument("--video-skip", type=int, default=2, help="record every Nth control step")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="rerun episodes that already have a result.json")
    # model
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider", default="anthropic", choices=["anthropic", "bedrock", "vertex", "openai"])
    parser.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--max-tokens", type=int, default=32000, help="max output tokens per model turn")
    parser.add_argument("--dry-run", action="store_true", help="no API calls: run a fixed tool script through the simulator")
    args = parser.parse_args()

    if args.tasks:
        tasks = args.tasks
    elif args.task_set:
        tasks = TASK_SET_REGISTRY[args.task_set]
    else:
        parser.error("pass --tasks or --task-set")
    config_name = "config.json"
    if args.shard:
        try:
            shard_i, shard_n = (int(x) for x in args.shard.split("/"))
            assert 0 <= shard_i < shard_n
        except (ValueError, AssertionError):
            parser.error("--shard must look like I/N with 0 <= I < N")
        tasks = list(tasks)[shard_i::shard_n]
        config_name = f"config_shard{shard_i}of{shard_n}.json"
        print(f"shard {args.shard}: {len(tasks)} tasks: {' '.join(tasks)}")

    if args.dry_run:
        backend = ScriptedBackend(args)
    elif args.provider == "openai":
        backend = OpenAIBackend(args)
    else:
        backend = AnthropicBackend(args)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, config_name), "w") as f:
        json.dump(dict(vars(args), system_prompt=SYSTEM_PROMPT, tools=TOOLS), f, indent=2)

    for task in tasks:
        pending = []
        for i in range(args.episodes):
            seed = args.seed + i
            out_dir = os.path.join(args.out_dir, task, f"seed_{seed}")
            if os.path.exists(os.path.join(out_dir, "result.json")) and not args.overwrite:
                print(f"[{task} seed={seed}] already done, skipping")
            else:
                pending.append((seed, out_dir))
        if not pending:
            continue
        def make_env():
            return gym.make(
                f"robocasa/{task}",
                split=args.split,
                camera_widths=args.image_size,
                camera_heights=args.image_size,
            )

        env = make_env()
        try:
            for seed, out_dir in pending:
                for attempt in range(1 + CORRUPT_FRAME_RETRIES):
                    if args.dry_run:
                        backend = ScriptedBackend(args)
                    try:
                        run_episode(env, backend, task, seed, out_dir, args)
                        break
                    except CorruptFrameError as e:
                        # the renderer of this simulator instance is broken: rebuild
                        # it and start the episode again from scratch
                        print(f"[{task} seed={seed}] {e}; rebuilding the simulator (attempt {attempt + 1})")
                        env.close()
                        env = make_env()
                        if attempt < CORRUPT_FRAME_RETRIES:
                            continue
                        with open(os.path.join(out_dir, "error.txt"), "w") as f:
                            f.write(traceback.format_exc())
                        print(f"[{task} seed={seed}] ERROR, see {out_dir}/error.txt")
                    except Exception:
                        # an API or simulator failure is not a policy failure: record
                        # it separately so the episode can be rerun, and keep going
                        os.makedirs(out_dir, exist_ok=True)
                        with open(os.path.join(out_dir, "error.txt"), "w") as f:
                            f.write(traceback.format_exc())
                        print(f"[{task} seed={seed}] ERROR, see {out_dir}/error.txt")
                        traceback.print_exc()
                        break
        finally:
            env.close()

    summary = summarize(args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
