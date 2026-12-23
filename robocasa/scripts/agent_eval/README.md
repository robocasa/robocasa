# Agent evaluation: a general model as the policy

Runs a vision-language model (default: Claude Fable 5.2, `claude-fable-5-2`) directly as
the robot policy on RoboCasa tasks. There is no learned low-level policy: the model looks
at the cameras and calls motion tools.

## Setup

On top of a working RoboCasa install (assets downloaded):

```
pip install anthropic
export ANTHROPIC_API_KEY=...        # or ANTHROPIC_BASE_URL + key for a gateway
export MUJOCO_GL=egl                # headless rendering
```

The SDK needs `typing_extensions>=4.14`, which `pip install anthropic` upgrades for you. If
the SDK lives in a separate environment or an older `typing_extensions` is found first,
importing it fails with `TypeError: ... unexpected keyword argument 'extra_items'`; fix it
with `pip install -U "typing_extensions>=4.14"`.

## Run

```
# 1. check sim + tools + video with no API calls (about a minute)
python -m robocasa.scripts.agent_eval.run_agent_eval --tasks OpenCabinet --dry-run

# 2. one real episode
python -m robocasa.scripts.agent_eval.run_agent_eval --tasks OpenCabinet

# 3. the multi-task benchmark: 50 target tasks, N episodes each
python -m robocasa.scripts.agent_eval.run_agent_eval --task-set target50 --episodes 5 --out-dir results/fable52
```

Rerunning the same command resumes: episodes with a `result.json` are skipped. Episodes
that crashed (API or simulator error) leave an `error.txt` and no `result.json`, so they
are retried on the next run and never counted as policy failures.

To parallelize, launch N processes with the same arguments plus `--shard 0/N` ... `--shard N-1/N`.
Each process takes every Nth task, and all of them can share one `--out-dir`:

```
for i in $(seq 0 9); do
  python -m robocasa.scripts.agent_eval.run_agent_eval --task-set target50 --episodes 30 \
    --out-dir results/fable52 --shard $i/10 > shard$i.log 2>&1 &
done; wait
```

Sharding is by task, so N above the number of tasks adds nothing. The harness does not throttle
itself, so pick N to fit the API key's rate limits.

Useful flags: `--split {pretrain,target,all}` (default `pretrain`, the split the
leaderboard evaluates in), `--seed`, `--effort {low,medium,high,xhigh,max}` (default
`high`), `--image-size` (default 512), `--horizon-scale`, `--max-turns`, `--model`,
`--provider {anthropic,bedrock,vertex,openai}`.

For Bedrock use `--provider bedrock --model global.anthropic.claude-fable-5-2` (AWS
credentials and `AWS_REGION` from the environment). For Vertex use `--provider vertex`
with `ANTHROPIC_VERTEX_PROJECT_ID` set and `pip install "anthropic[vertex]"`.

For an OpenAI model use `--provider openai --model gpt-6.3-astra` with `pip install openai`
and `OPENAI_API_KEY` set. This backend uses the Responses API and keeps the conversation on
the API side (`previous_response_id`), so stored responses must be enabled for the key. It
has been run against the live API on four atomic episodes, including three processes in
parallel with `--shard`. `--effort max` is sent as `xhigh`.

## Outputs

```
<out-dir>/config.json                    arguments, system prompt, tool definitions
<out-dir>/summary.json                   success counts per task, total token usage
<out-dir>/<Task>/seed_<s>/result.json    success, end reason, steps, turns, token usage
<out-dir>/<Task>/seed_<s>/transcript.jsonl   per turn: reasoning summary, text, tool calls, results
<out-dir>/<Task>/seed_<s>/video.mp4      left | right | wrist cameras for the whole episode
<out-dir>/<Task>/seed_<s>/frames/        the images the model saw at each turn
```

`end_reason` is one of `success`, `step_budget_exhausted`, `model_gave_up`, `max_turns`,
`model_refusal`, `model_max_tokens`, `model_stopped_calling_tools`.

## What the model gets

- Observations: the three standard policy cameras (`robot0_agentview_left`,
  `robot0_agentview_right`, `robot0_eye_in_hand`) and the standard proprioceptive state
  (end effector pose relative to the base, gripper opening, base pose), plus the step
  budget used so far.
- No simulator state, no depth, no object poses, and no success condition or thresholds.
  Success is checked by the environment every control step and ends the episode, as in
  the standard eval. The model is told this protocol: an episode that is still running
  has not been judged successful, so it should keep working rather than stop when the
  task looks done. That is the same implicit signal a learned policy gets by acting
  until success or timeout. (Without it the model stops early: it does what the
  instruction says, e.g. "briefly scrub", and misses hidden thresholds such as a 10 cm
  sweep or a door 90% open.)
- Tools (`robot_tools.py`): `move_arm`, `set_gripper`, `move_base`, `move_torso`, `wait`,
  `give_up`. Each motion tool is a closed-loop controller on proprioception that sends the
  standard 12-dim actions at 20 Hz and stops early if it stalls, so the result text tells
  the model when it hit something.
- Budget: the task horizon from the dataset registry, in control steps (`--horizon-scale`
  to change it). Model thinking time does not count; only simulated time does.

## Things to know

- Cost: nothing in the harness limits spending in dollars; only `--max-turns` and the
  step budget bound an episode. Measured on `claude-fable-5-2` at `--effort high`: about
  $1 to $3 per episode on OpenCabinet and ScrubCuttingBoard (16 to 18 turns). Cost grows faster than the
  turn count because the conversation is resent every turn, so long-horizon tasks cost
  several times more. Set a spend limit on the API key's workspace before a sweep, and
  estimate from `summary.json` after a few episodes.
- One model request per turn; the whole conversation (all earlier images) is resent each
  turn and prompt-cached, so input cost is dominated by cache reads. `summary.json` and
  each `result.json` report token usage; check one episode before launching a sweep.
- The harness is append-only (nothing is ever removed from the conversation). Keep it that
  way: Fable 5.2 rejects requests whose earlier turns were edited.
- No refusal fallback model is configured, on purpose, so every result comes from the
  model named in `result.json`. A refusal ends the episode with `end_reason:
  model_refusal`.
- Model choice, effort, image size, the system prompt, and the tool set all affect the
  score. Fix them (they are saved in `config.json`) before comparing numbers.
