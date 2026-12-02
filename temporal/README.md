# Temporal integration

Runs the research pipeline as Temporal workflows, so a run survives a crashed
worker and can be steered while it runs. It wraps `pipeline.py`, `agents.py`,
`state.py` and `harness.py` (in `src/`) as they are: nothing outside this folder changes.

```
ResearchWorkflow (one per run, id = run id)          = pipeline.run_research
  plan_activity                    planner, a fresh session per attempt
  round n:
    TaskWorkflow per task (child, id = <run id>-<agent>, e.g. -r2-checker-1)
      task_segment  x k            up to N turns each, all in the same session
    review_activity                planner review, a fresh session per attempt
  synthesize_activity              synthesizer, a fresh session per attempt
  save_state_activity              state.json, after every step, as in pipeline.py
```

The research state lives in the workflow and changes only through `state.py`'s
functions, exactly as in `pipeline.py`. Temporal replays those after a crash,
which is why `state.py` has no I/O, clock or randomness.

## Run it

```bash
temporal server start-dev                               # terminal 1 (brew install temporal)
uv run --with temporalio python temporal/worker.py      # terminal 2, one or more
uv run --with temporalio python temporal/cli.py start "your question" -n 3 --max-rounds 2
```

`start` prints the run id. Output lands in `runs/<run-id>/` as with `src/main.py`.
The Temporal UI at http://localhost:8233 shows every workflow, activity, retry
and heartbeat. Then:

```bash
uv run --with temporalio python temporal/cli.py status   <run-id>
uv run --with temporalio python temporal/cli.py redirect <run-id> r1-researcher-2 "Focus on 2025 data"
uv run --with temporalio python temporal/cli.py stop     <run-id> r2-checker-1
uv run --with temporalio python temporal/cli.py result   <run-id>
```

`status` lists the round, every task, and for running ones their segments,
turns, cost and checkpoints. Agent names come from there.

Options of `start`: `-n` and `--max-rounds` as in `main.py`, `--segment-turns`
(default 15) and `--budget-usd` per task (default 5). Worker settings:
`CLAUDE_MODEL`, `CLAUDE_CHECKER_MODEL`, `MAX_AGENTS` (agents at once per worker,
default 4), `SESSION_STORE_DIR`, `TEMPORAL_ADDRESS`.

## Design

**Why segments.** A researcher can run 50 turns. As one activity, a crash at
turn 40 would retry from turn 0. So each researcher or checker is a child
workflow that runs it in segments of N turns, each an activity that resumes the
same session. Between segments, the workflow decides: continue, follow a new
instruction, or wrap up. The agent's own turn limit from `agents.py` (researcher
50, checker 20) is spread over the segments; once it's used, or the task's
budget is, or a `stop` signal arrives, the next segment sends `harness.py`'s
wrap-up prompt with 3 turns, as `run_agent` does.

**Retries resume, they don't restart.** A segment checks the session store
first: if the session exists, it resumes (whatever the attempt number), else it
starts with the task's brief. Finished tool calls are kept; a call cut off by
the crash gets an "interrupted" result and is redone. Planner, review and
synthesizer are short or tool-free, so a retry starts them over in a new session
(`#attempt-N` in the session name), since reusing a session id without resume
fails with "already in use".

**Sessions live in a store** (`session_store.py`, a folder per run), so any
worker that can read it can resume any agent. Swap `FileSessionStore` for a
Postgres or S3 adapter for several machines. Saving to the store is best-effort
in the SDK; `GuardedStore` counts failed saves and fails the segment if any, so
a retry runs rather than a later resume finding a gap.

**Heartbeats** every 10 s carry the agent's latest event. After 2 minutes
without one, Temporal retries the segment on another worker. That has to be
longer than a killed worker's orphaned Claude Code process lives (30 s to
over 40 s in the tests here), so the old and new attempt don't write to one
session at once.

**Checkpoints.** Each segment returns the last message after which no tool call
is still waiting for its result. Fork a session there with
`resume_session_at=<it>, fork_session=True`; forking at a message in the middle
of a tool call gives the branch "Tool result missing". Nothing forks yet.

## Two private names from harness.py

`task_segment` calls `harness._run_once` and catches `harness._OutOfTurns`,
instead of `run_agent`. Since your change, `run_agent` wraps up by itself at
`max_turns`, which is right for a plain run but would end every segment after
its first N turns. If you'd rather keep those private, a keyword on `run_agent`
such as `wrap_up: bool = True` (and raising on max turns when it's False) is
all the activity needs. `_WRAP_UP` and `WRAP_UP_TURNS` are reused for the wrap-up
segment. `_task_prompt` and `_task_result` copy the brief and the result
handling of `agents.run_task`, since `run_task` runs the agent in one go;
keep them in step if you change those.

## Tested

`test_fake.py` (seconds, no model calls; needs the dev server) runs the
workflows with fake activities. All 12 checks pass: two segments per researcher,
a failed task is recorded and the run goes on, dropped subtopics are kept, the
review's follow-ups become a round-2 checker and, where the planner picks one, a researcher, a redirect reaches the checker's
next segment, the second review stops the run, state is saved 5 times; and for
agents that never finish on their own, a `stop` signal, a budget and the turn
limit each lead to one 3-turn wrap-up segment.

Live, with Haiku (`CLAUDE_MODEL` and `CLAUDE_CHECKER_MODEL` set to
`claude-haiku-5-5`), run `20261202-005013-f4bb87f1` (since deleted):

- The worker was killed (SIGKILL) while the round-1 researcher was mid-segment,
  and restarted 40 s later. The retry resumed the same session and finished.
- A redirect sent to a round-2 checker arrived as its next segment's prompt.
  A `stop` sent to the other checker had nothing to do: it finished in that
  same segment.
- The review, round 2 and the synthesizer ran; the report is in `report/`.

Seen in that run: the Haiku checker kept leaving `claims` out of its structured
reply, so every segment ended in "returned no structured output". Each retry
resumes the same stuck session, so 3 attempts did the same thing; the task was
then marked failed and the run went on, as designed. A retry that forks from the
last checkpoint, or makes that error non-retryable, would waste less.

## Changing the code while runs are in flight

Temporal replays a workflow's code to rebuild its state, so a change to
`state.py` (or to `pipeline.py`-like logic in `workflows.py`) can make a running
workflow decide differently on replay, such as starting another follow-up,
and fail with a non-determinism error. Finish or cancel running runs before
deploying such a change, or guard it with `workflow.patched("name")`. Changes to
`agents.py` and `harness.py` are safe: they run in activities, whose results
are recorded. Last checked against your code of 2026-12-02 01:08 PST (duplicate questions
and assumptions, tool-call counts, the planner picking researcher or checker per
follow-up): nothing in this folder needed to change, both test files pass, and
a live Haiku run finished.

## Not done yet

- The state goes into the history at every save and child start; fine for a few
  rounds, but a large state belongs in a file or blob store, passed by path.
- `FileSessionStore` is one machine's folder; files the agents write in
  `runs/` also need shared storage for workers on several machines.
- A retried segment re-sends its prompt (a redirect, or "continue"). That's
  harmless for these prompts, but worth knowing.
- No fork from a checkpoint in the CLI, and no run-wide budget (only per task).
