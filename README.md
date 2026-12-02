# Multi-agent research on the Claude Agent SDK

A barebone recipe: a few kinds of agent, a few hundred lines of Python, no
framework. Research runs in rounds: the first explores, the next ones follow up
on what it found, and a shared research state records what is known.

```
question ─► planner ─► researchers ─► review ─┬─► stop ─► synthesizer ─► report
                       (parallel)       ▲      │
                                        │      ▼
                        checkers / researchers ◄── follow-ups   (up to 3 rounds)
```

Each box is its own Claude Agent SDK agent with its own instructions, tools,
limits and session. Plain Python decides what runs when and applies every
change to the state, so the control flow is easy to read, test, and hand to
Temporal.

## Run it

Needs [uv](https://docs.astral.sh/uv/). The SDK brings its own Claude Code CLI.

```bash
uv sync
# Python for the agents' own code (data science and ML libraries, ~500 MB):
uv venv .agent-env --python 3.12 && uv pip install -p .agent-env -r agent-env.txt
```

Sign in once with `claude` in a terminal, or `export ANTHROPIC_API_KEY=...`. A
run with an API key is billed to it; a run on a Claude login uses that plan's
limits. Then:

```bash
uv run python src/main.py "Why do long-running AI agents need durable execution?" -n 5
```

- `-n` is the most researchers or checkers per round (1–9, default 5). The
  planner decides how many the question actually needs and says why.
- `--max-rounds` is the most rounds of research (1–3, default 3). The planner
  stops earlier when the answer is well supported; 1 is a single pass.

Tool calls print as they happen. Output lands in `runs/<run-id>/`. Run ids start
with the start time (Pacific), so runs sort by time: `20261202-004605-d466ee6e`.

```
state.json            the research state (see below), saved after every step
run.json              how it was run: arguments, command, each agent's model, limits,
                      tools and instructions, sandbox, packages and versions
                      (one entry per main.py call, --resynthesize included)
round-1/plan.json     the planner's scope, assumptions, subtopics and reason
round-1/researcher-1/ finding.md (its notes) and any data, charts, scripts
round-1/review.json   the planner's review: updates, follow-ups, continue/stop
round-2/checker-1/    a follow-up's notes and files ... and so on per round
report/               report.html  the full report: overview bullets first,
                                   then one section per theme, each opening
                                   with key points; one self-contained file
                                   with charts, opens offline
                      report.md    the overview bullets on their own
                      plus the charts and scripts the synthesizer made
```

The run folder is every agent's working folder: each can read all of it, and
is told to write only in its own subfolder. Set `CLAUDE_MODEL` to change the
model (default `claude-opus-5-5`) and `CLAUDE_CHECKER_MODEL` for checkers
(default `claude-sonnet-5-5`).

To redo only the report of a run (e.g. after the synthesizer failed, or after
changing its instructions), keeping the research:

```bash
uv run python src/main.py --resynthesize <run-id>
```

It starts a fresh synthesizer session on the saved findings (a resumed session
tends to copy its old report rather than follow new instructions). The previous
report is moved to `report.prev/` first. Runs from before the question was saved
in `plan.json` need it passed: `--resynthesize <run-id> "the question"`.

## How the rounds work

**The state** (`state.py`, saved as `state.json`) is what the project knows:

- **claims**, each a self-contained sentence with its source URLs, the task
  that found it, whether the answer depends on it (key) and a status:
  single-source, multi-source, corroborated, contested, refuted or duplicate;
- **questions** researchers couldn't settle: open, assigned, answered, dropped;
- **assumptions** the answer rests on: open, tested-ok, rejected, stated;
- **tasks**, every agent run with its verdicts, and a log per round.

Code owns it. Agents only return proposals as structured output, and code
validates them (ids exist, statuses fit, limits hold) before applying them.
Every rejected proposal is printed and kept in the round's log.

**The loop.**

1. Round 1: the planner sets the scope and assumptions and splits the question
   into subtopics; researchers explore them in parallel and return notes,
   claims, open questions and assumptions.
2. Review: the planner, with no tools, reads the whole state and returns status
   updates (key, duplicate, contested, corroborated, answered...), follow-ups
   and continue or stop.
3. Next round: each follow-up names the ids it targets, and the planner picks
   its agent. A checker (cheaper model, 20 turns) suits settling or confirming
   specific points; a researcher (strongest model, 50 turns) suits open-ended
   or heavy work, such as a gap, a new angle, or a conflict that needs deep
   digging or data analysis. Both return a verdict per target: confirmed,
   refuted or unclear, with sources. Code applies verdicts at once (confirmed:
   corroborated or answered; refuted: refuted or rejected). If the planner's
   choice is invalid, narrow kinds go to checkers and fill-gap to researchers.
4. Repeat 2-3. The run stops at the first of: the planner says stop; the round
   limit; a round that changed no key claim, question or assumption; or no
   follow-up worth running (unknown targets and repeats of earlier follow-ups
   are refused).
5. The synthesizer writes the report from the state and every note: confidence
   per finding, both sides of contested points, assumptions, and how it was
   researched. Code adds a "Not covered or still open" section listing failed
   or dropped tasks and open questions.

## Files

The code is in `src/`. Next to it: `temporal/` (the same pipeline as Temporal
workflows), `tests/` (crash, restore and fault tests) and `runs/`.

| File | What it holds | Becomes, with Temporal |
|---|---|---|
| `pipeline.py` | The round loop: parallel fan-out, failures, when to stop. No SDK, files or clock. | the workflow |
| `state.py` | The research state and the rules that change it. Standard library only, deterministic. | workflow state and code |
| `agents.py` | The agents (planner, researcher, checker, review, synthesizer): prompts, schemas, inputs and outputs | activities |
| `harness.py` | `run_agent()`: runs one agent. The only file that touches the SDK. | shared by the activities |
| `main.py` | Command line | the client |

## How it behaves

- **Tools.** Every agent gets Claude Code's file, code and web tools
  (`harness.ALL_TOOLS`: `Read`, `Write`, `Edit`, `NotebookEdit`, `Glob`, `Grep`,
  `Bash`, `WebSearch`, `WebFetch`). Pass `tools=[...]` to an `Agent` to give it
  fewer. Not included: `Task` (subagents) and tools that act outside one run.
- **Containment.** All of it is enforced by Claude Code, not asked of the model:
  - File tools can read and write only the run's folder, shared by all agents.
  - `Bash` always runs in the OS sandbox (macOS/Linux). It can write only that
    folder, can't read other folders under `/Users` (so not your home or other
    runs) except `.agent-env`, read only, and has no network. So `pip install`
    and `curl` fail.
  - `python` in Bash is `.agent-env`, with the libraries in `agent-env.txt`
    (numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib, seaborn,
    sympy, openpyxl, tqdm). To add one, list it there and rerun the
    `uv pip install` line; agents can't install packages themselves. Plots are
    saved as files, and caches go in `runs/<run-id>/.cache/`.
  - `WebFetch` and `WebSearch` still reach the open web. A page with hidden
    instructions could steer an agent, but only within the run's folder,
    which includes the other agents' files.
  - Your Claude Code settings, MCP servers and skills are ignored, and text in
    prompts can't trigger `@file` or `/command` expansion.
- **Failures.** One failed agent doesn't sink the run: its task is marked
  failed, the review sees it, and the report lists it as not covered. If every
  round-1 researcher fails, the run fails. An agent that reaches its turn limit
  gets 3 more turns to give its final reply from what it has, instead of
  losing its work. No retries yet (that's Temporal's job later).
- **Cost.** Turn limits: planner 10, researcher 50, checker 20, review 4,
  synthesizer 60. A run uses at most `--max-rounds` × `-n` researchers and
  checkers. `Task.cost_usd` in the state holds the SDK's estimate per task;
  nothing enforces a total.

## Extending it

Three seams are left open on purpose. None of them is built yet.

**1. Session store (Postgres, S3, Redis).** Set `Run.session_store` to a
`SessionStore` adapter; `run_agent` already passes it through and flushes
eagerly. Session ids are derived from `(run id, agent name)`, so any process can
compute them: `run.session_id("researcher-2")`. To continue an agent, call
`run_agent(agent, prompt, run, resume=True)`. Two rules:

- Starting a session id that already exists fails ("already in use"). A retry
  must pass `resume=True` if the first attempt got as far as creating it.
- The agents' cwd (`run.dir`) is part of the storage key.
  Keep it the same path on every machine that may resume the session.

Also watch for `MirrorErrorMessage` in `run_agent`'s message loop: saving to the
store is best-effort, so treat that message as a failed attempt.

**2. Temporal.** `pipeline.run_research` becomes the workflow, and `plan`,
`run_task`, `review`, `save_state` and `synthesize` become activities. The
state is already workflow-ready: `state.py` imports only the standard library,
takes no time or randomness, and its dataclasses pass through Temporal's
default converter. This was checked by running the round loop as a real
Temporal workflow (fake agents as activities, local dev server): the result
was identical to the plain-Python run. `Run.on_event` is where the
heartbeat goes. Each researcher can be its own child workflow. Design first:
how much of one agent loop sits in an activity (a `max_turns` segment, then
resume), since a whole loop in one activity restarts on a crash without step 1.

**3. Custom tools, such as `save_checkpoint`.** Build one with `@tool` and
`create_sdk_mcp_server`, and pass it in `Agent.mcp_servers`. It is auto-allowed.
