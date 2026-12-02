# Tests: crashes, restores and injected faults

Nothing here changes the code under test. Both scripts use Haiku by default to
keep them cheap (a full run of each costs cents); set `CLAUDE_MODEL` to try another.
They clean up their runs afterwards (`fault_test.py --keep` to keep them).

```bash
uv run python tests/restore_test.py          # crash, resume, store, fork  (~2 min)
uv run python tests/fault_test.py            # every fault scenario        (~2 min)
uv run python tests/fault_test.py outage cut # just some
```

| File | What it is |
|---|---|
| `restore_test.py` | SIGKILLs a researcher mid tool call, then resumes it from a new process |
| `fault_test.py` | Breaks the API, the session store, the transcript or the pipeline, one at a time |
| `fault_proxy.py` | Local proxy in front of the Claude API that answers 429/500/529 or cuts the stream on cue. Agents reach it through `ANTHROPIC_BASE_URL`. |
| `file_store.py` | A `SessionStore` that writes to a folder: a stand-in for Postgres or S3 |

## What they found (2026-12-02, Haiku)

**Crash and restore** (`restore_test.py`, all pass)

- **Resume on the same machine** continues the same session. Finished tool
  calls and their results are kept and not redone. Calls cut off by the crash
  get a "[Tool call interrupted ...]" result, and the agent redoes them.
- **Resume on a "new machine"** (local transcripts moved away) works from
  `file_store.py`. The store had every entry saved before the crash. After that
  resume the session lives only in the store, since the SDK rebuilds it in a
  temp folder each time.
- **Fork from a checkpoint** (`resume_session_at=<message uuid>` +
  `fork_session=True`) gives a new session and leaves the original unchanged.
  Pick a message after which no tool call is still waiting for its result,
  or the branch sees "Tool result missing". `run_agent` doesn't expose fork.

**Handled** (`fault_test.py`, PASS)

- 529 overloaded, 429 rate limited, and a reply stream cut halfway: Claude Code
  retries them itself and the agent finishes. Nothing to add.
- The API stays down: `run_agent` raises `ResultError` once Claude Code's retries
  run out. Resuming the session after the API is back keeps earlier work.
- `max_turns` reached: `run_agent` now resumes the agent for 3 more turns to
  wrap up, and returns that reply. Resuming afterwards with a bigger limit
  continues the same session. (Re-checked 2026-12-02 after your harness change.)
- A half-written last line in the transcript (crash mid-write) is skipped.
- The store can't be read on resume: fails loudly, it doesn't start fresh.
- Pipeline (the round-based one, with stub agents): one failed task is marked
  failed and the others are used; all round-1 researchers failing stops the
  run; a cancelled task cancels the run; subtopics over the limit are kept as
  dropped and listed as not covered; a synthesizer failure fails the run but
  `state.json` is saved, so `src/main.py --resynthesize` can redo the report.

**Not handled yet** (`fault_test.py`, NOTE)

- **Failed saves to the store are invisible.** With the store unreachable, the
  run "succeeds" (24 failed saves, 1 of 32 entries stored). A resume on another
  machine then fails with "No conversation found". `run_agent` ignores
  `MirrorErrorMessage`; it should fail the attempt.
- **Resuming a session that was never created raises** ("No conversation
  found"), e.g. after a crash before the first save. A retry has to choose:
  resume if the session exists, start fresh if not.
- **Two resumes of one session at the same time** both run and split its
  history into two branches. A later resume can carry on only one of the two.
  Temporal's single activity per session avoids this; without it, use a lock.
- **A crashed run can't be continued** by `pipeline.py`: it doesn't skip
  finished tasks and resume the cut-off ones. `temporal/` does (see its README).
- Binary tool outputs (such as PDFs `WebFetch` saves under
  `~/.claude/projects/.../tool-results/`) aren't copied to the store. Their
  text summary is in the transcript, so a resume elsewhere loses only the file.
