"""Fault injection: break things around one agent and see what survives.

    uv run python tests/fault_test.py            # every scenario
    uv run python tests/fault_test.py outage cut # just these
    uv run python tests/fault_test.py --keep     # keep the runs' files

Nothing in the code under test is changed. Faults come from outside:
- API faults: a local proxy (fault_proxy.py) sits in front of the Claude API,
  and the agents' Claude Code process is pointed at it with ANTHROPIC_BASE_URL.
- Store faults: session stores that fail on purpose.
- Session faults: transcripts edited on disk between runs.
- Pipeline faults: the agents in pipeline.py replaced by stubs (no API calls).

Each scenario prints PASS / FAIL, or NOTE for behaviour worth knowing that the
code doesn't handle yet. Uses CLAUDE_MODEL (default here: claude-haiku-5-5).
"""

import asyncio
import json
import os
import shutil
import sys
import time
import traceback
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "src"), str(HERE)]
os.environ.setdefault("CLAUDE_MODEL", "claude-haiku-5-5")

from claude_agent_sdk import ProcessError  # noqa: E402

import harness  # noqa: E402
import pipeline  # noqa: E402
from agents import load_state  # noqa: E402
from fault_proxy import FaultProxy  # noqa: E402
from file_store import FileSessionStore  # noqa: E402
from harness import Agent, Run, run_agent  # noqa: E402
from restore_test import summarize_rows, transcript  # noqa: E402
from state import NewClaim, PlanResult, Review, TaskResult, gaps  # noqa: E402

STORE_DIR = HERE / ".store"
RESUME = "You were interrupted. Continue where you stopped without redoing finished work, then give your final answer."

# A small task that needs a few tool calls and a few model requests.
RESEARCHER = Agent(
    "researcher-1",
    "Use web search to answer. Do at least two separate searches, one after the "
    "other, before answering. Reply in three short bullet points with source URLs.",
    tools=["WebSearch"],
    max_turns=12,
    effort="low",
)
TASK = "What is Firecracker (the microVM) and who created it?"
TINY = Agent("tiny", "Answer in one word.", tools=[], max_turns=2, effort="low")

proxy = FaultProxy()
results: list[tuple[str, str, str]] = []


def check(scenario: str, ok: bool | None, what: str, detail: str = "") -> None:
    status = {True: "PASS", False: "FAIL", None: "NOTE"}[ok]
    results.append((status, scenario, what))
    print(f"  {status}  {what}" + (f"  ({detail})" if detail else ""))


def new_run(name: str, **kw) -> Run:
    return Run(f"fault-{name}-{uuid.uuid4().hex[:6]}", **kw)


def rows(run: Run, agent: Agent) -> list[dict]:
    path = transcript(run.id, run.session_id(agent.name))
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def err(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e).splitlines()[0][:110]}"


# ---------------- API faults (through the proxy) ----------------------------

async def overloaded():
    """Two 529 'overloaded' answers, then normal service."""
    proxy.set(["529", "529"], default="ok")
    r = await run_agent(TINY, "Capital of France?", new_run("overloaded"))
    check("overloaded", "Paris" in r.text, "Claude Code retries 529s by itself", f"requests: {proxy.log}")


async def rate_limited():
    """One 429 'rate limited' answer with retry-after: 1, then normal service."""
    proxy.set(["429"], default="ok")
    r = await run_agent(TINY, "Capital of Italy?", new_run("ratelimit"))
    check("ratelimit", "Rome" in r.text, "a 429 with retry-after is retried", f"requests: {proxy.log}")


async def cut():
    """The reply stream is dropped halfway on the 2nd model request."""
    proxy.set(["ok", "cut"], default="ok")
    run = new_run("cut")
    try:
        r = await run_agent(RESEARCHER, TASK, run)
        check("cut", bool(r.text), "a stream cut mid-reply is retried and the agent finishes",
              f"requests: {proxy.log}")
    except Exception as e:
        check("cut", False, "a stream cut mid-reply is retried", f"{err(e)}; requests: {proxy.log}")


async def outage():
    """API goes down after 2 model requests; retries run out; resume after it's back."""
    os.environ["CLAUDE_CODE_MAX_RETRIES"] = "1"  # fail fast instead of ~10 backoffs
    proxy.set(["ok", "ok"], default="500")
    run = new_run("outage")
    try:
        await run_agent(RESEARCHER, TASK, run)
        check("outage", False, "run_agent raises when the API stays down", "it finished")
        return
    except Exception as e:
        check("outage", True, "run_agent raises when the API stays down", err(e))
    finally:
        os.environ.pop("CLAUDE_CODE_MAX_RETRIES", None)
    before = summarize_rows(rows(run, RESEARCHER))
    proxy.set([], default="ok")
    r = await run_agent(RESEARCHER, RESUME, run, resume=True)
    after = summarize_rows(rows(run, RESEARCHER))
    kept = after["rows"][: before["entries"]] == before["rows"]
    check("outage", bool(r.text) and kept, "resume after the outage keeps earlier work and finishes",
          f"{before['tool_calls']} tool calls before, {after['tool_calls']} after")


async def turn_limit():
    """Agent hits max_turns; run_agent asks it to wrap up; a resume can carry on."""
    proxy.set([], default="ok")
    run = new_run("turns")
    short = Agent(**{**RESEARCHER.__dict__, "max_turns": 1})
    r = await run_agent(short, TASK, run)
    prompts = [x["message"]["content"] for x in rows(run, RESEARCHER)
               if x.get("type") == "user" and isinstance(x["message"]["content"], str)]
    if not any(p.startswith(harness._WRAP_UP[:30]) for p in prompts):
        check("turns", None, "max_turns=1 was enough to finish; limit not hit")
        return
    check("turns", bool(r.text), "hitting max_turns: run_agent asks for a wrap-up and returns its reply",
          f"{len(r.text)} chars")
    before = summarize_rows(rows(run, RESEARCHER))
    r = await run_agent(RESEARCHER, "Continue and finish.", run, resume=True)
    after = summarize_rows(rows(run, RESEARCHER))
    check("turns", bool(r.text) and after["rows"][: before["entries"]] == before["rows"],
          "resume with a bigger max_turns continues the same session",
          f"{before['tool_calls']} tool calls before, {after['tool_calls']} after")


# ---------------- Session store faults --------------------------------------

class FlakyStore(FileSessionStore):
    """Accepts the first `ok_appends` saves, then every save raises."""

    def __init__(self, root, ok_appends: int):
        super().__init__(root)
        self.left = ok_appends
        self.failed = 0

    async def append(self, key, entries):
        if self.left <= 0:
            self.failed += 1
            raise ConnectionError("injected: store unreachable")
        self.left -= 1
        await super().append(key, entries)


class BrokenLoadStore(FileSessionStore):
    async def load(self, key):
        raise ConnectionError("injected: store unreachable on load")


def move_local_transcripts(run: Run) -> None:
    """Simulate a fresh machine: this run's local session files are gone."""
    folder = transcript(run.id, run.session_id("x")).parent
    if folder.exists():
        shutil.move(folder, folder.with_name(folder.name + ".moved"))


async def store_save_fails():
    """The store accepts one save, then is unreachable for the rest of the run."""
    proxy.set([], default="ok")
    store = FlakyStore(STORE_DIR, ok_appends=1)
    run = new_run("storesave", session_store=store)
    r = await run_agent(RESEARCHER, TASK, run)
    local = summarize_rows(rows(run, RESEARCHER))
    key = {"project_key": transcript(run.id, "x").parent.name, "session_id": run.session_id(RESEARCHER.name)}
    stored = await FileSessionStore(STORE_DIR).load(key) or []
    check("storesave", None if store.failed else False,
          "run_agent reports success even though saves to the store failed",
          f"finished={bool(r.text)}, {store.failed} failed saves, local {local['entries']} entries vs store {len(stored)}")
    move_local_transcripts(run)
    try:
        r2 = await run_agent(RESEARCHER, "What did you find? One line.", run, resume=True)
        check("storesave", None, "resume on a new machine silently runs on the partial history",
              f"answer: {r2.text[:100]!r}")
    except Exception as e:
        check("storesave", None, "resume on a new machine fails on the partial history", err(e))


async def store_load_fails():
    """New machine, and the store can't be read when resuming."""
    proxy.set([], default="ok")
    run = new_run("storeload", session_store=FileSessionStore(STORE_DIR))
    await run_agent(TINY, "Capital of Spain?", run)
    move_local_transcripts(run)
    run.session_store = BrokenLoadStore(STORE_DIR)
    try:
        await run_agent(TINY, "And of Portugal?", run, resume=True)
        check("storeload", False, "resume fails loudly when the store can't be read", "it ran anyway")
    except Exception as e:
        check("storeload", True, "resume fails loudly when the store can't be read", err(e))


# ---------------- Session faults --------------------------------------------

async def truncated_transcript():
    """Crash mid-write: the last transcript line is half a JSON object."""
    proxy.set([], default="ok")
    run = new_run("truncated")
    await run_agent(TINY, "Remember the codeword OTTER. Reply ok.", run)
    path = transcript(run.id, run.session_id(TINY.name))
    with path.open("a") as f:
        f.write('{"type":"assistant","message":{"role":"assistant","content":[{"type":"te')
    try:
        r = await run_agent(TINY, "What was the codeword?", run, resume=True)
        check("truncated", "OTTER" in r.text.upper(), "resume skips a half-written last line", f"answer: {r.text!r}")
    except Exception as e:
        check("truncated", False, "resume skips a half-written last line", err(e))


async def resume_missing():
    """resume=True for a session that was never created (crash before the first save)."""
    proxy.set([], default="ok")
    try:
        r = await run_agent(TINY, "Capital of Japan?", new_run("missing"), resume=True)
        check("missing", None, "resume of a never-created session starts fresh", f"answer: {r.text!r}")
    except Exception as e:
        check("missing", None, "resume of a never-created session raises; a retry must start fresh instead", err(e))


async def concurrent_resume():
    """Two workers resume the same session at once (e.g. a duplicated retry)."""
    proxy.set([], default="ok")
    run = new_run("concurrent")
    await run_agent(TINY, "Remember the codeword HERON. Reply ok.", run)
    a, b = await asyncio.gather(
        run_agent(TINY, "What was the codeword?", run, resume=True),
        run_agent(TINY, "How many letters are in the codeword?", run, resume=True),
        return_exceptions=True,
    )
    outcome = [err(x) if isinstance(x, BaseException) else f"ok: {x.text!r}" for x in (a, b)]
    parents = [r.get("parentUuid") for r in rows(run, TINY) if r.get("type") in ("user", "assistant")]
    forked = len(parents) != len(set(parents))
    check("concurrent", None if forked else True,
          "two resumes of one session at once both run and split its history in two"
          if forked else "two resumes of one session at once keep one line of history",
          "; ".join(outcome) + ("; a later resume can carry on only one of the two" if forked else ""))


# ---------------- Pipeline faults (stubbed agents, no API) ------------------

async def pipeline_faults():
    """pipeline.run_research with stub agents that fail on purpose."""
    names = ("plan", "run_task", "review", "save_state", "synthesize")
    real = {n: getattr(pipeline, n) for n in names}
    seen = {}

    async def plan(q, n, run):
        return PlanResult("scope", [], [f"topic {i}" for i in range(1, n + 1)], ["extra topic"], "")

    def tasks_failing(bad: set[int], exc=RuntimeError("injected researcher failure")):
        async def run_task(q, scope, task, context, run):
            i = int(task.agent.rsplit("-", 1)[1])
            await asyncio.sleep(0.01 * i)
            if i in bad:
                raise exc
            return TaskResult(task.id, f"{task.folder}/finding.md",
                              claims=[NewClaim(f"fact {i}", [f"https://s{i}.org"], "key")])
        return run_task

    async def review(view, last, run):
        return Review([], [], "stop", "enough")

    async def synthesize(state, run):
        seen["state"] = state
        return "report"

    async def boom(*a, **kw):
        raise RuntimeError("injected")

    run = Run(f"fault-pipeline-{uuid.uuid4().hex[:6]}")
    try:
        pipeline.plan, pipeline.review, pipeline.synthesize = plan, review, synthesize

        pipeline.run_task = tasks_failing({2})
        out = await pipeline.run_research("q", 3, 3, run)
        st = {t.brief: t for t in seen["state"].tasks}
        check("pipeline", out == "report" and st["topic 2"].status == "failed"
              and st["topic 1"].status == st["topic 3"].status == "done",
              "one researcher fails: the others are used and the task is marked failed")
        check("pipeline", st["extra topic"].status == "dropped"
              and any("extra topic" in g for g in gaps(seen["state"])),
              "subtopics over the limit are kept as dropped and listed as not covered")

        pipeline.run_task = tasks_failing({1, 2, 3})
        try:
            await pipeline.run_research("q", 3, 3, run)
            check("pipeline", False, "all researchers fail: the run fails")
        except RuntimeError as e:
            check("pipeline", True, "all researchers fail: the run fails", err(e))

        pipeline.run_task = tasks_failing({2}, asyncio.CancelledError())
        try:
            await pipeline.run_research("q", 3, 3, run)
            check("pipeline", False, "a cancelled researcher cancels the run")
        except asyncio.CancelledError:
            check("pipeline", True, "a cancelled researcher cancels the run (not reported as a failed task)")

        pipeline.run_task = tasks_failing(set())
        pipeline.plan = boom
        try:
            await pipeline.run_research("q", 3, 3, run)
        except RuntimeError:
            check("pipeline", True, "a planner failure stops the run before any researcher starts")

        pipeline.plan, pipeline.synthesize = plan, boom
        (run.dir / "state.json").unlink(missing_ok=True)
        try:
            await pipeline.run_research("q", 3, 3, run)
        except RuntimeError:
            saved = load_state(run).stop_reason
            check("pipeline", bool(saved),
                  "a synthesizer failure fails the run, but state.json is saved, so "
                  "src/main.py --resynthesize can redo the report without the research")
    finally:
        for n, f in real.items():
            setattr(pipeline, n, f)


# ---------------------------------------------------------------------------

SCENARIOS = {
    "pipeline": pipeline_faults,
    "overloaded": overloaded,
    "ratelimit": rate_limited,
    "cut": cut,
    "outage": outage,
    "turns": turn_limit,
    "storesave": store_save_fails,
    "storeload": store_load_fails,
    "truncated": truncated_transcript,
    "missing": resume_missing,
    "concurrent": concurrent_resume,
}


def cleanup() -> None:
    home = Path.home() / ".claude" / "projects"
    for p in [*harness.RUNS_DIR.glob("fault-*"), *home.glob("*-runs-fault-*"),
              *Path("/private/tmp").glob("claude-*/*-runs-fault-*"), STORE_DIR]:
        shutil.rmtree(p, ignore_errors=True)


async def main(names: list[str]) -> None:
    proxy.start()
    os.environ["ANTHROPIC_BASE_URL"] = proxy.url  # inherited by every agent process
    print(f"model: {os.environ['CLAUDE_MODEL']}   API via fault proxy at {proxy.url}")
    for name in names:
        print(f"\n== {name}: {(SCENARIOS[name].__doc__ or '').strip().splitlines()[0] if SCENARIOS[name].__doc__ else ''}")
        proxy.log.clear()
        t = time.time()
        try:
            await SCENARIOS[name]()
        except Exception as e:
            check(name, False, "scenario crashed", err(e))
            traceback.print_exc(limit=3)
        print(f"  ({time.time() - t:.0f}s)")
    proxy.stop()
    print("\n" + "\n".join(f"{s:4}  {n:10}  {w}" for s, n, w in results))
    fails = sum(s == "FAIL" for s, _, _ in results)
    print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'} ({sum(s == 'NOTE' for s, _, _ in results)} notes)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    try:
        asyncio.run(main(args or list(SCENARIOS)))
    finally:
        if "--keep" not in sys.argv:
            cleanup()
