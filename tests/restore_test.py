"""Does an agent's session survive a crash? No Temporal involved.

    uv run python tests/restore_test.py [crash | store | fork | all]

crash  Start a researcher, SIGKILL it (and its Claude Code process) while a tool
       call is in flight, then resume the same session id to the end.
store  Same, but the resume runs as if on a fresh machine: the local transcript
       folder is moved away and the session is rebuilt from a FileSessionStore.
fork   Branch the finished `crash` session at the point where it was killed,
       and ask the branch a question. The original must stay untouched.

Uses CLAUDE_MODEL (default here: claude-haiku-5-5, to keep it cheap).
Each step runs in its own process, like a worker that crashes and a new one
that picks up the work.
"""

import asyncio
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("CLAUDE_MODEL", "claude-haiku-5-5")

KILL_AFTER_TOOL_CALLS = 4
STORE_DIR = ROOT / "tests" / ".store"
QUESTION = "How do sandboxed coding agents isolate code they run?"
SUBTOPIC = "Compare gVisor, Firecracker and plain containers for running untrusted agent code."
RESUME_PROMPT = (
    "Your previous process crashed partway through this task. Continue from where "
    "you stopped. Don't repeat searches or fetches you already did; use their "
    "results above. Then reply with your final notes."
)


# ---------- child process: run (or resume) one researcher -----------------
async def child(run_id: str, mode: str, use_store: bool, extra: str) -> None:
    import harness
    from agents import RESEARCHER
    from file_store import FileSessionStore
    from harness import Agent, Run, run_agent

    def emit(agent, event):
        print(json.dumps({"agent": agent, "event": event}), flush=True)

    run = Run(run_id, on_event=emit, session_store=FileSessionStore(STORE_DIR) if use_store else None)
    agent = Agent("researcher-1", RESEARCHER, max_turns=30)
    prompt = f"Overall question: {QUESTION}\n\nYour subtopic: {SUBTOPIC}"

    if mode == "start":
        result = await run_agent(agent, prompt, run)
    elif mode == "resume":
        result = await run_agent(agent, RESUME_PROMPT, run, resume=True)
    elif mode == "fork":
        # Not in harness yet: branch at a message. Patch the two options in.
        from dataclasses import replace

        real_query = harness.query

        def forking_query(*, prompt, options):
            return real_query(
                prompt=prompt,
                options=replace(options, resume_session_at=extra, fork_session=True),
            )

        harness.query = forking_query
        result = await run_agent(
            agent, "Stop researching. Just list the URLs you have opened so far, one per line.",
            run, resume=True,
        )
    print(json.dumps({"done": True, "session_id": result.session_id, "text": result.text,
                      "cost": result.cost_usd}), flush=True)


# ---------- parent: orchestrate crashes and inspect transcripts ------------
def spawn(run_id, mode, use_store=False, extra="", kill_after=None):
    """Run a child; SIGKILL its whole process group after N tool calls."""
    cmd = [sys.executable, __file__, "_child", run_id, mode, str(int(use_store)), extra]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         start_new_session=True, cwd=ROOT)
    tools, final = 0, None
    for line in p.stdout:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "event" in msg:
            print(f"    [{mode}] {msg['event'][:90]}")
            if not msg["event"].startswith("done"):
                tools += 1
            if kill_after and tools >= kill_after:
                time.sleep(1.0)  # let the tool start, so it dies mid-call
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                print(f"    [{mode}] *** SIGKILL after {tools} tool calls ***")
                return {"killed": True}
        if msg.get("done"):
            final = msg
    p.wait()
    if final is None:
        err = p.stderr.read().strip().splitlines()
        return {"error": (err[-1] if err else f"exit {p.returncode}")}
    return final


def transcript(run_id: str, session_id: str) -> Path:
    from harness import RUNS_DIR
    from claude_agent_sdk._internal.sessions import project_key_for_directory as pk

    return Path.home() / ".claude" / "projects" / pk(RUNS_DIR / run_id) / f"{session_id}.jsonl"


def summarize(path: Path) -> dict:
    """Tool calls, unanswered tool calls, and what was searched/fetched."""
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    return summarize_rows(rows)


def summarize_rows(rows: list[dict]) -> dict:
    uses, results, targets = {}, set(), []
    safe_point = None  # last message with no tool call still waiting on a result
    pending: set[str] = set()
    for d in rows:
        if d.get("type") not in ("user", "assistant"):
            continue  # other entry types (api-request, ...) repeat content
        content = (d.get("message") or {}).get("content")
        if not isinstance(content, list):
            if not pending:
                safe_point = d["uuid"]
            continue
        for b in content:
            if b.get("type") == "tool_use":
                uses[b["id"]] = b["name"]
                pending.add(b["id"])
                inp = b.get("input", {})
                targets.append(f"{b['name']}:{inp.get('query') or inp.get('url') or inp.get('command') or inp.get('file_path')}")
            elif b.get("type") == "tool_result":
                results.add(b["tool_use_id"])
                pending.discard(b["tool_use_id"])
        if not pending:
            safe_point = d["uuid"]
    return {"entries": len(rows), "tool_calls": len(uses), "safe_point": safe_point,
            "unanswered": [uses[i] for i in uses if i not in results], "targets": targets,
            "rows": rows}


def report(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{(' - ' + detail) if detail else ''}")
    return ok


def test_crash() -> tuple[bool, str]:
    from harness import Run

    run_id = f"restore-crash-{uuid.uuid4().hex[:6]}"
    sid = Run(run_id).session_id("researcher-1")
    print(f"\n== crash: {run_id}")
    spawn(run_id, "start", kill_after=KILL_AFTER_TOOL_CALLS)
    before = summarize(transcript(run_id, sid))
    print(f"  after kill: {before['tool_calls']} tool calls saved, unanswered: {before['unanswered']}")
    # Checkpoint = the last complete step saved before the crash. Forking at a
    # tool call whose result never arrived gives the branch "Tool result missing".
    last_uuid = before["safe_point"]

    again = spawn(run_id, "start")  # a naive retry, without resume
    ok = report("naive retry is refused", "error" in again, again.get("error", "it ran")[:100])

    final = spawn(run_id, "resume")
    after = summarize(transcript(run_id, sid))
    ok &= report("resume finishes", bool(final.get("done")), final.get("error", ""))
    ok &= report("same session id", final.get("session_id") == sid)
    ok &= report("earlier tool calls kept", after["rows"][: before["entries"]] == before["rows"],
                 f"{before['tool_calls']} before, {after['tool_calls']} total")
    new = after["targets"][len(before["targets"]):]
    repeats = [t for t in new if t in before["targets"]]
    report("no repeated searches/fetches (informational)", not repeats, f"repeated: {repeats}" if repeats else "")
    print(f"  notes: {len(final.get('text',''))} chars, cost ${final.get('cost', 0):.3f}")
    return ok, run_id, sid, last_uuid


def test_store() -> bool:
    from file_store import FileSessionStore
    from harness import Run

    run_id = f"restore-store-{uuid.uuid4().hex[:6]}"
    sid = Run(run_id).session_id("researcher-1")
    print(f"\n== store: {run_id}")
    spawn(run_id, "start", use_store=True, kill_after=KILL_AFTER_TOOL_CALLS)
    local = transcript(run_id, sid)
    local_rows = summarize(local)["rows"]
    from claude_agent_sdk._internal.sessions import project_key_for_directory as pk
    from harness import RUNS_DIR

    stored = asyncio.run(FileSessionStore(STORE_DIR).load({"project_key": pk(RUNS_DIR / run_id), "session_id": sid})) or []
    missing = {d.get("uuid") for d in local_rows if d.get("uuid")} - {d.get("uuid") for d in stored}
    ok = report("store has every saved entry at the crash", not missing,
                f"local {len(local_rows)}, store {len(stored)}, missing {len(missing)}")

    # Fresh machine: no local transcript, no tool-results folder.
    gone = local.parent.with_name(local.parent.name + ".moved")
    shutil.move(local.parent, gone)
    final = spawn(run_id, "resume", use_store=True)
    ok &= report("resume from store finishes", bool(final.get("done")), final.get("error", ""))
    ok &= report("same session id", final.get("session_id") == sid)
    # The resumed process wrote to a temp folder, so the store is the record now.
    key = {"project_key": pk(RUNS_DIR / run_id), "session_id": sid}
    after = asyncio.run(FileSessionStore(STORE_DIR).load(key)) or []
    ok &= report("store holds pre-crash history + the rest", after[: len(stored)] == stored
                 and len(after) > len(stored), f"{len(stored)} -> {len(after)} entries")
    ok &= report("no new local transcript (store-only)", not local.exists())
    print(f"  notes: {len(final.get('text',''))} chars, cost ${final.get('cost', 0):.3f}")
    return ok


def test_fork(run_id: str, sid: str, at_uuid: str) -> bool:
    print(f"\n== fork: {run_id} at {at_uuid[:8]}")
    path = transcript(run_id, sid)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    final = spawn(run_id, "fork", extra=at_uuid)
    ok = report("fork finishes", bool(final.get("done")), final.get("error", ""))
    # run_agent reports its computed id, not the fork's, so look on disk.
    forks = [p for p in path.parent.glob("*.jsonl") if p != path]
    ok &= report("fork got a new session file", len(forks) == 1, f"{[p.stem[:8] for p in forks]}")
    ok &= report("original untouched", hashlib.sha256(path.read_bytes()).hexdigest() == digest)
    print(f"  fork answer:\n    " + final.get("text", "").replace("\n", "\n    ")[:800])
    return ok


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    print(f"model: {os.environ['CLAUDE_MODEL']}")
    results = []
    if which in ("crash", "fork", "all"):
        ok, run_id, sid, last = test_crash()
        results.append(ok)
        if which in ("fork", "all"):
            results.append(test_fork(run_id, sid, last))
    if which in ("store", "all"):
        results.append(test_store())
    print("\nALL PASS" if all(results) else "\nSOME FAILED")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_child":
        asyncio.run(child(sys.argv[2], sys.argv[3], sys.argv[4] == "1", sys.argv[5]))
    else:
        main()
