"""The workflows with fake agents: checks the round loop, segments, failures and
signals on a real Temporal server, in seconds and without model calls.

    temporal server start-dev            # in another terminal
    uv run --with temporalio python temporal/test_fake.py

Fakes stand in for the five activities (same names). Two researchers in round
1, each takes two segments; the second fails. The review asks for one checker,
which gets a redirect while it runs, and one researcher (the planner's pick). The second review stops. Then three
agents that never finish on their own run as TaskWorkflows directly: one gets a
stop signal, one runs out of budget, one out of turns. Each must wrap up.
"""

import asyncio
import os
import uuid

from temporalio import activity
from temporalio.client import Client
from temporalio.exceptions import ApplicationError
from temporalio.worker import Worker

from shared import PlanInput, PlanResult, Review, ReviewInput, Segment, SegmentInput, StateInput
from state import FollowUp, NewClaim, TaskResult, Verdict
from workflows import ResearchWorkflow, TaskWorkflow
from harness import _WRAP_UP, WRAP_UP_TURNS
from shared import RunInput, TaskInput
from state import Task

QUEUE = f"test-fake-{uuid.uuid4().hex[:6]}"
seen: dict[str, list] = {"segments": [], "saves": 0}


@activity.defn(name="plan_activity")
async def plan(inp: PlanInput) -> PlanResult:
    return PlanResult("scope", ["years are calendar years"], ["sub a", "sub b"], ["sub c"], "two")


@activity.defn(name="task_segment")
async def segment(inp: SegmentInput) -> Segment:
    t = inp.task
    seen["segments"].append((t.agent, inp.segment, inp.prompt, inp.max_turns))
    if t.brief == "never finishes":  # only a wrap-up ends it
        await asyncio.sleep(0.3)
        done = inp.prompt == _WRAP_UP
        res = TaskResult(t.id, f"{t.folder}/finding.md") if done else None
        return Segment(done, res, 0.01, f"ckpt-{inp.segment}", "sid")
    if t.brief == "sub b" and inp.segment == 1:
        raise ApplicationError("fake researcher crashed", non_retryable=True)
    if t.role == "checker" and inp.segment == 0:
        await asyncio.sleep(2)  # time for the test to send a redirect
    if inp.segment == 0:
        return Segment(False, None, 0.01, f"ckpt-{t.agent}-0", "sid")
    result = TaskResult(
        t.id,
        f"{t.folder}/finding.md",
        claims=[NewClaim(f"claim from {t.agent}", ["https://a.com/x"], "key")],
        verdicts=[Verdict(x, "confirmed", "two sources agree", ["https://b.org"]) for x in t.targets],
        cost_usd=0.02,
    )
    return Segment(True, result, 0.02, f"ckpt-{t.agent}-{inp.segment}", "sid")


@activity.defn(name="review_activity")
async def review(inp: ReviewInput) -> Review:
    if inp.view["round"] == 1:
        return Review([], [
            FollowUp("corroborate", ["C1"], "check C1", "it is key"),
            FollowUp("test-assumption", ["A1"], "test A1 with data", "the answer rests on it", agent="researcher"),
        ], "continue", "C1 is single-source; A1 untested")
    return Review([], [], "stop", "well supported")


@activity.defn(name="save_state_activity")
async def save(inp: StateInput) -> None:
    seen["saves"] += 1


@activity.defn(name="synthesize_activity")
async def synthesize(inp: StateInput) -> str:
    st = inp.state
    return f"{len(st.claims)} claims; " + ", ".join(f"{t.id}={t.status}" for t in st.tasks) + f"; {st.stop_reason}"


async def main() -> None:
    client = await Client.connect(os.environ.get("TEMPORAL_ADDRESS", "localhost:7233"))
    run_id = f"fake-{uuid.uuid4().hex[:8]}"
    async with Worker(
        client,
        task_queue=QUEUE,
        workflows=[ResearchWorkflow, TaskWorkflow],
        activities=[plan, segment, review, save, synthesize],
    ):
        handle = await client.start_workflow(
            ResearchWorkflow.run,
            RunInput(run_id, "q?", max_per_round=2, max_rounds=3, segment_turns=8),
            id=run_id,
            task_queue=QUEUE,
        )
        # Redirect the round-2 checker while its first segment runs.
        checker = client.get_workflow_handle(f"{run_id}-r2-checker-1")
        for _ in range(100):
            try:
                await checker.signal(TaskWorkflow.redirect, "look at filings too")
                break
            except Exception:
                await asyncio.sleep(0.1)
        report = await handle.result()

        async def endless(name: str, signal_stop: bool = False, **kw) -> list:
            task = Task("T1", 1, "explore", "researcher", name, f"x/{name}", "never finishes")
            args = dict(max_turns=50, segment_turns=8, budget_usd=100.0) | kw
            h = await client.start_workflow(
                TaskWorkflow.run, TaskInput(run_id, "q?", "", task, [], **args),
                id=f"{run_id}-{name}", task_queue=QUEUE,
            )
            if signal_stop:
                await asyncio.sleep(1)
                await h.signal(TaskWorkflow.stop)
            await h.result()
            return [s[1:] for s in seen["segments"] if s[0] == name]

        stopped = await endless("stopped", signal_stop=True)
        broke = await endless("broke", budget_usd=0.025)
        tired = await endless("tired", max_turns=20)

    print("report:", report)
    for s in seen["segments"]:
        print("segment:", s)
    checks = {
        "researcher 1 took 2 segments, 8 turns each": [
            s[1:] for s in seen["segments"] if s[0] == "r1-researcher-1"
        ] == [(0, None, 8), (1, None, 8)],
        "researcher 2's failure is recorded, the run goes on": "T2=failed" in report,
        "the dropped subtopic is listed": "T3=dropped" in report,
        "the checker ran in round 2 and confirmed C1": "T4=done" in report,
        "the redirect reached the checker's next segment": (
            "r2-checker-1", 1, "look at filings too", 8) in seen["segments"],
        "the planner can send a follow-up to a researcher (50 turns)": "T5=done" in report and [
            s[3] for s in seen["segments"] if s[0] == "r2-researcher-1"] == [8, 8],
        "checker segments cap at its 20 turns": all(
            s[3] <= 20 for s in seen["segments"] if s[0].startswith("r2-checker")),
        "the second review stopped it": "the planner stopped: well supported" in report,
        "state saved after plan, each round and each review": seen["saves"] == 5,
        "stop: the next segment is a wrap-up of 3 turns, then it ends": (
            stopped[-1][1:] == (_WRAP_UP, WRAP_UP_TURNS)
            and all(p is None for _, p, _ in stopped[:-1]) and len(stopped) < 10),
        "budget: 3 segments of $0.01 pass $0.025, then a wrap-up": [
            (p == _WRAP_UP) for _, p, _ in broke] == [False, False, False, True],
        "turns: 8 + 8 + 4 of 20, then a wrap-up": [t for _, _, t in tired] == [8, 8, 4, WRAP_UP_TURNS],
    }
    for name, ok in checks.items():
        print("PASS" if ok else "FAIL", name)
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    asyncio.run(main())
