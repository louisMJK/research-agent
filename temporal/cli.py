"""Start and steer research runs.

    uv run --with temporalio python temporal/cli.py start "question" [-n 5] [--max-rounds 3]
    ... status   <run-id>                  round, tasks, and each running agent's segments
    ... redirect <run-id> <agent> "text"   new instruction for an agent, at its next segment
    ... stop     <run-id> <agent>          the agent gives its final reply now
    ... result   <run-id>                  wait for the report's overview

<agent> is a task's agent name from status, such as r1-researcher-2 or r2-checker-1.
"""

import argparse
import asyncio
import json
import os

from temporalio.client import Client
from temporalio.service import RPCError

from shared import TASK_QUEUE, RunInput  # also puts src/ on the path
from harness import new_run_id
from workflows import ResearchWorkflow, TaskWorkflow


async def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("question")
    s.add_argument("-n", type=int, default=5, help="researchers or checkers per round")
    s.add_argument("--max-rounds", type=int, default=3)
    s.add_argument("--segment-turns", type=int, default=15, help="turns per activity")
    s.add_argument("--budget-usd", type=float, default=5.0, help="per task")
    for name in ("status", "result"):
        sub.add_parser(name).add_argument("run_id")
    r = sub.add_parser("redirect")
    r.add_argument("run_id"), r.add_argument("agent"), r.add_argument("text")
    st = sub.add_parser("stop")
    st.add_argument("run_id"), st.add_argument("agent")
    a = p.parse_args()

    client = await Client.connect(os.environ.get("TEMPORAL_ADDRESS", "localhost:7233"))
    agent = lambda name: client.get_workflow_handle(f"{a.run_id}-{name}")  # noqa: E731

    if a.cmd == "start":
        run_id = new_run_id()  # same as main.py
        await client.start_workflow(
            ResearchWorkflow.run,
            RunInput(run_id, a.question, a.n, a.max_rounds, a.segment_turns, a.budget_usd),
            id=run_id,
            task_queue=TASK_QUEUE,
        )
        print(run_id)
    elif a.cmd == "status":
        st = await client.get_workflow_handle(a.run_id).query(ResearchWorkflow.status)
        for t in st.get("tasks", []):
            if t["status"] == "pending":  # running now: ask the agent's own workflow
                try:
                    t["live"] = await agent(t["agent"]).query(TaskWorkflow.status)
                except RPCError:
                    pass  # not started yet
        print(json.dumps(st, indent=2))
    elif a.cmd in ("redirect", "stop"):
        try:
            if a.cmd == "redirect":
                await agent(a.agent).signal(TaskWorkflow.redirect, a.text)
            else:
                await agent(a.agent).signal(TaskWorkflow.stop)
            print("sent; applies when its current segment ends")
        except RPCError as e:
            print(f"not sent: {e.message} (it has finished, or hasn't started yet)")
    elif a.cmd == "result":
        print(await client.get_workflow_handle(a.run_id).result())


if __name__ == "__main__":
    asyncio.run(main())
