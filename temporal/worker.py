"""Runs the workflows and activities. Start one or more (each can run agents).

    uv run --with temporalio python temporal/worker.py
"""

import asyncio
import os

from temporalio.client import Client
from temporalio.worker import Worker

from activities import ALL
from shared import TASK_QUEUE
from workflows import ResearchWorkflow, TaskWorkflow


async def main() -> None:
    client = await Client.connect(os.environ.get("TEMPORAL_ADDRESS", "localhost:7233"))
    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[ResearchWorkflow, TaskWorkflow],
        activities=ALL,
        # Each running agent is a Claude Code process: cap them per worker.
        max_concurrent_activities=int(os.environ.get("MAX_AGENTS", "4")),
    )
    print(f"worker on {TASK_QUEUE!r}, model {os.environ.get('CLAUDE_MODEL', 'claude-opus-5-5')}", flush=True)
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
