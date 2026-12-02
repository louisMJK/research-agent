"""Command line:
python src/main.py "your question" [-n 5] [--max-rounds 3]
python src/main.py --resynthesize <run-id> ["question"]   # redo only the report

A new run gets a time-first id (harness.new_run_id) and a folder in runs/.
--resynthesize reuses a run's saved state, e.g. after Ctrl-C or a failed report.
Either way, run.json in the run folder records the call and the full config.
"""

import argparse
import asyncio

from agents import load_state, report_dir, save_run_info, synthesize
from state import mark_interrupted
from harness import RUNS_DIR, Run, new_run_id
from pipeline import run_research


def main() -> None:
    """Parse the arguments, then start a new run or redo a run's report."""
    parser = argparse.ArgumentParser(
        description="Multi-agent research on the Claude Agent SDK"
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="with --resynthesize: only for runs that didn't save it",
    )
    parser.add_argument(
        "--resynthesize",
        metavar="RUN_ID",
        help="write the report of an existing run again, from its saved findings",
    )
    parser.add_argument(
        "-n",
        "--max-researchers",
        type=int,
        default=5,
        choices=range(1, 10),
        help="most researchers or checkers per round; the planner decides how many",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=3,
        choices=range(1, 4),
        help="rounds of research: the first explores, the others follow up on what it found",
    )
    args = parser.parse_args()
    if not args.question and not args.resynthesize:
        parser.error("give a question, or --resynthesize RUN_ID")

    # Progress: one line per tool call, round, result or decision.
    def on_event(agent: str, event: str) -> None:
        print(f"[{agent}] {event}", flush=True)

    if args.resynthesize:
        folder = RUNS_DIR / args.resynthesize
        if not any((folder / f).is_file() for f in ("state.json", "plan.json")):
            parser.error(f"no research state or plan in runs/{args.resynthesize}")
        run = Run(id=args.resynthesize, on_event=on_event)
        print(f"{run.id} -> {run.dir} (synthesizer only)\n", flush=True)
        state = load_state(run, args.question or "")
        if not state.question:
            parser.error("this run didn't save its question; pass it after the run id")
        mark_interrupted(state)  # no-op for a run that finished its research
        save_run_info(run, "resynthesize", {"question": state.question})
        report = asyncio.run(synthesize(state, run, redo=True))
    else:
        run = Run(id=new_run_id(), on_event=on_event)
        print(f"{run.id} -> {run.dir}\n", flush=True)
        save_run_info(
            run,
            "research",
            {
                "question": args.question,
                "max_researchers": args.max_researchers,
                "max_rounds": args.max_rounds,
            },
        )
        report = asyncio.run(
            run_research(args.question, args.max_researchers, args.max_rounds, run)
        )
    out = report_dir(run)
    print(f"\n{report}\n\nFull report: {out}/report.html")
    print(f"Overview:    {out}/report.md")


if __name__ == "__main__":
    main()
