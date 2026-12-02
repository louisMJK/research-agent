"""Runs ONE Claude Agent SDK agent. The only file that touches the SDK.

Everything here is agent-agnostic; what each agent *is* lives in agents.py.
"""

import json
import os
import platform
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import claude_agent_sdk
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultError,
    ResultMessage,
    SessionStore,
    ToolUseBlock,
    query,
)

MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
PROJECT_DIR = Path(__file__).resolve().parent.parent  # this file is in src/
RUNS_DIR = PROJECT_DIR / "runs"
# Python for the agents' code, with the libraries in agent-env.txt. Build it
# once (see README); without it, agents get whatever python3 is on the PATH.
AGENT_ENV = PROJECT_DIR / ".agent-env"

# Fixed namespace so session ids are a pure function of (run id, agent name).
_SESSION_NS = uuid.UUID("5d0c7c56-9a53-4f0e-9a35-6c1d1f0f7a11")

# Claude Code's built-in tools for working on files, code and the web. An agent
# gets all of them unless its `tools` names fewer. Left out on purpose: Task
# (subagents; it also replaces WebFetch with a subagent) and the tools that act
# outside one run (scheduling, notifications, worktrees, messaging, skills).
ALL_TOOLS = [
    "Read",
    "Write",
    "Edit",
    "NotebookEdit",
    "Glob",
    "Grep",  # files
    "Bash",  # run code, always inside the sandbox below
    "WebSearch",
    "WebFetch",  # web
]

# Containment, the same for every agent, whatever its tools:
# - File tools read and write only inside the run's folder, which every agent
#   in the run shares. Allow rules can't lift this.
# - Bash runs in the OS sandbox (macOS/Linux): it can write only in that folder,
#   can't read other folders under /Users except AGENT_ENV (read only, so no run
#   can tamper with it for the next), has no network at all, and can't opt out
#   of the sandbox.
_SETTINGS = json.dumps(
    {
        "permissions": {
            "blockReadsOutsideWorkingDirectories": True,
            "blockWritesOutsideWorkingDirectories": True,
        }
    }
)
_SANDBOX = {
    "enabled": True,
    "autoAllowBashIfSandboxed": True,
    "allowUnsandboxedCommands": False,
    "network": {"allowedDomains": []},
    "filesystem": {"allowRead": [str(AGENT_ENV)]},
}
# Bash finds AGENT_ENV's python first. Agg: plots go to files, no window.
_ENV = (
    {
        "PATH": f"{AGENT_ENV / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
        "VIRTUAL_ENV": str(AGENT_ENV),
        "MPLBACKEND": "Agg",
    }
    if AGENT_ENV.is_dir()
    else {}
)


@dataclass
class Agent:
    """A role: instructions + tools + limits. Conversation state lives in the session."""

    name: str  # unique within a run: it fixes the session id (Run.session_id)
    instructions: str
    tools: list[str] = field(default_factory=lambda: list(ALL_TOOLS))  # or fewer
    output_schema: dict[str, Any] | None = None  # set it to get JSON back
    max_turns: int = 10
    effort: str = "high"  # low | medium | high | xhigh | max
    mcp_servers: dict[str, Any] = field(default_factory=dict)  # seam: custom tools
    out_dir: str = ""  # its folder inside the run folder; default: its name
    model: str = ""


@dataclass
class Run:
    """One research run. Agents in it share a folder and a session namespace."""

    id: str
    on_event: Callable[[str, str], None] = lambda agent, event: None  # seam: heartbeat
    session_store: SessionStore | None = None  # seam: Postgres / S3 / Redis

    @property
    def dir(self) -> Path:
        # The project folder: outputs (plan, findings, report) and every agent's
        # cwd, the only folder they can read or write. The SDK files sessions
        # under the cwd, so it must be the same path every time you resume.
        path = RUNS_DIR / self.id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def out_dir(self, agent: "Agent") -> Path:
        # Where an agent saves what it makes, so each one's output stays apart.
        path = self.dir / (agent.out_dir or agent.name)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def session_id(self, agent_name: str) -> str:
        # Deterministic, so any process (a retry, a Temporal worker) can find an
        # agent's session from the run id and agent name alone.
        return str(uuid.uuid5(_SESSION_NS, f"{self.id}/{agent_name}"))


def harness_config() -> dict[str, Any]:
    """What every agent runs under, for run.json: limits, containment, versions."""
    site = sorted(AGENT_ENV.glob("lib/python*/site-packages/*.dist-info"))
    return {
        "default_model": MODEL,
        "all_tools": ALL_TOOLS,
        "wrap_up_turns": WRAP_UP_TURNS,
        "permissions": json.loads(_SETTINGS),
        "sandbox": _SANDBOX,
        "versions": {
            "python": platform.python_version(),
            "claude_agent_sdk": claude_agent_sdk.__version__,
            # The CLI bundled with the SDK, which runs every agent.
            "claude_code_cli": getattr(
                getattr(claude_agent_sdk, "_cli_version", None), "__cli_version__", None
            ),
        },
        "agent_env": {
            "path": str(AGENT_ENV) if AGENT_ENV.is_dir() else None,
            # e.g. numpy-2.5.5.dist-info -> numpy==2.5.5
            "packages": [
                "==".join(d.name[: -len(".dist-info")].rsplit("-", 1)) for d in site
            ],
        },
    }


def new_run_id() -> str:
    """Start time first, so run folders sort by time: 20261202-004605-d466ee6e.
    Pacific time, with no zone suffix."""
    now = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y%m%d-%H%M%S")
    return f"{now}-{uuid.uuid4().hex[:8]}"


# Told to every agent, since they share one folder and some run in parallel.
_SHARED_FOLDER = """

You work in a folder shared with the other agents of this research project. It
holds state.json (what the project knows so far: claims with their sources and
status, open questions, assumptions, and every task), one folder per round
(round-<n>/), with one folder per agent inside it (its finding.md and any data,
charts and scripts it made), and report/ (the final report). Read them when
useful. Save every file you create in your own folder, {out_dir}/, and don't
change anything outside it.

You can run code with Bash, in this folder only and with no network, so you
can't install packages. `python` has numpy, pandas, scipy, scikit-learn,
statsmodels, matplotlib, seaborn, sympy, openpyxl and tqdm; save plots as
files."""

# The tool input shown in progress events, first match wins.
_EVENT_KEYS = ("query", "url", "command", "file_path", "notebook_path", "pattern")


@dataclass
class AgentResult:
    """What one agent run returns to agents.py."""

    text: str  # its final reply
    data: Any  # parsed JSON when the agent has an output_schema
    session_id: str
    cost_usd: float  # the SDK's estimate, including any wrap-up turns


# When an agent runs out of turns, its work so far would be lost (notes and
# answers only exist in its final reply), so it gets a few more to wrap up.
WRAP_UP_TURNS = 3
_WRAP_UP = (
    "You have reached your turn limit. Stop working now and give your final "
    "reply, as instructed, from what you already have. Say what is unfinished."
)


class _OutOfTurns(Exception):
    """Raised by _run_once when the CLI stops an agent at max_turns. Carries the
    cost so far, so the wrap-up's result can include it."""

    def __init__(self, cost_usd: float):
        self.cost_usd = cost_usd


async def run_agent(
    agent: Agent, prompt: str, run: Run, *, resume: bool = False
) -> AgentResult:
    """Run the agent loop to completion. resume=True continues its earlier session.

    If the agent hits max_turns, it is resumed once with WRAP_UP_TURNS turns to
    give its final reply from what it has, instead of failing with nothing.
    """
    try:
        return await _run_once(agent, prompt, run, resume=resume)
    except _OutOfTurns as e:
        run.on_event(
            agent.name, f"reached {agent.max_turns} turns, asking it to wrap up"
        )
        try:
            r = await _run_once(
                replace(agent, max_turns=WRAP_UP_TURNS), _WRAP_UP, run, resume=True
            )
        except _OutOfTurns:
            raise RuntimeError(
                f"{agent.name} used all {agent.max_turns} turns and gave no final "
                f"reply in {WRAP_UP_TURNS} more"
            ) from None
        return replace(r, cost_usd=r.cost_usd + e.cost_usd)


async def _run_once(
    agent: Agent, prompt: str, run: Run, *, resume: bool
) -> AgentResult:
    """One SDK query: build the options, stream the messages (turning tool
    calls into progress events), and check the result."""
    session_id = run.session_id(agent.name)
    unknown = set(agent.tools) - set(ALL_TOOLS)
    if unknown:
        raise ValueError(f"{agent.name}: unknown tools {sorted(unknown)}")

    options = ClaudeAgentOptions(
        model=agent.model or MODEL,
        # The folder note only matters to agents with tools.
        system_prompt=agent.instructions
        + (
            _SHARED_FOLDER.format(out_dir=run.out_dir(agent).relative_to(run.dir))
            if agent.tools
            else ""
        ),
        effort=agent.effort,
        max_turns=agent.max_turns,
        cwd=run.dir,
        output_format=(
            {"type": "json_schema", "schema": agent.output_schema}
            if agent.output_schema
            else None
        ),
        # Session: new with a known id, or continue that id.
        session_id=None if resume else session_id,
        resume=session_id if resume else None,
        session_store=run.session_store,
        session_store_flush="eager",
        # Only the listed tools exist, nothing else is approved, and all of them
        # are held to the agent's folder (see _SETTINGS and _SANDBOX).
        tools=agent.tools,
        allowed_tools=agent.tools + [f"mcp__{s}" for s in agent.mcp_servers],
        mcp_servers=agent.mcp_servers,
        permission_mode="dontAsk",
        settings=_SETTINGS,
        sandbox=_SANDBOX,
        # Caches (matplotlib, fonts) go in the run folder: the default ones are
        # in your home folder, which the sandbox won't let them write.
        env={
            **_ENV,
            "XDG_CACHE_HOME": str(run.dir / ".cache"),
            "MPLCONFIGDIR": str(run.dir / ".cache" / "matplotlib"),
        },
        # Isolation: ignore the machine's Claude Code settings, MCP servers and
        # skills, and don't expand "@path" or "/command" found inside prompts
        # (they can contain web text).
        setting_sources=[],
        strict_mcp_config=True,
        skills=[],
        verbatim_prompts=True,
    )

    result: ResultMessage | None = None
    tool_calls = 0

    try:
        async for message in query(prompt=prompt, options=options):
            if isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, ToolUseBlock):
                        tool_calls += 1
                        detail = next(
                            (
                                str(block.input[k])
                                for k in _EVENT_KEYS
                                if block.input.get(k)
                            ),
                            "",
                        )
                        run.on_event(agent.name, f"{block.name} {detail[:100]}".strip())
            elif isinstance(message, ResultMessage):
                result = message
    except ResultError as e:
        # The CLI yields the error result (with its cost) before exiting.
        if e.subtype == "error_max_turns":
            raise _OutOfTurns((result.total_cost_usd or 0.0) if result else 0.0) from e
        raise

    # The SDK raises ResultError itself for max turns / API errors.
    if result is None or result.is_error or result.stop_reason == "refusal":
        raise RuntimeError(f"{agent.name} did not finish: {result and result.result}")
    if agent.output_schema and result.structured_output is None:
        raise RuntimeError(f"{agent.name} returned no structured output")

    # Not result.num_turns: that counts tool calls, several of which can share
    # one turn, while max_turns counts turns (model responses).
    run.on_event(agent.name, f"done after {tool_calls} tool calls")

    return AgentResult(
        text=result.result or "",
        data=result.structured_output,
        session_id=session_id,
        cost_usd=result.total_cost_usd or 0.0,
    )
