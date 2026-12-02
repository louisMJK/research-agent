"""Session stores for the activities.

FileSessionStore writes each session to a folder: one JSONL file per session,
one transcript entry per line. Point it at shared storage, or replace it with a
Postgres / S3 / Redis adapter (examples in the claude-agent-sdk-python repo,
examples/session_stores/) when workers run on several machines.

GuardedStore remembers failed saves per session, so an activity can fail
instead of carrying on with a session that is only partly saved.
"""

import json
from collections import Counter
from pathlib import Path

from claude_agent_sdk import SessionKey, SessionStoreEntry


class FileSessionStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _path(self, key: SessionKey) -> Path:
        name = key["session_id"] + (f"/{key['subpath']}" if key.get("subpath") else "")
        return self.root / key["project_key"] / f"{name}.jsonl"

    async def append(self, key: SessionKey, entries: list[SessionStoreEntry]) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.writelines(json.dumps(e) + "\n" for e in entries)

    async def load(self, key: SessionKey) -> list[SessionStoreEntry] | None:
        path = self._path(key)
        if not path.exists():
            return None
        entries, seen = [], set()
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            uid = entry.get("uuid")
            if uid and uid in seen:  # a retried save can repeat entries
                continue
            seen.add(uid)
            entries.append(entry)
        return entries


class GuardedStore:
    def __init__(self, inner):
        self.inner = inner
        self._failed: Counter[str] = Counter()

    def reset(self, session_id: str) -> None:
        self._failed.pop(session_id, None)

    def failures(self, session_id: str) -> int:
        return self._failed[session_id]

    async def append(self, key: SessionKey, entries: list[SessionStoreEntry]) -> None:
        try:
            await self.inner.append(key, entries)
        except Exception:
            self._failed[key["session_id"]] += 1
            raise

    async def load(self, key: SessionKey) -> list[SessionStoreEntry] | None:
        return await self.inner.load(key)
