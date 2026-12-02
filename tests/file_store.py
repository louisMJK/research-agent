"""A SessionStore that writes to a folder: a stand-in for Postgres or S3.

Point `root` at a shared disk and any machine can resume any session. One JSONL
file per session, one transcript entry per line, the shape the SDK hands over.
"""

import json
from pathlib import Path

from claude_agent_sdk import SessionKey, SessionStoreEntry


class FileSessionStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, key: SessionKey) -> Path:
        name = key["session_id"] + (f"/{key['subpath']}" if key.get("subpath") else "")
        return self.root / key["project_key"] / f"{name}.jsonl"

    async def append(self, key: SessionKey, entries: list[SessionStoreEntry]) -> None:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            for entry in entries:
                f.write(json.dumps(entry) + "\n")

    async def load(self, key: SessionKey) -> list[SessionStoreEntry] | None:
        path = self.path(key)
        if not path.exists():
            return None
        entries, seen = [], set()
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            uid = entry.get("uuid")
            if uid and uid in seen:  # a retried append may repeat entries
                continue
            seen.add(uid)
            entries.append(entry)
        return entries
