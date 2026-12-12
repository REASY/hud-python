"""Descriptor-relative guest reads and host verification of native conversation history."""

from __future__ import annotations

import asyncio
import hashlib
import shlex
from typing import TYPE_CHECKING
from uuid import UUID

from hud.agents.claude.cli.protocol import HISTORY_LIMIT, parse_object, require
from hud.agents.cli import PROCESS_CLOSE_TIMEOUT_S

if TYPE_CHECKING:
    from hud.agents.claude.cli.protocol import ClaudeContinuation, TurnStream
    from hud.capabilities.ssh import SSHClient


FRAME_LIMIT = 16 * 1024 * 1024

# The workspace owns the filesystem. Never follow a path supplied by its transcript.
_READ = """
import os
import stat
import sys

root, name, limit = sys.argv[1:]


def check(ok):
    if not ok:
        sys.exit(1)


def directory(parent, component):
    fd = os.open(component, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY, dir_fd=parent)
    info = os.fstat(fd)
    check(info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700)
    return fd


temp = os.open("/tmp", os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
info = os.fstat(temp)
check(info.st_uid == 0 and info.st_mode & stat.S_ISVTX)
home = directory(temp, root)
projects = directory(home, "projects")
found = []
for entry in os.scandir(projects):
    component = entry.name
    project = directory(projects, component)
    if any(f.name == name for f in os.scandir(project)):
        check(not found)
        found.append((component, project))
    else:
        os.close(project)
check(len(found) == 1)
component, project = found[0]
fd = os.open(name, os.O_NOFOLLOW | os.O_RDONLY | os.O_NONBLOCK, dir_fd=project)
before = os.fstat(fd)
check(
    stat.S_ISREG(before.st_mode)
    and before.st_uid == os.getuid()
    and before.st_nlink == 1
    and stat.S_IMODE(before.st_mode) == 0o600
    and before.st_size <= int(limit)
)


def identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_ctime_ns, s.st_mtime_ns


def same():
    links = [(temp, root, home), (home, "projects", projects), (projects, component, project)]
    for parent, entry, child in links:
        check(
            identity(os.stat(entry, dir_fd=parent, follow_symlinks=False))
            == identity(os.fstat(child))
        )
    check(identity(before) == identity(os.stat(name, dir_fd=project, follow_symlinks=False)))


out = sys.stdout.buffer
out.write(component.encode() + b"\\n")
while chunk := os.read(fd, 65536):
    out.write(chunk)
same()
"""


async def read_history(
    ssh: SSHClient,
    home: str,
    session: UUID,
    previous: ClaudeContinuation | None,
    *,
    stream: TurnStream | None = None,
) -> tuple[str, int, str]:
    cmd = shlex.join(
        [
            "python3",
            "-I",
            "-S",
            "-c",
            _READ,
            home.rsplit("/", 1)[-1],
            f"{session}.jsonl",
            str(HISTORY_LIMIT),
        ]
    )
    process = await ssh.create_process(cmd)
    process.stdin.write_eof()
    data = bytearray()
    try:
        while chunk := await process.stdout.read(65536):
            data.extend(chunk)
            require(len(data) <= HISTORY_LIMIT + 256, "history size")
        async with asyncio.timeout(PROCESS_CLOSE_TIMEOUT_S):
            await process.wait_closed()
        require(process.exit_status == 0, "private history file")
    finally:
        if not process.is_closing():
            process.close()
            async with asyncio.timeout(PROCESS_CLOSE_TIMEOUT_S):
                await process.wait_closed()
    end = data.find(b"\n")
    require(0 < end <= 255, "transcript directory")
    project = data[:end].decode()
    del data[: end + 1]
    raw = data
    require(len(raw) <= HISTORY_LIMIT and raw.endswith(b"\n"), "transcript framing")
    length = previous.size if previous else 0
    if previous:
        require(
            project == previous.project
            and len(raw) >= length
            and hashlib.sha256(memoryview(raw)[:length]).hexdigest() == previous.sha256,
            "accepted history prefix",
        )
    if stream is None:
        require(len(raw) == length, "history length")
    else:
        _verify(raw, length, previous, stream)
    return project, len(raw), hashlib.sha256(raw).hexdigest()


def _verify(
    raw: bytearray, length: int, previous: ClaudeContinuation | None, turn: TurnStream
) -> None:
    leaf = str(previous.assistant_uuid) if previous else None
    seen: set[str] = set()
    queued = False
    trailer = []
    calls: dict[str, str] = {}
    index = 0
    limit = False
    pending_index = False
    indexed_until = 0
    indexed_leaf: str | None = None
    pos = 0
    while pos < len(raw):
        end = raw.index(b"\n", pos)
        require(end - pos <= FRAME_LIMIT, "transcript record length")
        row = parse_object(bytes(raw[pos:end]))
        pos = end + 1
        uid = row.get("uuid")
        if uid is not None:
            require(str(UUID(uid)) == uid and uid not in seen, "duplicate transcript event")
            seen.add(uid)
        if pos <= length:
            continue
        kind = row["type"]
        require(
            row["sessionId"] == turn.session
            and not row.get("isSidechain")
            and not row.get("isMeta")
            and not row.get("isSynthetic"),
            "history identity",
        )
        if kind not in {"user", "assistant", "attachment"}:
            require(
                uid is None and "parentUuid" not in row and "message" not in row,
                "metadata placement",
            )
        if kind == "atis-latch":
            require(isinstance(row["atis"], str), "session metadata")
        if pending_index:
            require(kind == "atis-latch", "parallel batch index")
            pending_index = False
            continue
        # The writer flushes its prompt index independently of queued conversation
        # records. Validate it against the observed batch without changing parentage.
        if kind == "last-prompt" and index < len(turn.frames):
            start = index
            while start > 1 and turn.frames[start - 1]["type"] == "user":
                start -= 1
            next_response = index + len(calls)
            require(
                not trailer
                and next_response > indexed_until
                and next_response - start > 1
                and next_response < len(turn.frames)
                and turn.frames[next_response]["type"] == "assistant"
                and row["lastPrompt"] == turn.text
                and any(
                    frame["uuid"] == row["leafUuid"]
                    for frame in turn.frames[max(start, index - 1) : next_response + 1]
                ),
                "parallel result index",
            )
            indexed_until = next_response
            indexed_leaf = row["leafUuid"]
            pending_index = True
            continue
        if kind == "cost-state" and not trailer:
            require(
                index == len(turn.frames) and indexed_leaf == leaf and leaf is not None,
                "indexed final leaf",
            )
            trailer.extend(["last-prompt", "atis-latch"])
        if kind == "last-prompt" or trailer:
            if kind == "last-prompt":
                require(
                    row["leafUuid"] == leaf and isinstance(row["lastPrompt"], str), "final leaf"
                )
            elif kind == "mode":
                require(row["mode"] == "normal", "mode")
            elif kind == "cost-state":
                require(
                    turn.result is not None
                    and row["totalCostUSD"] == turn.result["total_cost_usd"],
                    "session cost",
                )
            trailer.append(kind)
            continue
        require(not limit, "records following turn limit")
        if kind == "queue-operation":
            require(row["operation"] == ("dequeue" if queued else "enqueue"), "queue order")
            queued = not queued
            continue
        if kind in {"atis-latch", "tools-used", "api-request-shape", "api-request"}:
            if kind.startswith("api-request"):
                require(
                    row["version"] == turn.version and bool(row["shapeHash"]), "request metadata"
                )
            elif kind == "tools-used":
                require(isinstance(row["tools"], list), "tool metadata")
            continue
        require(
            uid is not None and row["cwd"] == turn.cwd and row["version"] == turn.version,
            "history placement",
        )
        parent = leaf
        if kind == "attachment":
            attachment = row["attachment"]
            if attachment["type"] == "max_turns_reached":
                require(
                    index == len(turn.frames)
                    and not calls
                    and turn.result is not None
                    and turn.result["subtype"] == "error_max_turns"
                    and attachment["maxTurns"] == turn.remaining
                    and attachment["turnCount"] == turn.result["num_turns"],
                    "limit attachment",
                )
                limit = True
            else:
                require(
                    index == 1
                    and attachment["type"] in {"session_context", "date", "remote_session_change"},
                    "unqualified attachment",
                )
        else:
            require(index < len(turn.frames), "extra transcript activity")
            frame = turn.frames[index]
            index += 1
            message = row["message"]
            require(
                kind == frame["type"]
                and uid == frame["uuid"]
                and message["role"] == kind
                and message["content"] == frame["message"]["content"],
                "transcript event",
            )
            if kind == "assistant":
                require(message["id"] == frame["message"]["id"], "model response identity")
                for block in message["content"]:
                    if block["type"] == "tool_use":
                        calls[block["id"]] = row["uuid"]
            elif index > 1:
                parent = calls.pop(message["content"][0]["tool_use_id"])
                require(row["sourceToolAssistantUUID"] == parent, "tool result source")
        require("parentUuid" in row and row["parentUuid"] == parent, "parent link")
        leaf = uid
    require(
        not calls
        and not pending_index
        and not queued
        and index == len(turn.frames)
        and turn.result is not None
        and limit == (turn.result["subtype"] == "error_max_turns"),
        "incomplete history",
    )
    require(
        trailer
        in (
            ["last-prompt", "cost-state"],
            ["last-prompt", "mode", "cost-state"],
            ["last-prompt", "atis-latch", "cost-state"],
        )
        or (
            previous is not None and trailer == ["last-prompt", "mode", "atis-latch", "cost-state"]
        ),
        "transcript trailer",
    )
