"""Bounded shutdown for the guarded CLI and its read-only transcript reader."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from hud.agents.claude.cli.protocol import ClaudeTurnError
from hud.agents.cli import PROCESS_CLOSE_TIMEOUT_S, join_cli_cleanup

if TYPE_CHECKING:
    from collections.abc import Coroutine

    import asyncssh


_VERIFY_TIMEOUT_S = 30.0


def verification_deadline(timeout_seconds: float | None = None) -> asyncio.Timeout:
    """Cap standalone open, verify and history reads even without a turn deadline."""
    return asyncio.timeout(
        _VERIFY_TIMEOUT_S if timeout_seconds is None else min(timeout_seconds, _VERIFY_TIMEOUT_S)
    )


async def _stderr(process: asyncssh.SSHClientProcess[bytes]) -> int:
    total = 0
    while part := await process.stderr.read(65536):
        total += len(part)
    return total


async def exchange(
    process: asyncssh.SSHClientProcess[bytes],
    reader: Coroutine[object, object, None],
    frame: bytes | None = None,
) -> int:
    """Half-close stdin and join both readers, retaining only the stderr byte count."""

    async def send() -> None:
        if frame is not None:
            process.stdin.write(frame)
            await process.stdin.drain()
        process.stdin.write_eof()

    stderr = asyncio.create_task(_stderr(process))
    stdout = asyncio.create_task(reader)
    writer = asyncio.create_task(send())

    async def abort() -> None:
        process.channel.abort()
        for task in (stdout, stderr, writer):
            task.cancel()
        async with asyncio.timeout(PROCESS_CLOSE_TIMEOUT_S):
            await asyncio.gather(stdout, stderr, writer, return_exceptions=True)
            await process.wait_closed()

    try:
        await asyncio.gather(stdout, stderr, writer)
        async with asyncio.timeout(PROCESS_CLOSE_TIMEOUT_S):
            await process.wait_closed()
        return stderr.result()
    except BaseException as exc:
        try:
            await join_cli_cleanup(asyncio.create_task(abort()))
        except Exception as cleanup:
            if isinstance(exc, Exception):
                raise ClaudeTurnError(
                    "Claude channel cleanup uncertain", "unknown"
                ) from ExceptionGroup("Claude process and cleanup failures", [exc, cleanup])
            exc.add_note(f"Claude channel cleanup failed: {type(cleanup).__name__}")
        raise
