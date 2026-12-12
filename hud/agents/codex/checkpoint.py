"""Persistent Codex threads on a process-bound SSH channel."""

from __future__ import annotations

import asyncio
import json
import shlex
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, TypeAlias, TypeVar

import asyncssh
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hud.agents.cli import PROCESS_CLOSE_TIMEOUT_S
from hud.utils.time import now_iso

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from hud.capabilities.connection import Connection
    from hud.capabilities.ssh import SSHClient
    from hud.eval.run import Run

_T = TypeVar("_T")
_FRAME_LIMIT = 16 * 1024 * 1024
CodexDisposition: TypeAlias = Literal[
    "error", "unknown", "rejected", "failed", "interrupted", "clean_exit_unacknowledged"
]


class CodexThreadError(RuntimeError):
    """A checkpoint-aware Codex process could not complete its operation."""

    disposition: ClassVar[CodexDisposition] = "error"

    cleanup_failure: Exception | None = None


class CodexOutcomeUnknown(CodexThreadError):
    """The peer may have accepted the operation and repeating it can duplicate work."""

    disposition: ClassVar[CodexDisposition] = "unknown"


class CodexRequestRejected(CodexThreadError):
    """The peer explicitly refused the correlated request."""

    disposition: ClassVar[CodexDisposition] = "rejected"

    def __init__(self, code: int) -> None:
        self.code = code
        super().__init__(f"Codex rejected the request with code {code}")


class CodexTurnFailed(CodexThreadError):
    """The acknowledged turn ended with a failure."""

    disposition: ClassVar[CodexDisposition] = "failed"


class CodexTurnInterrupted(CodexThreadError):
    """The acknowledged turn ended with an interruption."""

    disposition: ClassVar[CodexDisposition] = "interrupted"


class CodexCleanExitUnacknowledged(CodexThreadError):
    """Capture was refused but a terminal-free source harness exited cleanly."""

    disposition: ClassVar[CodexDisposition] = "clean_exit_unacknowledged"


class _PeerEof(CodexOutcomeUnknown):
    pass


class CodexContinuation(BaseModel):
    """Guest thread identity and the corresponding acknowledged host trace position."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    home: str = Field(pattern=r"^/tmp/hud-codex-[0-9a-f]{32}$")
    thread_id: str = Field(min_length=1)
    turn_id: str = Field(min_length=1)
    event_position: int = Field(ge=0)


class _WireModel(BaseModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)


class _Turn(_WireModel):
    id: str = Field(min_length=1)
    status: Literal["inProgress", "completed", "failed", "interrupted"]


class _Thread(_WireModel):
    id: str = Field(min_length=1)
    turns: list[_Turn]


class _Terminals(_WireModel):
    data: list[dict[str, Any]]
    nextCursor: str | None = None


class _TurnEvent(_WireModel):
    threadId: str
    turn: _Turn


class _Item(_WireModel):
    model_config = ConfigDict(extra="allow")
    id: str = Field(min_length=1)
    type: str


class _ItemEvent(_WireModel):
    threadId: str
    turnId: str
    item: _Item


@dataclass
class _ActiveTurn:
    done: asyncio.Future[_Turn]
    previous_id: str | None
    turn_id: str | None = None
    acknowledged_id: str | None = None
    started_at: str = field(default_factory=now_iso)
    open_items: dict[str, str] = field(default_factory=dict[str, str])
    completed_items: set[str] = field(default_factory=set[str])

    early_items: list[tuple[_Item, str, str]] = field(default_factory=list[tuple[_Item, str, str]])
    early_bytes: int = 0

    def observe(self, turn_id: str) -> None:
        if turn_id == self.previous_id:
            raise CodexOutcomeUnknown("Codex reused the previous acknowledged turn ID")
        if self.turn_id is not None and self.turn_id != turn_id:
            raise CodexOutcomeUnknown("Codex reported conflicting turn IDs during turn/start")
        self.turn_id = turn_id


async def _frames(reader: asyncssh.SSHReader[bytes]) -> AsyncIterator[dict[str, Any]]:
    pending = bytearray()
    while chunk := await reader.read(64 * 1024):
        for part in chunk.splitlines(keepends=True):
            pending.extend(part)
            if len(pending) > _FRAME_LIMIT:
                raise CodexThreadError("Codex stdout frame exceeds 16 MiB")
            if pending.endswith(b"\n"):
                frame = json.loads(pending)
                pending.clear()
                if not isinstance(frame, dict):
                    raise CodexThreadError("Codex stdout frame must contain a JSON object")
                yield frame
    if pending:
        raise CodexThreadError("Codex stdout ended within a JSON frame")


async def _discard(reader: asyncssh.SSHReader[bytes]) -> None:
    while await reader.read(64 * 1024):
        pass


class CodexThread:
    """Drive one persistent app-server thread within the owning logical run."""

    def __init__(
        self,
        process: asyncssh.SSHClientProcess[bytes],
        run: Run,
        home: str,
        record_item: Callable[[dict[str, Any], str, str], None],
    ) -> None:
        self._process = process
        self._run = run
        self._home = home
        self._record_step = record_item
        self._close_task: asyncio.Task[None] | None = None
        self._thread_id: str | None = None
        self._checkpoint: CodexContinuation | None = None
        self._turn: _ActiveTurn | None = None
        self._request_id = 0
        self._reply: asyncio.Future[dict[str, Any]] | None = None
        self._phase = "opening"
        self._reader = asyncio.create_task(self._receive())
        self._stderr = asyncio.create_task(_discard(process.stderr))

    @classmethod
    async def open(
        cls,
        run: Run,
        ssh: SSHClient,
        connection: Connection,
        *,
        argv: list[str],
        environment: dict[str, str],
        checkpoint: CodexContinuation | None,
        record_item: Callable[[dict[str, Any], str, str], None],
    ) -> Self:
        """Launch and initialize the guarded process on an authorized connection."""
        if checkpoint is not None and len(run.trace.steps) != checkpoint.event_position:
            raise CodexThreadError("Codex resume requires the checkpoint's host event position")
        home = checkpoint.home if checkpoint else f"/tmp/hud-codex-{uuid.uuid4().hex}"  # noqa: S108 — private guest directory created with exclusive mkdir
        quoted_home = shlex.quote(home)
        prepare = (
            f"test ! -L {quoted_home} && test -d {quoted_home} && "
            f'test "$(stat -c %a:%u {quoted_home})" = "700:$(id -u)"'
            if checkpoint
            else f"mkdir -m 700 -- {quoted_home}"
        )
        invocation = shlex.join(
            ["env", f"CODEX_HOME={home}", *(f"{k}={v}" for k, v in environment.items()), *argv]
        )
        process = await ssh.create_process(
            f"{prepare} && exec {invocation}", connections=(connection,)
        )
        self = cls(process, run, home, record_item)
        try:
            await self._rpc(
                "initialize",
                {
                    "clientInfo": {"name": "hud", "version": "1"},
                    "capabilities": {"experimentalApi": True},
                },
            )
            await self._write({"method": "initialized"})
            request = "thread/resume" if checkpoint else "thread/start"
            params: dict[str, Any] = {"approvalPolicy": "never", "sandbox": "danger-full-access"}
            if checkpoint:
                params["threadId"] = checkpoint.thread_id
            else:
                params["ephemeral"] = False
            result = await self._rpc(request, params)
            try:
                thread = _Thread.model_validate(result.get("thread"))
            except ValidationError as exc:
                raise CodexThreadError("Codex returned malformed thread history") from exc
            if checkpoint:
                if (
                    thread.id != checkpoint.thread_id
                    or not thread.turns
                    or (thread.turns[-1].id, thread.turns[-1].status)
                    != (checkpoint.turn_id, "completed")
                ):
                    raise CodexThreadError(
                        "Resumed Codex history does not end at the acknowledged turn"
                    )
            elif thread.turns:
                raise CodexThreadError("A new Codex thread already contains turns")
            self._thread_id = thread.id
            self._checkpoint = checkpoint
            self._phase = "idle"
            return self
        except BaseException as primary:
            try:
                await self.aclose()
            except (OSError, asyncssh.Error, TimeoutError) as secondary:
                primary.add_note(f"Closing Codex also failed ({type(secondary).__name__})")
                if isinstance(primary, CodexThreadError):
                    primary.cleanup_failure = secondary
            raise

    @property
    def thread_id(self) -> str:
        """Return the thread ID confirmed by the start or resume response."""
        if self._thread_id is None:
            raise CodexThreadError("Codex has not confirmed a thread ID")
        return self._thread_id

    @property
    def checkpoint(self) -> CodexContinuation | None:
        """Return the acknowledged boundary while the harness remains eligible."""
        if self._phase != "idle" or self._reader.done() or self._reply is not None:
            return None
        return self._checkpoint

    async def turn(self, text: str) -> CodexContinuation:
        """Dispatch one user input and await its successful terminal event."""
        if self._phase != "idle" or self._thread_id is None:
            raise CodexThreadError("Codex turn dispatch requires an idle live thread")
        self._check_reader()
        self._phase = "turn"
        active = _ActiveTurn(
            asyncio.get_running_loop().create_future(),
            self._checkpoint.turn_id if self._checkpoint else None,
        )
        self._checkpoint = None
        self._turn = active
        try:
            await self._rpc(
                "turn/start",
                {"threadId": self._thread_id, "input": [{"type": "text", "text": text}]},
            )
            terminal = await self._wait(active.done)
            if terminal.status == "failed":
                raise CodexTurnFailed("Codex turn ended with status failed")
            if terminal.status == "interrupted":
                raise CodexTurnInterrupted("Codex turn ended with status interrupted")
            if terminal.status != "completed":
                raise CodexOutcomeUnknown("Codex reported completion without a terminal status")
            if active.open_items:
                raise CodexOutcomeUnknown("Codex completed with outstanding tool or item events")
            self._checkpoint = CodexContinuation(
                home=self._home,
                thread_id=self._thread_id,
                turn_id=terminal.id,
                event_position=len(self._run.trace.steps),
            )
            self._phase = "idle"
            return self._checkpoint
        except BaseException as exc:
            self._phase = "failed"
            if isinstance(exc, (CodexTurnFailed, CodexTurnInterrupted, CodexOutcomeUnknown)):
                raise
            if isinstance(exc, CodexRequestRejected) and active.turn_id is None:
                raise
            if isinstance(exc, (CodexThreadError, OSError, asyncssh.Error, ValidationError)):
                raise CodexOutcomeUnknown(
                    "Codex turn outcome is unknown; do not repeat the input"
                ) from exc
            raise
        finally:
            self._turn = None
            active.done.cancel()

    async def quiesce(self) -> None:
        """Acknowledge terminal cleanup, close stdin and verify a clean exit."""
        if self.checkpoint is None:
            raise CodexThreadError("Codex quiesce requires an acknowledged successful turn")
        self._phase = "checking"
        lost_ack: _PeerEof | None = None
        try:
            async with asyncio.timeout(PROCESS_CLOSE_TIMEOUT_S):
                page = await self._rpc(
                    "thread/backgroundTerminals/list", {"threadId": self._thread_id, "limit": 1}
                )
                terminals = _Terminals.model_validate(page)
                self._phase = "cleaning"
                try:
                    await self._rpc(
                        "thread/backgroundTerminals/clean", {"threadId": self._thread_id}
                    )
                except _PeerEof as exc:
                    if terminals.data or terminals.nextCursor is not None:
                        raise
                    lost_ack = exc
                self._phase = "closing"
                self._process.stdin.write_eof()
                if lost_ack is None:
                    await self._reader
                await self._stderr
                await self._process.wait_closed()
                if self._process.returncode != 0:
                    raise CodexThreadError("Codex did not exit cleanly after terminal cleanup")
        except asyncio.CancelledError:
            self._phase = "failed"
            raise
        except (OSError, asyncssh.Error, CodexThreadError, ValidationError) as exc:
            if self._phase == "checking" and isinstance(exc, CodexRequestRejected):
                self._phase = "idle"
                raise
            stage = (
                "terminal inventory" if self._phase == "checking" else "terminal cleanup and exit"
            )
            self._phase = "failed"
            failure = CodexOutcomeUnknown(f"Could not confirm Codex {stage}")
            if lost_ack is not None:
                failure.cleanup_failure = exc
                raise failure from lost_ack
            raise failure from exc
        self._phase = "closed"
        if lost_ack is not None:
            raise CodexCleanExitUnacknowledged(
                "Codex exited without terminals but its cleanup reply was lost"
            ) from lost_ack

    async def aclose(self) -> None:
        """Release the SSH process and both stream readers after completion or interruption."""
        if self._close_task is None:
            if self._phase == "closed":
                return
            self._phase = "aborting"
            self._close_task = asyncio.create_task(self._abort())
        cancelled: asyncio.CancelledError | None = None
        while not self._close_task.done():
            try:
                await asyncio.wait((self._close_task,))
            except asyncio.CancelledError as exc:
                cancelled = cancelled or exc
        if cancelled is not None:
            raise cancelled from self._close_task.exception()
        self._close_task.result()

    async def _abort(self) -> None:
        self._process.close()
        for reader in (self._reader, self._stderr):
            reader.cancel()
        await asyncio.gather(self._reader, self._stderr, return_exceptions=True)
        async with asyncio.timeout(PROCESS_CLOSE_TIMEOUT_S):
            await self._process.wait_closed()
        self._phase = "closed"

    def _check_reader(self) -> None:
        if self._reader.done():
            self._reader.result()
            raise CodexThreadError("Codex stdout closed before the operation completed")

    async def _wait(self, result: asyncio.Future[_T]) -> _T:
        await asyncio.wait((self._reader, result), return_when=asyncio.FIRST_COMPLETED)
        if result.done() and not result.cancelled() and (error := result.exception()) is not None:
            raise error
        self._check_reader()
        return result.result()

    async def _write(self, frame: dict[str, Any]) -> None:
        self._process.stdin.write(json.dumps(frame, separators=(",", ":")).encode() + b"\n")
        await self._process.stdin.drain()

    async def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self._check_reader()
        self._request_id += 1
        reply = asyncio.get_running_loop().create_future()
        self._reply = reply
        try:
            await self._write({"method": method, "id": self._request_id, "params": params})
            return await self._wait(reply)
        finally:
            self._reply = None
            reply.cancel()

    async def _receive(self) -> None:
        try:
            async for frame in _frames(self._process.stdout):
                if "method" in frame:
                    if "id" in frame:
                        await self._write(
                            {
                                "id": frame["id"],
                                "error": {"code": -32601, "message": "Unsupported server request"},
                            }
                        )
                        raise CodexThreadError(
                            "Codex requested an unsupported interactive operation"
                        )
                    self._notify(frame["method"], frame.get("params", {}))
                    continue
                if (
                    type(frame.get("id")) is not int
                    or frame["id"] != self._request_id
                    or self._reply is None
                    or self._reply.done()
                ):
                    raise CodexThreadError(
                        "Codex JSON-RPC response ID does not match the pending request"
                    )
                if "error" in frame:
                    code = frame["error"].get("code")
                    if type(code) is not int or "result" in frame:
                        raise CodexThreadError("Malformed Codex JSON-RPC error response")
                    self._reply.set_exception(CodexRequestRejected(code))
                    continue
                if not isinstance(frame.get("result"), dict):
                    raise CodexThreadError("Codex JSON-RPC response lacks a result object")
                if self._turn is not None:
                    ack = _Turn.model_validate(frame["result"].get("turn"))
                    self._turn.observe(ack.id)
                    self._turn.acknowledged_id = ack.id
                    for item, started_at, ended_at in self._turn.early_items:
                        self._record_item(item, started_at, ended_at)
                    self._turn.early_items.clear()
                self._reply.set_result(frame["result"])
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
            raise CodexThreadError("Malformed Codex app-server protocol frame") from exc
        if self._phase != "closing":
            raise _PeerEof("Codex stdout ended before the operation was acknowledged")

    def _notify(self, method: object, params: object) -> None:
        if not isinstance(method, str) or not isinstance(params, dict):
            raise CodexThreadError("Malformed Codex notification")
        if method not in ("turn/started", "turn/completed", "item/started", "item/completed"):
            return
        active = self._turn
        if active is None or active.done.done():
            raise CodexThreadError("Unexpected Codex event outside an active turn")
        if method.startswith("turn/"):
            event = _TurnEvent.model_validate(params)
            self._match_thread(event.threadId)
            active.observe(event.turn.id)
            if method == "turn/started":
                active.started_at = now_iso()
            else:
                active.done.set_result(event.turn)
            return
        item_event = _ItemEvent.model_validate(params)
        self._match_thread(item_event.threadId)
        active.observe(item_event.turnId)
        item = item_event.item
        if item.id in active.completed_items:
            raise CodexThreadError("Codex repeated an already completed item")
        received_at = now_iso()
        if method == "item/started":
            active.open_items.setdefault(item.id, received_at)
        else:
            started_at = active.open_items.pop(item.id, active.started_at)
            active.completed_items.add(item.id)
            if active.acknowledged_id is not None:
                self._record_item(item, started_at, received_at)
            else:
                active.early_bytes += len(item.model_dump_json().encode())
                if active.early_bytes > _FRAME_LIMIT:
                    raise CodexOutcomeUnknown("Too many unacknowledged Codex item bytes")
                active.early_items.append((item, started_at, received_at))

    def _record_item(self, item: _Item, started_at: str, ended_at: str) -> None:
        try:
            self._record_step(item.model_dump(), started_at, ended_at)
        except Exception as exc:
            # Provider items and validation inputs can contain private user data.
            raise CodexThreadError(
                f"The host could not record a Codex trace item ({type(exc).__name__})"
            ) from None

    def _match_thread(self, thread_id: str) -> None:
        if thread_id != self._thread_id:
            raise CodexOutcomeUnknown("Codex event belongs to a different thread")
