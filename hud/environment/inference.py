"""Session-owned inference command and its single waiting HTTP handler."""

from __future__ import annotations

import asyncio
import base64
import errno
import hashlib
import selectors
import socket
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from hud.capabilities.inference import (
    BODY_LIMIT,
    CHUNK_SIZE,
    OUTPUT_LIMIT,
    PROTOCOL_VERSION,
    InferenceWait,
)
from hud.capabilities.ssh import SSH_SESSION_CLOSE_TIMEOUT_S, SSHClient
from hud.utils.process import join_cleanup

if TYPE_CHECKING:
    import http.client
    from collections.abc import Generator

    import asyncssh

    from hud.capabilities.base import Capability

    from .egress import ConnectionRelay


class WaitingRelay:
    """Synchronize the threaded HTTP relay with the session's asynchronous control loop."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._caller: socket.socket | None = None
        self._upstream: socket.socket | None = None
        self._submitting = False
        self._request_id: str | None = None
        self._reply: tuple[int, bytearray] | None = None
        self._flushed = False
        self._closed = False
        self._disconnected = False
        self._queued = False
        self.detached = False

    def begin(self, caller: socket.socket) -> bool:
        """Reserve the caller before submission, allowing one immediate follow-up."""
        with self._condition:
            # advance() releases the previous socket before the queued handler wakes.
            if self._queued:
                return False
            if self._caller is not None:
                if self._reply is None:
                    return False
                self._queued = True
                try:
                    self._condition.wait_for(lambda: self._caller is None or self._closed)
                finally:
                    self._queued = False
            if self._closed:
                return False
            self._caller = caller
            return True

    @contextmanager
    def submission(self, connection: http.client.HTTPConnection) -> Generator[None, None, None]:
        """Own the upstream leg until the private receipt has been consumed."""
        with self._condition:
            if self._closed:
                raise ConnectionAbortedError
            self._submitting = True
        try:
            with self._condition:
                self._check()
            connection.connect()
            with self._condition:
                self._check()
                assert connection.sock is not None
                connection.sock.settimeout(300)
                self._upstream = connection.sock
            yield
        finally:
            try:
                connection.close()
            finally:
                with self._condition:
                    self._upstream = None
                    self._submitting = False
                    self._condition.notify_all()

    def join_submission(self) -> None:
        with self._condition:
            if not self._condition.wait_for(lambda: not self._submitting, timeout=10):
                raise TimeoutError("Inference submission did not stop within 10 seconds")

    def _check(self) -> None:
        if self._disconnected:
            raise ConnectionAbortedError("inference caller disconnected or pipelined a request")
        if self._closed:
            raise RuntimeError("inference relay closed")
        if (
            self._caller is None
            or (self._request_id is None and not self._submitting)
            or self._flushed
        ):
            return
        with selectors.DefaultSelector() as selector:
            selector.register(self._caller, selectors.EVENT_READ)
            if selector.select(0):
                self._disconnected = True
                self.close()
                raise ConnectionAbortedError("inference caller disconnected or pipelined a request")

    def request_id(self) -> str | None:
        with self._condition:
            self._check()
            return self._request_id

    def receive(self, request_id: str) -> tuple[int, bytearray] | None:
        """Block the original request handler after its upstream connection closes."""
        with self._condition:
            self._request_id = request_id
            self._condition.wait_for(lambda: self._reply is not None or self._closed)
            return None if self._closed else self._reply

    def flushed(self) -> None:
        with self._condition:
            self._flushed = True
            self._condition.notify_all()

    def commit(self, status: int, body: bytearray) -> None:
        with self._condition:
            self._check()
            if self._reply is not None or self._request_id is None:
                raise RuntimeError("inference delivery already committed or no waiter")
            self._reply = status, body
            self._condition.notify_all()
            self._condition.wait_for(lambda: self._flushed or self._closed, timeout=20)
            if not self._flushed:
                self.close()
                raise RuntimeError("inference response delivery failed")

    def advance(self) -> None:
        with self._condition:
            if not self._flushed:
                raise RuntimeError("inference response was not delivered")
            self._caller = None
            self._request_id = None
            self._reply = None
            self._flushed = False
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            for sock in (self._upstream, None if self._flushed else self._caller):
                if sock is None:
                    continue
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError as exc:
                    if exc.errno not in (errno.ENOTCONN, errno.EBADF):
                        raise
            self._condition.notify_all()


def _observe_exit(task: asyncio.Task[int]) -> None:
    """The wait RPC owns command errors. Cancellation only retires the execution."""
    if not task.cancelled():
        task.exception()


class GuardedInference:
    """A single noninteractive process bound to an active environment task."""

    def __init__(self, relay: ConnectionRelay) -> None:
        self.process_id = uuid4()
        self.relay = relay
        self.waiter = WaitingRelay()
        self._stdout = bytearray()
        self._stderr = bytearray()
        self._staged = bytearray()
        self._delivered: InferenceWait | None = None
        self._execution: asyncio.Task[int] | None = None
        self._ssh: SSHClient | None = None
        self._close_task: asyncio.Task[None] | None = None

    async def start(self, capability: Capability, params: dict[str, Any]) -> None:
        command = params.get("command")
        if type(params.get("version")) is not int or params["version"] != PROTOCOL_VERSION:
            raise ValueError("unsupported inference protocol version")
        if not isinstance(command, str) or not command.strip() or "\x00" in command:
            raise ValueError("inference command must be nonempty")
        ssh = await SSHClient.connect(capability)
        try:
            self.relay.waiter = self.waiter
            process = await ssh.create_process(command, connections=[self.relay.connection])
            process.stdin.write_eof()
            self._ssh = ssh
            self._execution = asyncio.create_task(self._run(process))
        except BaseException:
            self.waiter.close()
            self.relay.waiter = None
            await ssh.close()
            raise

    async def _run(self, process: asyncssh.SSHClientProcess[bytes]) -> int:
        async def drain(reader: asyncssh.SSHReader[bytes], target: bytearray) -> None:
            while chunk := await reader.read(65536):
                if len(target) + len(chunk) > OUTPUT_LIMIT:
                    raise OverflowError("inference process exceeded output limit")
                target.extend(chunk)

        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(drain(process.stdout, self._stdout))
                group.create_task(drain(process.stderr, self._stderr))
                await process.wait_closed()
            if process.exit_status is None or process.exit_status < 0:
                raise RuntimeError("inference process ended without an exit status")
            return process.exit_status
        except* OverflowError as errors:
            raise RuntimeError("inference process output exceeded 1 MiB per stream") from errors
        finally:
            process.close()

    def _cursor(self) -> InferenceWait | None:
        request_id = self.waiter.request_id()
        if request_id is None:
            return None
        return InferenceWait(
            process_id=self.process_id,
            request_id=request_id,
            stdout_bytes=len(self._stdout),
            stderr_bytes=len(self._stderr),
        )

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        task = self._execution
        if task is None:
            raise RuntimeError("inference process unavailable")
        if method == "advance":
            if self._delivered is None or self._delivered != InferenceWait.model_validate(params):
                raise RuntimeError("inference response does not match delivery")
            self.waiter.advance()
            self._delivered = None
            return {}
        if self._delivered is not None:
            raise RuntimeError("advance the delivered inference response first")
        if self.waiter.detached != (method == "resume"):
            raise RuntimeError("inference process attachment mismatch")
        if method == "wait":
            if params.get("process_id") != str(self.process_id):
                raise RuntimeError("wrong inference process")
            if self._cursor() is None and not task.done():
                await asyncio.wait([task], timeout=0.05)
            cursor = self._cursor()
            if cursor is not None:
                if task.done():
                    raise RuntimeError("inference caller exited before delivery")
                return cursor.model_dump(mode="json")
            if not task.done():
                return {}
            return {
                "process_id": str(self.process_id),
                "exit_status": task.result(),
                "stdout": base64.b64encode(self._stdout).decode("ascii"),
                "stderr": base64.b64encode(self._stderr).decode("ascii"),
            }

        cursor = InferenceWait.model_validate(params.get("wait", params))
        if task.done() or cursor != self._cursor():
            raise RuntimeError("inference waiter or process output changed")
        if method in ("detach", "resume"):
            if self._staged:
                raise RuntimeError("cannot detach during delivery")
            self.waiter.detached = method == "detach"
        elif method == "stage":
            offset, data = params.get("offset"), params.get("data")
            if type(offset) is not int or offset != len(self._staged):
                raise ValueError("inference response chunk out of order")
            if not isinstance(data, str) or len(data) > 4 * ((CHUNK_SIZE + 2) // 3):
                raise ValueError("invalid inference chunk encoding")
            chunk = base64.b64decode(data, validate=True)
            if not 0 < len(chunk) <= CHUNK_SIZE or offset + len(chunk) > BODY_LIMIT:
                raise ValueError("invalid inference response size")
            self._staged.extend(chunk)
        elif method == "commit":
            status, length = params.get("status"), params.get("length")
            if (
                type(status) is not int
                or (status != 200 and not 400 <= status <= 599)
                or type(length) is not int
                or length != len(self._staged)
                or not length
                or params.get("sha256") != hashlib.sha256(self._staged).hexdigest()
            ):
                raise ValueError("invalid inference commit")
            await asyncio.to_thread(self.waiter.commit, status, self._staged)
            self._staged = bytearray()
            self._delivered = cursor
        else:
            raise ValueError("unknown inference method")
        return {}

    async def close(self) -> None:
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await join_cleanup(self._close_task)

    async def _close(self) -> None:
        try:
            try:
                self.waiter.close()
                if self._execution is not None:
                    self._execution.cancel()
                    _, pending = await asyncio.wait(
                        (self._execution,), timeout=SSH_SESSION_CLOSE_TIMEOUT_S
                    )
                    if pending:
                        self._execution.add_done_callback(_observe_exit)
                        raise TimeoutError("Inference process did not stop before SSH shutdown")
                    _observe_exit(self._execution)
            finally:
                if self._ssh is not None:
                    await self._ssh.close()
        finally:
            try:
                await asyncio.to_thread(self.waiter.join_submission)
            finally:
                self.relay.waiter = None
