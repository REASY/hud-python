"""Controller connections bound to one process: only that process reaches them.

A control session hands the environment a ``Connection``; the workspace serves it
behind a credential-owning relay that only the process it was requested for may
connect to. The guard that enforces this has one
backend per kernel facility (seccomp user notification, ptrace), each held to
the same table; the served workspace is the sandbox-lane scenario.
"""

from __future__ import annotations

import asyncio
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import pytest

from hud import Environment, Task
from hud.capabilities import Connection, SSHClient
from hud.clients import HudClient, HudProtocolError, InferenceWait, ProcessExit, connect
from hud.environment import process_guard
from hud.environment.egress import ANY_HOST, BRIDGE_PORT, Peer
from hud.environment.inference import WaitingRelay
from hud.environment.process_guard import ProcessConnectionGuard, process_connections_supported
from hud.runtime import LocalRuntime
from tests.conftest import eventually

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator

pytestmark = pytest.mark.skipif(
    not process_connections_supported(), reason="process connection guards are unavailable"
)

ECHO = Task(env="sessions", id="echo")


class Recorded(BaseHTTPRequestHandler):
    """Answers ``ok`` and records the Authorization header it was sent."""

    authorizations: list[str | None]

    def do_GET(self) -> None:
        self.authorizations.append(self.headers.get("Authorization"))
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def do_POST(self) -> None:
        assert self.rfile.read(int(self.headers["Content-Length"])) == b"{}"
        self.authorizations.append(self.headers.get("Authorization"))
        self.send_response(202)
        self.send_header("Content-Length", "0")
        self.send_header("X-HUD-Parked-Request", f"request-{len(self.authorizations)}")
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass


@contextmanager
def upstream() -> Generator[tuple[int, list[str | None]]]:
    authorizations: list[str | None] = []
    handler = type("Upstream", (Recorded,), {"authorizations": authorizations})
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], authorizations
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def fetch(url: str) -> str:
    return (
        "import urllib.request;"
        f"request=urllib.request.Request({url!r},headers={{'Authorization':'Bearer visible'}});"
        "print(urllib.request.urlopen(request,timeout=5).read().decode())"
    )


def threaded_fetch(url: str) -> str:
    return (
        "import threading,urllib.request;"
        "result=[];"
        "thread=threading.Thread(target=lambda:result.append("
        f"urllib.request.urlopen({url!r},timeout=5).read().decode()));"
        "thread.start();thread.join();print(result[0])"
    )


def direct_fetch(host: str, port: int, source_address: str = "None") -> str:
    """Fetch ``port`` on ``host`` directly, from ``source_address`` (Python source)."""
    return (
        "import http.client,socket;"
        f"c=http.client.HTTPConnection({host},{port},timeout=5,source_address={source_address});"
        "c.request('GET','/');print(c.getresponse().read().decode())"
    )


MSG_FASTOPEN = 0x20000000


def fast_open_fetch(send: str, host: str, port: int) -> str:
    """Fetch ``host:port`` over a socket that ``send`` opens with TCP Fast Open."""
    return (
        "import socket;"
        f"address=(socket.gethostbyname({host!r}),{port});"
        "request=b'GET / HTTP/1.1\\r\\nHost: relay\\r\\nConnection: close\\r\\n\\r\\n';"
        f"s=socket.socket();{send};"
        "print(s.recv(65536).decode())"
    )


def in_a_child(source: str) -> str:
    """Run ``source`` in a child process; print the child's exit status."""
    return (
        f"import subprocess,sys;print(subprocess.run([sys.executable,'-c',{source!r}]).returncode)"
    )


@contextmanager
def guard_directory() -> Generator[Path]:
    """Outside the pytest tmp dir: the guard's unix socket path caps near 104 bytes."""
    directory = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        yield directory / "guard"
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def backend_works(backend: str) -> bool:
    return (
        sys.platform == "linux"
        and subprocess.run(
            [sys.executable, process_guard.__file__, "--probe", backend],
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


@pytest.mark.e2e
@pytest.mark.sandbox
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param(
            name,
            marks=pytest.mark.skipif(not backend_works(name), reason=f"no {name} guard backend"),
        )
        for name in ("notify", "ptrace")
    ],
)
async def test_only_the_guarded_process_reaches_its_protected_destination(
    backend: Literal["notify", "ptrace"],
) -> None:
    with upstream() as (protected, _), upstream() as (ordinary, _):
        protected_url = f"http://127.0.0.1:{protected}"
        child = (
            "import subprocess,sys,threading,urllib.request;"
            f"print(urllib.request.urlopen({protected_url!r},timeout=5).read().decode());"
            f"exec({threaded_fetch(protected_url)!r});"
            f"blocked=subprocess.run([sys.executable,'-c',{fetch(protected_url)!r}]);"
            "print(f'descendant={blocked.returncode}',flush=True);"
            f"permitted=subprocess.run([sys.executable,'-c',{fetch(f'http://127.0.0.1:{ordinary}')!r}]);"
            "print(f'ordinary={permitted.returncode}')"
        )
        target = ("127.0.0.1", protected)
        with guard_directory() as directory:
            guard = ProcessConnectionGuard(directory, {target}, {target}, backend=backend)
            guard.start()
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                str(guard.helper_path),
                "--backend",
                backend,
                str(guard.socket_path),
                "--",
                sys.executable,
                "-c",
                child,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                await guard.wait_ready()
                stdout, stderr = await asyncio.wait_for(process.communicate(), 20)
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
                guard.close()

    assert process.returncode == 0, stderr.decode(errors="replace")
    lines = stdout.decode().splitlines()
    assert lines[:2] == ["ok", "ok"]
    assert lines[2] != "descendant=0"
    assert lines[3:] == ["ok", "ordinary=0"]


def python(source: str) -> str:
    """A session command running ``source`` on the image's interpreter."""
    return f"exec python3 -c {shlex.quote(source)}"


IO_URING_DENIED = (
    "import ctypes,errno,sys;"
    "libc=ctypes.CDLL(None,use_errno=True);"
    "result=libc.syscall(425,0,None);"
    "sys.exit(0 if result == -1 and ctypes.get_errno() == errno.EPERM else 1)"
)


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_only_the_bound_session_process_reaches_a_controller_connection(
    tmp_path: Path,
) -> None:
    with (
        upstream() as (protected, protected_seen),
        upstream() as (neighbouring, neighbouring_seen),
        upstream() as (ordinary, ordinary_seen),
    ):
        connection = Connection(
            name="inference",
            capability="ssh",
            url=f"http://127.0.0.1:{protected}",
            headers={"Authorization": "Bearer scoped-runtime-token"},
        )
        # A second connection's relay shares the port on another loopback address;
        # the bound process must not reach it.
        neighbour = Connection(
            name="neighbour",
            capability="ssh",
            url=f"http://127.0.0.1:{neighbouring}",
            headers={"Authorization": "Bearer neighbour-runtime-token"},
        )
        url = connection.client_url
        relay = f"socket.gethostbyname({connection.host!r})"
        env = Environment("process-connection")
        env.workspace(
            tmp_path / "root",
            peers=(Peer("ordinary.hud.invalid", 80, target=("127.0.0.1", ordinary)),),
            allowed_hosts={ANY_HOST},
            require_isolation=True,
            track_files=False,
        )
        cases = {
            "unbound": (fetch(url), False),
            "bound": (fetch(url), True),
            "bound-thread": (threaded_fetch(url), True),
            "bound-descendant": (in_a_child(fetch(url)), True),
            "bound-descendant-by-mapped-address": (
                in_a_child(direct_fetch(f"'::ffff:'+{relay}", connection.port)),
                True,
            ),
            "bound-descendant-through-the-proxy": (
                in_a_child(
                    "import http.client,sys;"
                    f"c=http.client.HTTPConnection('127.0.0.1',{BRIDGE_PORT},timeout=5);"
                    f"c.request('GET',{url!r});r=c.getresponse();"
                    "sys.exit(0 if r.status==200 and r.read()==b'ok' else 9)"
                ),
                True,
            ),
            "bound-io-uring": (IO_URING_DENIED, True),
            "bound-ordinary-peer": (fetch("http://ordinary.hud.invalid"), True),
            "unbound-ordinary-peer": (fetch("http://ordinary.hud.invalid"), False),
            "unbound-by-unspecified-address": (direct_fetch("'0.0.0.0'", connection.port), False),
            "unbound-by-unspecified-address-from-the-relay-address": (
                direct_fetch("'0.0.0.0'", connection.port, f"({relay},0)"),
                False,
            ),
            "unbound-by-unspecified-ipv6-address-from-the-mapped-relay-address": (
                direct_fetch("'::'", connection.port, f"('::ffff:'+{relay},0)"),
                False,
            ),
            "unbound-by-fast-open-sendto": (
                fast_open_fetch(
                    f"s.sendto(request,{MSG_FASTOPEN},address)", connection.host, connection.port
                ),
                False,
            ),
            "unbound-by-fast-open-sendmsg": (
                fast_open_fetch(
                    f"s.sendmsg([request],[],{MSG_FASTOPEN},address)",
                    connection.host,
                    connection.port,
                ),
                False,
            ),
        }
        results: dict[str, tuple[int | None, str]] = {}
        async with (
            LocalRuntime(env)(Task(env=env.name, id="test")) as runtime,
            connect(runtime) as client,
        ):
            await client.bind((connection, neighbour))
            ssh = cast("SSHClient", await client.open("ssh"))
            advertised = ssh.capability.params["process_connections"]
            for case, (source, bound) in cases.items():
                process = await ssh.create_process(
                    python(source), connections=(connection,) if bound else ()
                )
                completed = await process.wait()
                results[case] = (completed.returncode, cast("bytes", completed.stdout).decode())

    assert advertised is True
    for case in (
        "unbound",
        "unbound-by-unspecified-address",
        "unbound-by-unspecified-address-from-the-relay-address",
        "unbound-by-unspecified-ipv6-address-from-the-mapped-relay-address",
        "unbound-by-fast-open-sendto",
        "unbound-by-fast-open-sendmsg",
    ):
        assert results[case][0] != 0, case
    assert results["bound"] == results["bound-thread"] == (0, "ok\n")
    for case in (
        "bound-descendant",
        "bound-descendant-by-mapped-address",
        "bound-descendant-through-the-proxy",
    ):
        assert results[case][0] == 0 and results[case][1].splitlines()[-1] != "0", case
    assert results["bound-io-uring"][0] == 0
    assert results["bound-ordinary-peer"] == results["unbound-ordinary-peer"] == (0, "ok\n")
    assert protected_seen == ["Bearer scoped-runtime-token"] * 2
    assert neighbouring_seen == []
    assert ordinary_seen == ["Bearer visible"] * 2


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_a_connection_bound_into_a_running_sandbox_reaches_its_upstream(
    tmp_path: Path,
) -> None:
    with upstream() as (port, seen):
        connection = Connection(
            name="inference",
            capability="ssh",
            url=f"http://127.0.0.1:{port}",
            headers={"Authorization": "Bearer late-token"},
        )
        env = Environment("process-connection")
        env.workspace(
            tmp_path / "root", allowed_hosts={ANY_HOST}, require_isolation=True, track_files=False
        )
        async with (
            LocalRuntime(env)(Task(env=env.name, id="test")) as runtime,
            connect(runtime) as first,
        ):
            await cast("SSHClient", await first.open("ssh")).run("true", check=True)
            async with connect(runtime) as later:
                await later.bind((connection,))
                ssh = cast("SSHClient", await later.open("ssh"))
                process = await ssh.create_process(
                    python(fetch(connection.client_url)), connections=(connection,)
                )
                completed = await process.wait()

    assert (completed.returncode, cast("bytes", completed.stdout).decode()) == (0, "ok\n")
    assert seen == ["Bearer late-token"]


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_a_bound_session_runs_as_the_shell_uid_and_still_reaches_its_connection(
    tmp_path: Path,
) -> None:
    with upstream() as (port, seen):
        connection = Connection(
            name="inference",
            capability="ssh",
            url=f"http://127.0.0.1:{port}",
            headers={"Authorization": "Bearer dropped-token"},
        )
        env = Environment("process-connection")
        env.workspace(
            tmp_path / "root",
            allowed_hosts={ANY_HOST},
            require_isolation=True,
            track_files=False,
            shell_uid=1000,
            shell_gid=2000,
        )
        async with (
            LocalRuntime(env)(Task(env=env.name, id="test")) as runtime,
            connect(runtime) as client,
        ):
            await client.bind((connection,))
            ssh = cast("SSHClient", await client.open("ssh"))
            process = await ssh.create_process(
                "echo $(id -u) $(id -g) $(id -G); grep NoNewPrivs /proc/self/status; "
                + python(fetch(connection.client_url)),
                connections=(connection,),
            )
            completed = await process.wait()

    identity, no_new_privs, fetched = cast("bytes", completed.stdout).decode().splitlines()
    assert (completed.returncode, identity, fetched) == (0, "1000 2000 2000", "ok")
    assert no_new_privs.split() == ["NoNewPrivs:", "1"]
    assert seen == ["Bearer dropped-token"]


@pytest.mark.e2e
@pytest.mark.sandbox
async def test_a_later_session_cannot_launch_against_a_released_connection(
    tmp_path: Path,
) -> None:
    with upstream() as (protected, _):
        connection = Connection(
            name="inference",
            capability="ssh",
            url=f"http://127.0.0.1:{protected}",
            headers={"Authorization": "Bearer scoped-runtime-token"},
        )
        env = Environment("process-connection")
        env.workspace(
            tmp_path / "root", allowed_hosts={ANY_HOST}, require_isolation=True, track_files=False
        )
        async with LocalRuntime(env)(Task(env=env.name, id="test")) as runtime:
            async with connect(runtime) as first:
                await first.bind((connection,))
                ssh = cast("SSHClient", await first.open("ssh"))
                bound = await ssh.create_process(
                    python(fetch(connection.client_url)), connections=(connection,)
                )
                first_status = (await bound.wait()).returncode
            async with connect(runtime) as later:
                ssh = cast("SSHClient", await later.open("ssh"))
                stale = await ssh.create_process(
                    python(fetch(connection.client_url)), connections=(connection,)
                )
                result = await stale.wait()

    assert first_status == 0
    assert result.returncode == 1


def echo_env() -> Environment:
    env = Environment("sessions")

    @env.template()
    async def echo(tag: str):
        yield f"go {tag}"
        yield {"score": 1.0, "tag": tag}

    return env


def inference(token: str) -> Connection:
    return Connection(
        name="inference",
        capability="ssh",
        url="https://inference.hud.so",
        headers={"Authorization": f"Bearer {token}"},
    )


async def resolved_names(client: HudClient) -> list[str]:
    """The names a session of ``client`` resolves through its ``/etc/hosts``."""
    ssh = cast("SSHClient", await client.open("ssh"))
    hosts = str((await ssh.run("cat /etc/hosts", check=True)).stdout)
    return [name for line in hosts.splitlines() for name in line.split()[1:]]


async def a_finished_session_releases_its_connection(env: Environment, root: Path) -> None:
    env.workspace(root, network=False)
    async with LocalRuntime(env)(ECHO) as runtime:
        async with connect(runtime) as first:
            await first.bind([inference("first")])
            await first.start_task("echo", {"tag": "a"})
            await first.grade({"answer": "x"})
        async with connect(runtime) as second:
            await second.bind([inference("rotated")])
            await second.start_task("echo", {"tag": "b"})
            names = await resolved_names(second)
            assert names.count(inference("rotated").host) == 1
            assert (await second.grade({"answer": "x"}))["tag"] == "b"


async def a_live_session_keeps_its_connection_name(env: Environment, root: Path) -> None:
    env.workspace(root, network=False)
    async with LocalRuntime(env)(ECHO) as runtime, connect(runtime) as first:
        await first.bind([inference("a")])
        async with connect(runtime) as second:
            with pytest.raises(HudProtocolError, match="bound to another control session"):
                await second.bind([inference("b")])


@pytest.mark.e2e
@pytest.mark.sandbox
@pytest.mark.parametrize(
    "scenario",
    [
        a_finished_session_releases_its_connection,
        a_live_session_keeps_its_connection_name,
    ],
)
async def test_a_sessions_workspace_bindings_end_with_the_session(
    tmp_path: Path, scenario: Callable[[Environment, Path], Awaitable[None]]
) -> None:
    await scenario(echo_env(), tmp_path / "root")


async def test_advance_reserves_the_queued_inference_caller() -> None:
    """The next HTTP handler retains its place even before its thread wakes up."""
    relay = WaitingRelay()
    first, peer = socket.socketpair()
    left, right = socket.socketpair()
    late, other = socket.socketpair()
    with first, peer, left, right, late, other, ThreadPoolExecutor(max_workers=2) as workers:
        try:
            assert relay.begin(first)

            def deliver() -> None:
                assert relay.receive("first") == (200, b"{}")
                relay.flushed()

            handler = workers.submit(deliver)
            await eventually(lambda: relay.request_id() == "first")
            relay.commit(200, bytearray(b"{}"))
            handler.result(timeout=5)

            # One refusal proves the other caller already reserved the follow-up.
            rejected, queued = wait(
                [workers.submit(relay.begin, sock) for sock in (left, right)],
                return_when=FIRST_COMPLETED,
                timeout=5,
            )
            assert len(rejected) == 1
            assert not rejected.pop().result()
            relay.advance()
            assert not relay.begin(late)
            assert queued.pop().result(timeout=5)
        finally:
            relay.close()


@pytest.mark.e2e
@pytest.mark.sandbox(rootless=True)
async def test_parked_inference_process_preserves_caller_and_rotates_binding(
    tmp_path: Path,
) -> None:
    env = echo_env()
    env.workspace(tmp_path / "root", network=False, require_isolation=True)
    with upstream() as (port, grants):

        def binding(token: str) -> Connection:
            return Connection(
                "inference", "ssh", f"http://127.0.0.1:{port}", {"Authorization": token}
            )

        command = python(f"""
import http.client, os, sys
from pathlib import Path
client = http.client.HTTPConnection({binding("first").host!r}, timeout=10)
client.request('POST', '/v1/chat/completions', b'{{}}', {{"X-HUD-Parked-Request": "forged"}})
assert client.getresponse().status == 400
print(os.getpid(), flush=True)
for i in range(2):
    client.request('POST', '/v1/chat/completions', b'{{}}')
    if i:
        Path("queued").touch()
    response = client.getresponse()
    print(os.getpid(), response.status, len(response.read()), flush=True)
    print(i, file=sys.stderr, flush=True)
""")
        async with asyncio.timeout(30), LocalRuntime(env)(ECHO) as runtime:
            async with connect(runtime) as first:
                await first.bind([binding("first")])
                assert first.manifest is not None
                session = first.manifest.session_id
                await first.start_task("echo", {"tag": "a"})
                process = first.inference_process
                identifier = await process.start(command)
                wait = await process.wait(identifier)
                assert isinstance(wait, InferenceWait), wait
                assert wait.request_id == "request-1"
                with pytest.raises(HudProtocolError, match="detach"):
                    await first.bind([binding("second")])
                await process.detach(wait)
            async with connect(runtime) as second:
                await second.hello(session, connections=[binding("second")])
                process = second.inference_process
                await process.resume(wait)
                with pytest.raises(ValueError, match="HTTP 200"):
                    await process.deliver(wait, status=202, body=b"{}")
                await process.deliver(wait, status=200, body=b"x" * 262145)
                await eventually((tmp_path / "root" / "queued").exists)
                assert grants == ["first"]
                await process.advance(wait)
                later = await process.wait(identifier)
                assert isinstance(later, InferenceWait)
                assert later.request_id == "request-2"
                await process.deliver(later, status=429, body=b"{}")
                await process.advance(later)
                result = await process.wait(identifier)
                assert isinstance(result, ProcessExit)
                assert result.exit_status == 0
                pid, a, b = result.stdout.splitlines()
                assert a == pid + b" 200 262145"
                assert b == pid + b" 429 2"
                assert result.stderr == b"0\n1\n"
                assert grants == ["first", "second"]
                assert (await second.grade({"answer": "x"}))["tag"] == "a"


@pytest.mark.e2e
@pytest.mark.sandbox(rootless=True)
@pytest.mark.parametrize(
    "outcome", ["cancel", "disconnect", "caller_timeout", "max_body", "concurrent"]
)
async def test_waiting_inference_requires_the_original_caller(tmp_path: Path, outcome: str) -> None:
    env = echo_env()
    env.workspace(tmp_path / "root", network=False, require_isolation=True)
    with upstream() as (port, grants):
        connection = Connection(
            "inference", "ssh", f"http://127.0.0.1:{port}", {"Authorization": "single"}
        )
        timeout = 1 if outcome == "caller_timeout" else 20
        command = python(f"""
import http.client, time
from pathlib import Path

def submit():
    client = http.client.HTTPConnection({connection.host!r}, timeout={timeout})
    client.request("POST","/v1/chat/completions",b"{{}}")
    return client

client = submit()
if {outcome!r} == "concurrent":
    while not Path("ready").exists():
        time.sleep(0.01)
    assert submit().getresponse().status == 409
    Path("rejected").touch()
try:
    response = client.getresponse()
    print(len(response.read()))
except TimeoutError:
    client.close()
    Path("timed-out").touch()
    time.sleep(10)
""")
        async with asyncio.timeout(35), LocalRuntime(env)(ECHO) as runtime:
            async with connect(runtime) as first:
                process = first.inference_process
                with pytest.raises(HudProtocolError, match="active task"):
                    await process.start("exit 1")
                await first.bind([connection])
                assert first.manifest is not None
                session = first.manifest.session_id
                await first.start_task("echo", {"tag": "a"})
                identifier = await process.start(command)
                wait = await process.wait(identifier)
                assert isinstance(wait, InferenceWait)
                with pytest.raises(HudProtocolError, match="already active"):
                    await process.start(command)
                with pytest.raises(HudProtocolError, match="before grading"):
                    await first.grade({"answer": "x"})
                mismatch = wait.model_copy(update={"request_id": "wrong-request"})
                with pytest.raises(HudProtocolError, match="waiter"):
                    await process.detach(mismatch)
                with pytest.raises(HudProtocolError, match="waiter"):
                    await process.deliver(mismatch, status=200, body=b"{}")
                if outcome == "max_body":
                    body = b"{}" + b" " * (16 * 1024 * 1024 - 2)
                    with pytest.raises(ValueError, match="16 MiB"):
                        await process.deliver(wait, status=200, body=body + b" ")
                    await process.deliver(wait, status=200, body=body)
                    with pytest.raises(HudProtocolError, match="advance"):
                        await process.deliver(wait, status=200, body=b"{}")
                    await process.advance(wait)
                    result = await process.wait(identifier)
                    assert isinstance(result, ProcessExit)
                    assert result.stdout == b"16777216\n"
                elif outcome == "concurrent":
                    (tmp_path / "root" / "ready").touch()
                    await eventually((tmp_path / "root" / "rejected").exists)
                    await process.deliver(wait, status=200, body=b"{}")
                    await process.advance(wait)
                    result = await process.wait(identifier)
                    assert isinstance(result, ProcessExit)
                    assert result.stdout == b"2\n"
                elif outcome == "caller_timeout":
                    await eventually((tmp_path / "root" / "timed-out").exists)

                    # The filesystem marker can reach us before the relay receives TCP EOF.
                    async def caller_disconnected() -> bool:
                        try:
                            current = await process.wait(identifier)
                        except HudProtocolError as exc:
                            assert "disconnected" in str(exc)
                            return True
                        assert current == wait
                        return False

                    await eventually(caller_disconnected)
                    with pytest.raises(HudProtocolError, match="disconnected"):
                        await process.deliver(wait, status=200, body=b"{}")
                    await process.cancel(identifier)
                elif outcome == "cancel":
                    await process.cancel(identifier)
            async with connect(runtime) as second:
                await second.hello(session, connections=[connection])
                with pytest.raises(HudProtocolError, match="no active inference process"):
                    await second.inference_process.resume(wait)
                assert (await second.grade({"answer": "x"}))["tag"] == "a"
            assert grants == ["single"]


@pytest.mark.e2e
@pytest.mark.sandbox(rootless=True)
@pytest.mark.parametrize("ending", ["cancel", "disconnect", "caller", "poll"])
async def test_cancel_during_inference_submission(tmp_path: Path, ending: str) -> None:
    """Cancellation releases both sockets before the host accepts the request."""
    env = echo_env()
    env.workspace(tmp_path / "root", network=False, require_isolation=True)
    submitted = asyncio.Event()
    closed = asyncio.Event()

    async def hold_receipt(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
            assert await reader.readexactly(2) == b"{}"
            submitted.set()
            assert not await reader.read()
            closed.set()
        finally:
            writer.close()

    async with (
        asyncio.timeout(25),
        await asyncio.start_server(hold_receipt, "127.0.0.1", 0) as server,
    ):
        port = server.sockets[0].getsockname()[1]
        binding = Connection(
            "inference", "ssh", f"http://127.0.0.1:{port}", {"Authorization": "single"}
        )
        command = python(f"""
import http.client
client = http.client.HTTPConnection({binding.host!r})
client.request("POST", "/v1/chat/completions", b"{{}}")
if {ending!r}=="caller":
    import time
    from pathlib import Path
    while not Path("submitted").exists():
        time.sleep(0.01)
    client.close()
    Path("closed").touch()
    time.sleep(10)
else:
    client.getresponse()
""")
        async with LocalRuntime(env)(ECHO) as runtime:
            async with connect(runtime) as client:
                await client.bind([binding])
                assert client.manifest is not None
                session = client.manifest.session_id
                await client.start_task("echo", {"tag": "a"})
                process = client.inference_process
                identifier = await process.start(command)
                await submitted.wait()
                if ending == "caller":
                    (tmp_path / "root" / "submitted").touch()
                    await eventually((tmp_path / "root" / "closed").exists)
                    with pytest.raises(HudProtocolError, match="disconnected"):
                        await asyncio.wait_for(process.wait(identifier), 2)
                    await asyncio.wait_for(closed.wait(), 2)
                    await process.cancel(identifier)
                    return
                if ending == "poll":
                    waiting = asyncio.create_task(process.wait(identifier))
                    await asyncio.sleep(0)
                    await client.close()
                    await asyncio.gather(waiting, return_exceptions=True)
                if ending == "cancel":
                    await process.cancel(identifier)
                    await asyncio.wait_for(closed.wait(), 2)
                    assert (await client.grade({"answer": "x"}))["tag"] == "a"
                    return

            async with connect(runtime) as resumed:
                await resumed.hello(session, connections=[binding])
                await asyncio.wait_for(closed.wait(), 2)
                assert (await resumed.grade({"answer": "x"}))["tag"] == "a"


@pytest.mark.e2e
@pytest.mark.sandbox(rootless=True)
async def test_inference_process_reports_status_and_bounded_output(tmp_path: Path) -> None:
    env = echo_env()
    env.workspace(tmp_path / "root", network=False, require_isolation=True)
    with upstream() as (port, grants):
        connection = Connection(
            "inference", "ssh", f"http://127.0.0.1:{port}", {"Authorization": "single"}
        )
        async with (
            asyncio.timeout(30),
            LocalRuntime(env)(ECHO) as runtime,
            connect(runtime) as client,
        ):
            await client.bind([connection])
            await client.start_task("echo", {"tag": "a"})
            process = client.inference_process
            identifier = await process.start("head -c 1048577 /dev/zero")
            with pytest.raises(HudProtocolError, match="exceeded 1 MiB"):
                await process.wait(identifier)
            await process.cancel(identifier)
            identifier = await process.start(
                "cat; head -c 1048576 /dev/zero; head -c 1048576 /dev/zero >&2; exit 42"
            )
            exit_result = await process.wait(identifier)
            assert isinstance(exit_result, ProcessExit)
            assert exit_result.exit_status == 42
            assert exit_result.stdout == exit_result.stderr == bytes(1048576)
            assert grants == []
            assert (await client.grade({"answer": "x"}))["tag"] == "a"


@pytest.mark.e2e
@pytest.mark.sandbox(rootless=True)
async def test_disconnected_followup_never_reaches_origin(tmp_path: Path) -> None:
    """A client that left the queue cannot spend another inference attempt."""
    env = echo_env()
    root = tmp_path / "root"
    env.workspace(root, network=False, require_isolation=True)
    with upstream() as (port, grants):
        binding = Connection(
            "inference", "ssh", f"http://127.0.0.1:{port}", {"Authorization": "first"}
        )
        command = python(f"""
import http.client, time
from pathlib import Path
client=http.client.HTTPConnection({binding.host!r},timeout=10)
client.request("POST","/v1/chat/completions",b"{{}}")
client.getresponse().read()
client.request("POST","/v1/chat/completions",b"{{}}")
client.close()
Path("gone").touch()
time.sleep(10)
""")
        async with (
            asyncio.timeout(25),
            LocalRuntime(env)(ECHO) as runtime,
            connect(runtime) as client,
        ):
            await client.bind([binding])
            await client.start_task("echo", {"tag": "a"})
            process = client.inference_process
            identifier = await process.start(command)
            cursor = await process.wait(identifier)
            assert isinstance(cursor, InferenceWait)
            await process.deliver(cursor, status=200, body=b"{}")
            await eventually((root / "gone").exists)
            await process.advance(cursor)
            with pytest.raises(HudProtocolError, match="disconnected"):
                await process.wait(identifier)
            await process.cancel(identifier)
            assert grants == ["first"]
