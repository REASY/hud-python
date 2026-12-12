"""Checkpoint-aware Codex over real process-bound workspace SSH and a recording model origin."""

from __future__ import annotations

import asyncio
import json
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from hud.agents import CodexCLIAgent
from hud.agents.codex.checkpoint import (
    CodexCleanExitUnacknowledged,
    CodexOutcomeUnknown,
    CodexRequestRejected,
    CodexThreadError,
    CodexTurnFailed,
    CodexTurnInterrupted,
)
from hud.agents.types import CodexCLIConfig, ToolStep
from hud.capabilities import Connection
from hud.clients import connect
from hud.environment.workspace import Mount
from hud.eval.run import Run
from hud.runtime import LocalRuntime
from tests.conftest import REAL_ENVIRONMENT
from tests.fixtures import clis
from tests.fixtures.environments import workspace_task
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from tests.fixtures.services import FakeServices

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.sandbox(rootless=True),
]


def _reply(text: str) -> Reply:
    item: dict[str, object] = {
        "id": "msg_" + text,
        "role": "assistant",
        "type": "message",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    response = {"id": "resp_" + text, "object": "response", "model": "gpt-5.4"}
    events: list[dict[str, object]] = [
        {
            "type": "response.created",
            "response": {**response, "status": "in_progress", "output": []},
        },
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "content": []}},
        {
            "type": "response.output_text.delta",
            "item_id": item["id"],
            "output_index": 0,
            "content_index": 0,
            "delta": text,
        },
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {
            "type": "response.completed",
            "response": {
                **response,
                "status": "completed",
                "output": [item],
                "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
            },
        },
    ]
    return Reply(
        content_type="text/event-stream",
        stream=[
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events
        ],
    )


@pytest.fixture
def packaged_codex() -> Path:
    package = REAL_ENVIRONMENT.get("HUD_TEST_CODEX_BIN")
    if package is None:
        pytest.skip("set HUD_TEST_CODEX_BIN to the packaged native Codex binary")
    return Path(package).resolve(strict=True)


async def test_packaged_codex_recovers_one_turn_and_rotates_its_inference_connection(
    tmp_path: Path, services: FakeServices, packaged_codex: Path
) -> None:
    services.route("gateway", "POST", "/responses", _reply("first"), _reply("second"))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    task = workspace_task(
        workspace,
        network=False,
        track_files=False,
        require_isolation=True,
        mounts=(Mount("ro", src=str(packaged_codex), dst="/opt/hud-bin/codex"),),
        env=clis.Stub(workspace / ".env", "codex").shell_env(path="/opt/hud-bin:/usr/bin:/bin"),
    )
    agent = CodexCLIAgent(CodexCLIConfig(model="gpt-5.4"))
    async with LocalRuntime(task.env)(task()) as addr, connect(addr) as client:

        def grant(name: str) -> Connection:
            return Connection("inference", "ssh", services.url("gateway"), {"X-Grant": name})

        first = grant("first")
        await client.bind((first,))
        async with Run(client, "task", {}, connections=(first,)) as run:
            thread = await agent.open_thread(run)
            try:
                mark = await thread.turn("First answer")
                assert thread.checkpoint == mark
                assert run.trace.content == "first"
                await thread.quiesce()
            finally:
                await thread.aclose()
            ordinal = len(run.trace.steps)
            await client.bind((grant("second"),))
            run.reattach(client)
            resumed = await agent.open_thread(run, checkpoint=mark)
            try:
                assert len(run.trace.steps) == ordinal == mark.event_position
                next_mark = await resumed.turn("Second answer")
                assert next_mark.thread_id == mark.thread_id
                assert next_mark.turn_id != mark.turn_id
                assert next_mark.event_position > ordinal
                assert run.trace.content == "second"
                await resumed.quiesce()
            finally:
                await resumed.aclose()
        assert run.trace.reward == 1.0
    assert [
        req.headers["x-grant"] for req in services.requests("gateway", "POST", "/responses")
    ] == ["first", "second"]


async def test_packaged_codex_requires_experimental_client_for_terminal_cleanup(
    packaged_codex: Path, tmp_path: Path
) -> None:
    proc = await asyncio.create_subprocess_exec(
        str(packaged_codex),
        "app-server",
        "--listen",
        "stdio://",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={"HOME": str(tmp_path), "CODEX_HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    assert proc.stdin is not None and proc.stdout is not None

    async def reply(request_id: int):
        assert proc.stdout is not None
        while line := await proc.stdout.readline():
            frame = json.loads(line)
            if frame.get("id") == request_id:
                return frame
        raise EOFError("Codex exited before replying")

    try:
        async with asyncio.timeout(10):
            init = {
                "id": 1,
                "method": "initialize",
                "params": {"clientInfo": {"name": "hud-test", "version": "1"}},
            }
            proc.stdin.write(json.dumps(init).encode() + b"\n")
            assert "result" in await reply(1)
            proc.stdin.write(b'{"method":"initialized"}\n')
            clean = {
                "id": 2,
                "method": "thread/backgroundTerminals/clean",
                "params": {"threadId": "unused"},
            }
            proc.stdin.write(json.dumps(clean).encode() + b"\n")
            error = (await reply(2))["error"]
            assert error["code"] == -32600 and "experimentalApi" in error["message"]
            proc.stdin.write_eof()
            assert await proc.wait() == 0
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


_FAULT_SERVER = """
import json, os, pathlib, stat, sys, time

mode = pathlib.Path("mode").read_text()
def send(msg):
    print(json.dumps(msg), flush=True)
turn_count = 0
for line in sys.stdin:
    msg = json.loads(line)
    method = msg["method"]
    if method == "initialized":
        continue
    req = msg["id"]
    def reply(val):
        send({"id": req, "result": val})
    if method == "initialize":
        if not msg["params"]["capabilities"]["experimentalApi"]:
            send({"id":req, "error":{"code":-32600}})
        else:
            reply({})
    elif method in ("thread/start","thread/resume"):
        if mode == "interleaved":
            probe = pathlib.Path(method.replace("/", "-"))
            probe.touch(exist_ok=False)
            with open("file-modes", "a") as modes:
                home = pathlib.Path(os.environ["CODEX_HOME"])
                print(stat.S_IMODE(probe.stat().st_mode),
                      stat.S_IMODE(home.stat().st_mode), file=modes)
        turns = [] if method == "thread/start" else [
            {"id": "wrong" if mode == "bad-history" else "t", "status":"completed"}
        ]
        turn_count = len(turns)
        reply({"thread":{"id":"s","turns":turns}})
    elif method == "turn/start":
        with open("dispatches", "a") as f:
            print(msg["params"]["input"][0]["text"], file=f)
        if mode == "rejected":
            send({"id":req, "error":{"code":-32602, "message":"guest-private-error"}})
            continue
        if mode == "lost-start":
            break
        if mode == "bad-reply-id":
            req += 1
        note = lambda method, params: send({"method":method, "params": {"threadId":"s", **params}})
        turn_count += 1
        turn_id = "t" if turn_count == 1 or mode == "reuse-turn" else "t" + str(turn_count)
        turn = {"id":turn_id, "status":"inProgress"}
        note("turn/started", {"turn": turn})
        item = {"id":"item","type":"commandExecution","command":"true",
                "aggregatedOutput":"done","exitCode":0,"status":"completed"}
        if mode == "repeat-input":
            item = {"id":"item","type":"userMessage","content":msg["params"]["input"]}
        note("item/started", {"turnId":turn_id, "item":item})
        if mode == "early-item-timing":
            inside = {**item, "id":"nested"}
            note("item/started", {"turnId":turn_id,"item":inside})
            note("item/completed", {"turnId":turn_id,"item":inside})
        if mode.startswith("early-item"):
            note("item/completed", {"turnId":turn_id,"item":item})
            if mode == "early-item-lost":
                break
            if mode == "early-item-wrong":
                turn["id"] = "wrong"
        reply({"turn":turn})
        if mode == "lost-completion":
            break
        if mode == "bad-item":
            item["aggregatedOutput"] = {"untrusted":"fixture-private-contents"}
        if mode != "pending-item" and not mode.startswith("early-item"):
            note("item/completed", {"turnId":turn_id, "item":item})
        status = mode if mode in ("failed", "interrupted") else "completed"
        terminal = {"id":"mismatch" if mode=="bad-turn" else turn_id, "status":status}
        note("turn/completed", {"turn":terminal, "threadId":"x" if mode=="bad-thread" else "s"})
    elif method == "thread/backgroundTerminals/list":
        if mode == "inventory-eof":
            break
        if mode == "inventory-bad-id":
            req += 1
        if mode == "inventory-refused":
            send({"id":req, "error":{"code":-32602, "message":"private"}})
            continue
        reply({"data":[{"processId":"7"}] if mode=="lost-clean" else [],"nextCursor":None})
    elif method == "thread/backgroundTerminals/clean":
        pathlib.Path("cleanup-requested").touch()
        if mode in ("lost-clean","empty-lost-clean"):
            break
        reply({})
        if mode == "exit-stalled":
            assert sys.stdin.readline() == ""
            pathlib.Path("input-closed").touch()
            time.sleep(20)
            break
"""


@pytest.mark.parametrize(
    "mode",
    [
        "failed",
        "rejected",
        "inventory-refused",
        "inventory-bad-id",
        "inventory-eof",
        "exit-stalled",
        "early-item-timing",
        "reuse-turn",
        "repeat-input",
        "empty-lost-clean",
        "interrupted",
        "bad-thread",
        "bad-turn",
        "bad-reply-id",
        "lost-start",
        "lost-completion",
        "early-item-lost",
        "double-cancel",
        "early-item-wrong",
        "early-item-ack",
        "lost-clean",
        "pending-item",
        "bad-item",
        "bad-history",
        "interleaved",
    ],
)
async def test_app_server_faults_do_not_replay_user_inputs(tmp_path: Path, mode: str) -> None:
    root = tmp_path / "ws"
    stub = clis.Stub(root / ".stub", "codex")
    stub.install()
    (stub.root / "codex.py").write_text(_FAULT_SERVER)
    (root / "mode").write_text(mode)
    task = workspace_task(
        root, network=False, require_isolation=True, track_files=False, env=stub.shell_env()
    )
    agent = CodexCLIAgent()
    async with LocalRuntime(task.env)(task()) as addr, connect(addr) as client:
        grant = Connection("inference", "ssh", "http://127.0.0.1:9", {"X-Grant": "fixture"})
        await client.bind((grant,))
        run = Run(client, "task", {}, connections=(grant,))
        if mode == "repeat-input":
            async with run:
                first = await agent.open_thread(run)
                try:
                    boundary = await first.turn("Do the task.")
                    await first.quiesce()
                finally:
                    await first.aclose()
                resumed = await agent.open_thread(run, checkpoint=boundary)
                try:
                    await resumed.turn("Do the task.")
                    await resumed.turn("Do the task.")
                finally:
                    await resumed.aclose()
            assert run.trace.reward == 1.0
            assert len([step for step in run.trace.steps if step.source == "user"]) == 3
            assert (root / "dispatches").read_text().splitlines() == ["Do the task."] * 3
            return
        thread = await agent.open_thread(run)
        try:
            if mode == "double-cancel":
                closing = asyncio.create_task(thread.aclose())
                await asyncio.sleep(0)
                closing.cancel()
                await asyncio.sleep(0)
                closing.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await closing
                await thread.aclose()
                return
            if mode in ("inventory-refused", "reuse-turn"):
                mark = await thread.turn("run once")
                if mode == "inventory-refused":
                    with pytest.raises(CodexRequestRejected):
                        await thread.quiesce()
                    assert thread.checkpoint == mark
                    second = await thread.turn("next")
                    assert second.turn_id != mark.turn_id
                else:
                    with pytest.raises(CodexOutcomeUnknown):
                        await thread.turn("next")
                assert (root / "dispatches").read_text().splitlines() == ["run once", "next"]
                return
            if mode == "early-item-timing":
                dispatch = datetime.now(UTC)
                await thread.turn("run once")
                nested, outer = [step for step in run.trace.steps if isinstance(step, ToolStep)]
                assert nested.started_at and nested.ended_at and outer.started_at and outer.ended_at
                assert (
                    dispatch
                    <= datetime.fromisoformat(outer.started_at)
                    <= datetime.fromisoformat(nested.started_at)
                    <= datetime.fromisoformat(nested.ended_at)
                    <= datetime.fromisoformat(outer.ended_at)
                )
                await thread.quiesce()
            elif mode.startswith("inventory-") or mode == "exit-stalled":
                await thread.turn("run once")
                stage = (
                    "terminal inventory" if mode.startswith("inventory-") else "cleanup and exit"
                )
                async with asyncio.timeout(10):
                    with pytest.raises(CodexOutcomeUnknown, match=stage) as failure:
                        await thread.quiesce()
                if mode.startswith("inventory-"):
                    assert not (root / "cleanup-requested").exists()
                    assert isinstance(failure.value.__cause__, CodexThreadError)
                else:
                    assert (root / "input-closed").exists()
                    assert isinstance(failure.value.__cause__, TimeoutError)
            elif mode == "rejected":
                with pytest.raises(CodexRequestRejected) as rejected:
                    await thread.turn("run once")
                assert rejected.value.code == -32602
                assert "guest-private-error" not in str(rejected.value)
            elif mode in ("failed", "interrupted"):
                with pytest.raises(
                    CodexTurnFailed if mode == "failed" else CodexTurnInterrupted,
                    match=f"status {mode}",
                ):
                    await thread.turn("run once")
            elif mode in (
                "interleaved",
                "early-item-ack",
                "lost-clean",
                "empty-lost-clean",
                "bad-history",
            ):
                mark = await thread.turn("run once")
                assert len([step for step in run.trace.steps if isinstance(step, ToolStep)]) == 1
                if mode == "empty-lost-clean":
                    with pytest.raises(CodexCleanExitUnacknowledged):
                        await thread.quiesce()
                elif mode == "lost-clean":
                    with pytest.raises(CodexOutcomeUnknown, match="cleanup"):
                        await thread.quiesce()
                else:
                    await thread.quiesce()
                if mode == "interleaved":
                    resumed = await agent.open_thread(run, checkpoint=mark)
                    await resumed.aclose()
                    first, second = (root / "file-modes").read_text().splitlines()
                    assert first == second
                    assert int(first.split()[1]) == 0o700
                if mode == "bad-history":
                    with pytest.raises(CodexThreadError, match="history"):
                        await agent.open_thread(run, checkpoint=mark)
            else:
                with pytest.raises(CodexOutcomeUnknown) as uncertain:
                    await thread.turn("run once")
                if mode == "bad-item":
                    diagnostic = "".join(traceback.format_exception(uncertain.value))
                    assert (
                        "ValidationError" in diagnostic
                        and "fixture-private-contents" not in diagnostic
                    )
            if mode in ("early-item-lost", "early-item-wrong"):
                assert not run.trace.steps
            assert thread.checkpoint is None
            with pytest.raises(CodexThreadError):
                await thread.turn("duplicate")
        finally:
            await thread.aclose()
        assert (root / "dispatches").read_text().splitlines() == ["run once"]
