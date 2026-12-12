"""Print-mode checkpoints over a guarded workspace and a local Messages origin."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from hud.agents import ClaudeCLIAgent
from hud.agents.claude.cli import (
    ClaudeCompleted,
    ClaudeExhausted,
    ClaudeLaunchProfile,
    ClaudeTurnError,
)
from hud.agents.types import AgentStep, ClaudeCLIConfig, ToolStep
from hud.capabilities import Connection
from hud.capabilities.ssh import SSHClient
from hud.clients import connect
from hud.environment.workspace import Mount
from hud.eval.run import Run
from hud.runtime import LocalRuntime
from tests.conftest import REAL_ENVIRONMENT
from tests.fixtures.environments import workspace_task
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests.fixtures.services import FakeServices

pytestmark = [pytest.mark.e2e, pytest.mark.sandbox(rootless=True)]
_MODEL = "claude-sonnet-4-6"
_PROFILE = ClaudeLaunchProfile(
    platform="linux-x64",
    version="2.1.330",
    sha256="f390eaa0814e6a1bff74cbb47acb74cb9c89d30ced809fe0af5af00c7bfe8ebb",
)


def _reply(*blocks: str | Path | tuple[str, dict[str, str]] | None, direct: bool = False) -> Reply:
    stream: list[bytes] = []

    def emit(kind: str, **fields: object) -> None:
        payload = json.dumps({"type": kind, **fields})
        stream.append(f"event: {kind}\ndata: {payload}\n\n".encode())

    emit(
        "message_start",
        message={
            "id": "msg_" + uuid4().hex,
            "type": "message",
            "role": "assistant",
            "model": _MODEL,
            "content": [],
            "stop_reason": None,
            "usage": {"input_tokens": 100, "output_tokens": 1},
        },
    )
    for i, b in enumerate(blocks):
        if b == "redacted_thinking":
            emit(
                "content_block_start",
                index=i,
                content_block={"type": "redacted_thinking", "data": "c2FtcGxl"},
            )
        elif b is None:
            emit("content_block_start", index=i, content_block={"type": "thinking", "thinking": ""})
            emit(
                "content_block_delta",
                index=i,
                delta={"type": "thinking_delta", "thinking": "inspect files"},
            )
            emit(
                "content_block_delta",
                index=i,
                delta={"type": "signature_delta", "signature": "fixture"},
            )
        elif isinstance(b, str):
            emit(
                "content_block_start",
                index=i,
                content_block={"type": "text", "text": "", "citations": None},
            )
            emit("content_block_delta", index=i, delta={"type": "text_delta", "text": b})
        else:
            name, arguments = b if isinstance(b, tuple) else ("Read", {"file_path": str(b)})
            emit(
                "content_block_start",
                index=i,
                content_block={
                    "type": "tool_use",
                    "id": "toolu_" + uuid4().hex,
                    "name": name,
                    "input": {},
                    **({"caller": {"type": "direct"}} if direct else {}),
                },
            )
            emit(
                "content_block_delta",
                index=i,
                delta={
                    "type": "input_json_delta",
                    "partial_json": json.dumps(arguments),
                },
            )
        emit("content_block_stop", index=i)
    emit(
        "message_delta",
        delta={
            "stop_reason": "end_turn" if isinstance(blocks[-1], str) else "tool_use",
            "stop_sequence": None,
        },
        usage={"output_tokens": 20},
    )
    emit("message_stop")
    return Reply(content_type="text/event-stream", stream=stream)


@pytest.fixture(scope="module")
def library_mounts() -> Iterator[tuple[Mount, ...]]:
    # /usr is read-only. Stage the mount points on disk and expose the original
    # libraries by reference so the guest can run its provisioned Python.
    lib = Path("/usr/local/lib")
    with TemporaryDirectory(dir="/var/tmp") as directory:
        root = Path(directory)
        root.chmod(0o755)
        target = root / "agents/claude/linux-x64/claude"
        target.parent.mkdir(parents=True)
        target.touch()
        mounts = [Mount("ro", src=directory, dst=str(lib))]
        for child in lib.iterdir():
            if child.name == "agents":
                continue
            entry = root / child.name
            if child.is_symlink():
                entry.symlink_to(child.readlink())
                continue
            if child.is_dir():
                entry.mkdir()
            else:
                entry.touch()
            mounts.append(Mount("ro", src=str(child), dst=str(child)))
        yield tuple(mounts)


@pytest.mark.parametrize(
    "scenario",
    [
        "resume",
        "tamper",
        "in_turn_rewrite",
        "changed_blob",
        "unavailable",
        "no_tools",
        "batch32",
        "batch33",
        "multiblock",
        "batch_limit",
        "environment",
        "unset_home",
        "directory_shell",
        "redacted",
        "tagged",
        "edit",
    ],
)
async def test_guarded_claude_conversation(
    tmp_path: Path, services: FakeServices, scenario: str, library_mounts: tuple[Mount, ...]
) -> None:
    package = REAL_ENVIRONMENT.get("HUD_TEST_CLAUDE_BIN")
    if package is None:
        pytest.skip("set HUD_TEST_CLAUDE_BIN to the packaged native Claude binary")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    a, b = workspace / "a", workspace / "b"
    a.write_text("alpha")
    b.write_text("beta")
    count = {"batch32": 32, "multiblock": 32, "batch_limit": 32, "batch33": 33}.get(scenario, 2)
    initial = _reply(
        None,
        "Reading",
        a,
        *([b] * (count - 1)),
        direct=scenario in {"resume", "multiblock", "changed_blob"},
    )
    config = ClaudeCLIConfig(model=_MODEL)
    env: dict[str, str] = {}
    mounts = [
        *library_mounts,
        Mount("ro", src=package, dst="/usr/local/lib/agents/claude/linux-x64/claude"),
    ]
    if scenario == "directory_shell":
        env = {"SHELL": str(workspace)}
    elif scenario == "unset_home":
        env = {"HOME": str(workspace), "SHELL": "/bin/sh"}
        (workspace / ".bash_profile").write_text(
            'unset HOME\nexec /bin/sh -c "$BASH_EXECUTION_STRING"\n'
        )
        initial = _reply("ready")
    elif scenario == "tagged":
        initial = _reply("ready")
    elif scenario == "environment":
        # A distro login profile can replace the provisioned PATH before the SDK sees it.
        profile = tmp_path / "profile"
        profile.touch()
        mounts.append(Mount("ro", src=str(profile), dst="/etc/profile"))
        probe = workspace / "bin" / "hudprobe"
        probe.parent.mkdir()
        probe.write_text('#!/bin/sh\nprintf "%s" "$HOME" > probe-home\n')
        probe.chmod(0o755)
        env = {
            "HOME": str(workspace),
            "SHELL": "/bin/bash",
            "PATH": f"{probe.parent}:/usr/local/bin:/usr/bin:/bin",
        }
        initial = _reply(("Bash", {"command": 'hudprobe && echo "$SHELL"'}))
    elif scenario == "redacted":
        initial = _reply("redacted_thinking", "Reading", a, b)
    elif scenario == "no_tools":
        config = ClaudeCLIConfig(
            model=_MODEL, allowed_tools=["Read"], disallowed_tools=["Bash", "Read", "Edit"]
        )
        initial = _reply("ready")
    elif scenario == "edit":
        initial = _reply(
            (
                "Edit",
                {"file_path": str(workspace / "new"), "old_string": "", "new_string": "created"},
            )
        )
    elif scenario == "unavailable":
        initial = Reply(
            status=503, json={"error": {"type": "overloaded_error", "message": "fixture"}}
        )
    followup = _reply(None, "ready") if scenario == "multiblock" else _reply("ready")
    if scenario == "changed_blob":
        rewrite = (
            'set -- "$CLAUDE_CONFIG_DIR"/projects/*/*.jsonl; '
            'timeout 5 sh -c \'until grep -q api-request-blob "$1"; do sleep 0.05; done\' sh "$1"'
            " && sed -i '/api-request-blob/s/Reading/Changed/' \"$1\""
        )
        followup = _reply(("Bash", {"command": rewrite}))
    services.route(
        "gateway",
        "POST",
        "/v1/messages",
        initial,
        followup,
        _reply("done") if scenario == "changed_blob" else _reply("Reading", b, a),
    )
    task = workspace_task(
        workspace,
        network=False,
        env=env,
        track_files=False,
        require_isolation=True,
        mounts=tuple(mounts),
    )
    agent = ClaudeCLIAgent(config)
    async with LocalRuntime(task.env)(task()) as addr, connect(addr) as client:
        connection = Connection("inference", "ssh", services.url("gateway"), {"X-Grant": "first"})
        await client.bind((connection,))
        async with Run(client, "task", {}, connections=(connection,)) as run:
            for invalid in (
                ClaudeCLIConfig(model=_MODEL, env={"HOME": "/workspace"}),
                ClaudeCLIConfig(model=_MODEL, env={"CLAUDE_CODE_USE_VERTEX": "1"}),
                ClaudeCLIConfig(model=_MODEL, allowed_tools=["Agent"]),
                ClaudeCLIConfig(model=_MODEL, disallowed_tools=["Bash(*)"]),
            ):
                with pytest.raises(ClaudeTurnError) as rejected:
                    await ClaudeCLIAgent(invalid).open_conversation(run, profile=_PROFILE)
                assert rejected.value.disposition == "rejected"
            if scenario == "directory_shell":
                with pytest.raises(ClaudeTurnError, match="guest shell"):
                    await agent.open_conversation(run, profile=_PROFILE)
                assert not services.requests("gateway", "POST", "/v1/messages")
                return
            first = await agent.open_conversation(run, profile=_PROFILE)
            setup = len(run.trace.steps)
            uid = uuid4()
            if scenario == "unset_home":
                ssh = await client.open("ssh")
                assert isinstance(ssh, SSHClient)
                await ssh.run('test -z "${HOME+x}"', check=True)
                answer = await first.turn("Line 1\r\nLine 2", input_uuid=uid)
                assert isinstance(answer, ClaudeCompleted)
                await first.verify()
                return
            if scenario == "tagged":
                tagged = await first.turn("<task>Read the file</task>", input_uuid=uid)
                assert isinstance(tagged, ClaudeCompleted)
                assert run.trace.content == "ready"
                return
            if scenario == "edit":
                edited = await first.turn(run.prompt_text, input_uuid=uid, remaining_steps=2)
                assert isinstance(edited, ClaudeCompleted)
                assert edited.model_responses == 2
                assert (workspace / "new").read_text() == "created"
                assert run.trace.stop_reason == "max_steps"
                return
            if scenario == "no_tools":
                answer = await first.turn("/tmp/marker", input_uuid=uid)
                assert isinstance(answer, ClaudeCompleted)
                assert answer.model_responses == 1
                assert len(run.trace.steps) == setup + 2
                assert run.trace.steps[setup].source == "user"
                (req,) = services.requests("gateway", "POST", "/v1/messages")
                assert not req.json.get("tools")
                return
            if scenario == "changed_blob":
                with pytest.raises(ClaudeTurnError, match="request blob assistant"):
                    await first.turn(run.prompt_text, input_uuid=uid, remaining_steps=3)
                assert len(run.trace.steps) == setup
                return
            if scenario == "batch33":
                with pytest.raises(ClaudeTurnError, match="tool batch"):
                    await first.turn(run.prompt_text, input_uuid=uid, remaining_steps=2)
                assert len(run.trace.steps) == setup
                return
            if scenario == "unavailable":
                with pytest.raises(ClaudeTurnError) as failed:
                    await first.turn(run.prompt_text, input_uuid=uid, remaining_steps=3)
                assert failed.value.disposition == "failed"
                with pytest.raises(ClaudeTurnError):
                    await first.turn("retry", input_uuid=uuid4())
                assert len(services.requests("gateway", "POST", "/v1/messages")) == 1
                assert len(run.trace.steps) == setup
                return
            if scenario == "batch_limit":
                limit = await first.turn(run.prompt_text, input_uuid=uid, remaining_steps=1)
                assert isinstance(limit, ClaudeExhausted)
                assert limit.model_responses == 1
                assert len(limit.responses[0].tool_use_ids) == count
                assert run.trace.stop_reason == "max_steps"
                assert len(run.trace.steps) == setup + count + 1
                return
            prompt = "  Read the files.\n" * 24 if scenario == "multiblock" else run.prompt_text
            outcome = await first.turn(prompt, input_uuid=uid, remaining_steps=3)
            assert isinstance(outcome, ClaudeCompleted)
            assert outcome.model_responses == 2
            assert [r.stop_reason for r in outcome.responses] == ["tool_use", "end_turn"]
            if scenario == "environment":
                assert (workspace / "probe-home").read_text() == str(workspace)
                assert outcome.continuation.home != str(workspace)
                request = services.requests("gateway", "POST", "/v1/messages")[1]
                assert request.json["messages"][-1]["content"][0]["content"] == "/bin/bash"
                return
            assert len(outcome.responses[0].tool_use_ids) == count
            if scenario == "multiblock":
                assert run.trace.content == "ready"
                assert isinstance(run.trace.steps[-1], AgentStep)
                assert run.trace.steps[-1].reasoning == "inspect files"
                await first.verify()
                return
            if scenario == "redacted":
                request = services.requests("gateway", "POST", "/v1/messages")[1]
                assert request.json["messages"][1]["content"][0] == {
                    "type": "redacted_thinking",
                    "data": "c2FtcGxl",
                }
                assert "c2FtcGxl" not in run.trace.model_dump_json()
                return
            if scenario == "batch32":
                assert len(run.trace.steps) == setup + count + 2
                resumed_batch = await agent.open_conversation(
                    run, profile=_PROFILE, checkpoint=outcome.continuation
                )
                exhausted = await resumed_batch.turn(
                    "Repeat", input_uuid=uuid4(), remaining_steps=1
                )
                assert isinstance(exhausted, ClaudeExhausted)
                requests = services.requests("gateway", "POST", "/v1/messages")
                assert len(requests) == 3
                assert len(requests[-1].json["messages"][2]["content"]) == count
                return
            first_step = run.trace.steps[setup]
            assert isinstance(first_step, AgentStep)
            assert first_step.reasoning == "inspect files"
            assert run.trace.content == "ready"
            assert len(run.trace.steps) == setup + 4
            assert [type(s) for s in run.trace.steps[setup:]] == [
                AgentStep,
                ToolStep,
                ToolStep,
                AgentStep,
            ]
            if scenario in ("tamper", "in_turn_rewrite"):
                cp = outcome.continuation
                transcript = shlex.quote(f"{cp.home}/projects/{cp.project}/{cp.session_id}.jsonl")
                if scenario == "in_turn_rewrite":
                    services.route(
                        "gateway",
                        "POST",
                        "/v1/messages",
                        _reply(("Bash", {"command": f"sed -i 's/ready/wrong/' {transcript}"})),
                        _reply("done"),
                    )
                    with pytest.raises(ClaudeTurnError, match="accepted history prefix"):
                        await first.turn("Change the file", input_uuid=uuid4())
                    assert len(services.requests("gateway", "POST", "/v1/messages")) == 4
                    assert len(run.trace.steps) == outcome.event_position
                    assert run.trace.content == "ready"
                    return
                ssh = await client.open("ssh")
                assert isinstance(ssh, SSHClient)
                await ssh.run(f"sed -i 's/ready/wrong/' {transcript}", check=True)
                with pytest.raises(ClaudeTurnError, match="accepted history prefix"):
                    await first.turn("Follow up", input_uuid=uuid4())
                with pytest.raises(ClaudeTurnError, match="accepted history prefix"):
                    await agent.open_conversation(run, profile=_PROFILE, checkpoint=cp)
                await ssh.run(
                    f"mv {transcript} {transcript}.bak && ln -s {transcript}.bak {transcript}",
                    check=True,
                )
                with pytest.raises(ClaudeTurnError, match="private history file"):
                    await agent.open_conversation(run, profile=_PROFILE, checkpoint=cp)
                assert len(services.requests("gateway", "POST", "/v1/messages")) == 2
                assert len(run.trace.steps) == outcome.event_position
                return
            await client.bind(
                (Connection("inference", "ssh", services.url("gateway"), {"X-Grant": "second"}),)
            )
            run.reattach(client)
            resumed = await agent.open_conversation(
                run, profile=_PROFILE, checkpoint=outcome.continuation
            )
            assert len(run.trace.steps) == outcome.event_position
            with pytest.raises(ClaudeTurnError, match="already settled"):
                await resumed.turn("duplicate", input_uuid=uid)
            limit = await resumed.turn("Repeat", input_uuid=uuid4(), remaining_steps=1)
            assert isinstance(limit, ClaudeExhausted)
            assert limit.model_responses == 1
            assert limit.result["num_turns"] == 2
            assert len(limit.responses[0].tool_use_ids) == 2
            assert run.trace.content == ""
            assert run.trace.stop_reason == "max_steps"
            assert len(run.trace.steps) == setup + 8
            assert run.trace.steps[setup + 4].source == "user"
            with pytest.raises(ClaudeTurnError):
                await resumed.turn("no capacity", input_uuid=uuid4())
        assert run.trace.reward == 1.0
    assert [
        req.headers["x-grant"] for req in services.requests("gateway", "POST", "/v1/messages")
    ] == ["first", "first", "second"]
