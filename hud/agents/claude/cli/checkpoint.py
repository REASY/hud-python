"""One guarded SSH print process per explicit Claude input."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

from hud.agents.claude.cli._process import exchange, verification_deadline
from hud.agents.claude.cli.history import FRAME_LIMIT, read_history
from hud.agents.claude.cli.protocol import (
    ClaudeCompleted,
    ClaudeContinuation,
    ClaudeExhausted,
    ClaudeLaunchProfile,
    ClaudeTurnError,
    TurnStream,
    require,
)
from hud.agents.cli import PROCESS_CLOSE_TIMEOUT_S, resolve_executable
from hud.agents.types import ClaudeCLIConfig

if TYPE_CHECKING:
    import asyncssh

    from hud.capabilities.ssh import SSHClient
    from hud.eval.run import Run

_BUILTINS = ("Bash", "Edit", "Read")

_PROBE = r"""
import os
import pwd
import sys

executable, path, shell = sys.argv[1:]
if not os.statvfs(executable).f_flag & os.ST_RDONLY:
    sys.exit(1)
home = os.environ.get("HOME")
if home is None:
    home = pwd.getpwuid(os.getuid()).pw_dir
sys.stdout.buffer.write("\0".join((home, path, shell)).encode())
"""


@dataclass(frozen=True, slots=True)
class _GuestEnvironment:
    home: str
    path: str
    shell: str

    @classmethod
    def parse(cls, raw: bytes) -> _GuestEnvironment:
        values = raw.decode().split("\0")
        require(
            len(values) == 3 and all(v and "\n" not in v and "\r" not in v for v in values),
            "provision guest HOME, PATH and SHELL",
        )
        home, path, shell = values
        require(home.startswith("/") and shell.startswith("/"), "absolute guest HOME and SHELL")
        return cls(home, path, shell)


def _tools(config: ClaudeCLIConfig) -> tuple[str, ...]:
    default = ClaudeCLIConfig().allowed_tools
    if (
        config.env
        or config.permission_mode != "bypassPermissions"
        or "max_steps" in config.model_fields_set
    ):
        raise ClaudeTurnError(
            "Use bypassPermissions, a managed environment and remaining_steps", "rejected"
        )
    if (
        config.allowed_tools != default and not set(config.allowed_tools).issubset(_BUILTINS)
    ) or not set(config.disallowed_tools).issubset(_BUILTINS):
        raise ClaudeTurnError("Select whole tool names from Bash, Edit and Read", "rejected")
    return tuple(tool for tool in _BUILTINS if tool not in config.disallowed_tools)


async def _stdout(
    process: asyncssh.SSHClientProcess[bytes], stream: TurnStream, deadline: asyncio.Timeout
) -> None:
    buf = bytearray()
    while chunk := await process.stdout.read(65536):
        buf.extend(chunk)
        while (end := buf.find(b"\n")) >= 0:
            require(end <= FRAME_LIMIT, "stdout frame limit")
            stream.consume(bytes(buf[:end]))
            del buf[: end + 1]
            if stream.result is not None and deadline.when() is None:
                deadline.reschedule(asyncio.get_running_loop().time() + PROCESS_CLOSE_TIMEOUT_S)
        require(len(buf) <= FRAME_LIMIT, "stdout frame limit")
    if buf:
        raise ClaudeTurnError("Truncated Claude frame", "unknown")


class ClaudeConversation:
    """Own the accepted native prefix across non-overlapping, one-shot launches."""

    def __init__(
        self,
        run: Run,
        ssh: SSHClient,
        config: ClaudeCLIConfig,
        profile: ClaudeLaunchProfile,
        executable: str,
        cwd: str,
        checkpoint: ClaudeContinuation | None,
    ) -> None:
        self.run = run
        self.ssh = ssh
        self.config = config.model_copy(deep=True)
        self.profile = profile
        self.executable = executable
        self.cwd = cwd
        self.tools = _tools(config)
        self.environment: _GuestEnvironment | None = None
        self.checkpoint = checkpoint
        self._busy = False
        self._closed = False

    @classmethod
    async def open(
        cls,
        run: Run,
        config: ClaudeCLIConfig,
        profile: ClaudeLaunchProfile,
        checkpoint: ClaudeContinuation | None,
        paths: dict[str, str],
    ) -> ClaudeConversation:
        if not isinstance(profile, ClaudeLaunchProfile):
            raise ClaudeTurnError("Supply the managed ClaudeLaunchProfile", "rejected")
        _tools(config)
        connection = run.connections.get("inference")
        if connection is None or connection not in run.client.connections:
            raise ClaudeTurnError("Bind inference to this guest before opening Claude")
        ssh = cast("SSHClient", await run.client.open("ssh"))
        require(ssh.capability.params.get("process_connections") is True, "guarded SSH capability")
        require(
            run.client.manifest is not None
            and not any(
                b.protocol.partition("/")[0] in ("mcp", "rfb") for b in run.client.manifest.bindings
            ),
            "unsupported workspace bridges",
        )
        try:
            executable = await resolve_executable(
                ssh,
                "claude",
                {profile.platform: paths[profile.platform]},
                run.runtime_config,
                managed_only=True,
            )
            cwd = (
                checkpoint.cwd
                if checkpoint
                else cast("bytes", (await ssh.run("pwd -P", check=True, encoding=None)).stdout)
                .decode()
                .removesuffix("\n")
            )
            require(
                cwd.startswith("/") and "\n" not in cwd and cwd != "/" and cwd != "/tmp",  # noqa: S108 — reject shared workspace root
                "workspace directory",
            )
            self = cls(run, ssh, config, profile, executable, cwd, checkpoint)
            await self.verify()
            return self
        except ClaudeTurnError:
            raise
        except Exception as exc:
            raise ClaudeTurnError("Unable to verify the Claude attachment") from exc

    async def verify(self) -> None:
        """Read the accepted prefix without starting an inference process."""
        try:
            async with verification_deadline(self.config.timeout_seconds):
                await self._verify()
        except TimeoutError as exc:
            raise ClaudeTurnError("Claude verification deadline expired") from exc
        except ClaudeTurnError:
            raise
        except Exception as exc:
            raise ClaudeTurnError("Unable to verify Claude attachment") from exc

    async def _verify(self) -> None:
        cp = self.checkpoint
        path = shlex.quote(self.executable)
        command = (
            f'set -eu; cd -- {shlex.quote(self.cwd)}; test "$(pwd -P)" = {shlex.quote(self.cwd)}; '
            f'test -x {path}; test ! -L {path}; test "$(readlink -f {path})" = {path}; '
            f'test "$(head -c 4 {path})" = "$(printf \'\\177ELF\')"; '
            f"printf '%s  %s\\n' {self.profile.sha256} {path} | sha256sum -c - >/dev/null; "
            'test -f "$SHELL"; test -x "$SHELL"; export HOME; '
            f"python3 -I -S -c {shlex.quote(_PROBE)} {path} "
            '"$PATH" "$SHELL"'
        )
        result = await self.ssh.run(command, check=False, encoding=None)
        require(result.returncode == 0, "executable digest, working directory or guest shell")
        env = _GuestEnvironment.parse(cast("bytes", result.stdout))
        settings = hashlib.sha256(
            json.dumps([self.config.model_dump_json(), env.home, env.path, env.shell]).encode()
        ).hexdigest()
        if self.environment is None:
            self.environment = env
            self.settings = settings
        require(settings == self.settings, "changed Claude configuration or guest environment")
        if cp:
            require(
                cp.profile == self.profile
                and cp.settings_sha256 == self.settings
                and cp.event_position == len(self.run.trace.steps),
                "launch configuration or trace position",
            )
            await read_history(self.ssh, cp.home, cp.session_id, cp)

    def _command(self, home: str, session: UUID, steps: int | None) -> str:
        connection = self.run.connections["inference"]
        env = self.environment
        assert env is not None
        args = [
            "HOME=" + env.home,
            "SHELL=" + env.shell,
            "PATH=" + env.path,
            "ANTHROPIC_BASE_URL=" + connection.client_url,
            "ANTHROPIC_API_KEY=hud-process-bound",
            "ANTHROPIC_MODEL=" + self.config.model,
            "CLAUDE_CONFIG_DIR=" + home,
            "IS_SANDBOX=1",
            "DISABLE_AUTOUPDATER=1",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1",
            "CLAUDE_CODE_MAX_RETRIES=0",
            "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1",
            "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1",
            self.executable,
            "--print",
            "--verbose",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--replay-user-messages",
            "--include-partial-messages",
            "--bare",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--model",
            self.config.model,
            "--permission-mode",
            "bypassPermissions",
            "--tools",
            ",".join(self.tools),
            "--thinking-display=summarized",
        ]
        if self.config.reasoning_effort:
            args += ["--effort", self.config.reasoning_effort]
        if self.config.system_prompt:
            args += ["--system-prompt", self.config.system_prompt]
        for tool in self.tools:
            if tool in self.config.allowed_tools:
                args += ["--allowedTools", tool]
        for tool in self.config.disallowed_tools:
            args += ["--disallowedTools", tool]
        if steps is not None:
            args += ["--max-turns", str(steps)]
        prefix = f"set -eu; umask 077; cd -- {shlex.quote(self.cwd)}; "
        if self.checkpoint:
            args += ["--resume", f"{home}/projects/{self.checkpoint.project}/{session}.jsonl"]
        else:
            prefix += f"mkdir -m 700 -- {shlex.quote(home)}; "
            args += ["--session-id", str(session)]
        return prefix + "exec env -i " + shlex.join(args)

    async def turn(
        self, text: str, *, input_uuid: UUID, remaining_steps: int | None = None
    ) -> ClaudeCompleted | ClaudeExhausted:
        """Send one UUID-correlated message and settle the native conversation."""
        if (
            self._busy
            or self._closed
            or not text.strip()
            or not isinstance(input_uuid, UUID)
            or (
                remaining_steps is not None
                and (type(remaining_steps) is not int or remaining_steps <= 0)
            )
        ):
            raise ClaudeTurnError(
                "Expected an idle conversation, text, fresh UUID and positive balance", "rejected"
            )
        receipts = self.run.trace.extra.get("claude_turns", {})
        if not isinstance(receipts, dict) or str(input_uuid) in receipts:
            raise ClaudeTurnError("Input UUID already settled", "rejected")
        self._busy = True
        try:
            async with asyncio.timeout(self.config.timeout_seconds):
                await self.verify()
                return await self._dispatch(text, input_uuid, remaining_steps)
        except TimeoutError as exc:
            self._closed = True
            raise ClaudeTurnError("Claude turn deadline expired", "unknown") from exc
        except BaseException as exc:
            self._closed = not isinstance(exc, ClaudeTurnError) or exc.disposition != "rejected"
            if isinstance(exc, ClaudeTurnError) or not isinstance(exc, Exception):
                raise
            raise ClaudeTurnError("Failed to verify Claude history or protocol") from exc
        finally:
            self._busy = False

    async def _dispatch(
        self, text: str, input_uuid: UUID, remaining: int | None
    ) -> ClaudeCompleted | ClaudeExhausted:
        cp = self.checkpoint
        session = cp.session_id if cp else uuid4()
        home = cp.home if cp else f"/tmp/hud-claude-{uuid4().hex}"  # noqa: S108 — exclusive guest mkdir
        stream = TurnStream(
            self.run,
            session,
            input_uuid,
            text,
            cwd=self.cwd,
            version=self.profile.version,
            model=self.config.model,
            tools=self.tools,
            first=cp is None,
            remaining=remaining,
        )
        frame = (
            json.dumps(
                {
                    "type": "user",
                    "uuid": str(input_uuid),
                    "session_id": str(session),
                    "parent_tool_use_id": None,
                    "message": {"role": "user", "content": [{"type": "text", "text": text}]},
                }
            ).encode()
            + b"\n"
        )
        if len(frame) - 1 > FRAME_LIMIT:
            raise ClaudeTurnError("Input exceeds 16 MiB", "rejected")
        try:
            process = await self.ssh.create_process(
                self._command(home, session, remaining),
                connections=(self.run.connections["inference"],),
            )
        except Exception as exc:
            raise ClaudeTurnError("Unable to establish the guarded Claude process") from exc
        try:
            async with asyncio.timeout(None) as shutdown:
                stderr_bytes = await exchange(process, _stdout(process, stream, shutdown), frame)
        except BaseException as exc:
            if isinstance(exc, ClaudeTurnError) or not isinstance(exc, Exception):
                raise
            raise ClaudeTurnError(
                "Claude input delivery or process outcome uncertain", "unknown"
            ) from exc
        status = process.exit_status
        if stream.result is None:
            raise ClaudeTurnError(
                f"Missing Claude result (exit={status}, stderr bytes={stderr_bytes}, "
                f"initialized={stream.initialized})",
                "unknown",
            )
        result = stream.settle(status)
        project, size, digest = await read_history(self.ssh, home, session, cp, stream=stream)
        assert status is not None and stream.assistant_uuid is not None
        trace = self.run.trace
        telemetry = {
            key: result[key]
            for key in (
                "subtype",
                "duration_ms",
                "duration_api_ms",
                "num_turns",
                "total_cost_usd",
                "usage",
                "modelUsage",
                "stop_reason",
            )
        }
        telemetry["cost_delta_usd"] = result["total_cost_usd"] - (cp.total_cost_usd if cp else 0.0)
        for step in stream.steps:
            self.run.record(step)
        trace.content = stream.answer
        receipts = trace.extra.setdefault("claude_turns", {})
        assert isinstance(receipts, dict)
        receipts[str(input_uuid)] = telemetry
        position = len(trace.steps)
        if remaining == len(stream.responses):
            trace.stop_reason = "max_steps"
            self._closed = True
        responses = tuple(stream.responses)
        if status == 1:
            return ClaudeExhausted(input_uuid, position, responses, result, status, stderr_bytes)
        self.checkpoint = ClaudeContinuation(
            session_id=session,
            input_uuid=input_uuid,
            assistant_uuid=stream.assistant_uuid,
            cwd=self.cwd,
            home=home,
            project=project,
            size=size,
            sha256=digest,
            profile=self.profile,
            settings_sha256=self.settings,
            event_position=position,
            total_cost_usd=result["total_cost_usd"],
        )
        return ClaudeCompleted(
            input_uuid, position, responses, result, status, stderr_bytes, self.checkpoint
        )
