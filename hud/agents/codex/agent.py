"""Codex CLI harness over a workspace SSH capability."""

from __future__ import annotations

import json
import logging
import re
import shlex
from typing import TYPE_CHECKING, Any, cast

from hud.agents.cli import (
    WINDOWS_SHELLS,
    CLIAgent,
    model_endpoint,
    powershell,
    powershell_quote,
    resolve_executable,
    run_jsonl,
)
from hud.agents.codex.checkpoint import CodexThread, CodexThreadError
from hud.agents.types import AgentStep, CodexCLIConfig, ToolStep
from hud.telemetry.context import get_trace_headers
from hud.types import PromptMessage, Step, TextContent, ToolCall, ToolResult
from hud.utils.time import now_iso

if TYPE_CHECKING:
    from hud.agents.cli import ModelEndpoint
    from hud.agents.codex.checkpoint import CodexContinuation
    from hud.capabilities.ssh import SSHClient
    from hud.eval.run import Run

logger = logging.getLogger(__name__)

_CODEX_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]+")

_MANAGED_CODEX_PATHS = {
    "linux-x64": "/usr/local/lib/agents/codex/bin/codex",
    "linux-x64-musl": "/usr/local/lib/agents/codex/bin/codex",
}


def _toml_table(values: dict[str, str]) -> str:
    """``values`` as a TOML inline table, the form ``-c`` takes for a header map."""
    return "{" + ",".join(f"{json.dumps(k)}={json.dumps(v)}" for k, v in values.items()) + "}"


class CodexEvents:
    """Translate ``codex exec --json`` events into canonical HUD steps."""

    def __init__(self, run: Run, *, model: str, started_at: str) -> None:
        self.run = run
        self.model = model
        self.agent_started_at = started_at
        self.item_started_at: dict[str, str] = {}
        self.pending_setup_prompt: list[PromptMessage] | None = None
        self.saw_completion = False
        self.error: str | None = None

    def consume(self, line: str) -> None:
        line = line.strip()
        if not line:
            return
        event = json.loads(line)
        received_at = now_iso()
        match event.get("type"):
            case "thread.started":
                self.run.trace.extra["codex_thread_id"] = event["thread_id"]
            case "turn.started":
                self.agent_started_at = received_at
                self.saw_completion = False
            case "item.started":
                item = event["item"]
                self.item_started_at[item["id"]] = received_at
            case "item.completed":
                item = event["item"]
                self.record(
                    item, self.item_started_at.pop(item["id"], self.agent_started_at), received_at
                )
            case "turn.completed":
                self.run.trace.extra["usage"] = event["usage"]
                self.saw_completion = True
                # A successful turn supersedes diagnostics from its stream retries.
                self.error = None
            case "turn.failed":
                self.error = event["error"]["message"]
            case "error":
                self.error = event["message"]
            case _:
                return

    def finish(self, *, returncode: int, stderr: str) -> None:
        trace = self.run.trace
        error = self.error
        if returncode != 0:
            trace.extra["returncode"] = returncode
            error = error or stderr.strip() or f"codex CLI exited with return code {returncode}"
        elif error is None and not self.saw_completion:
            error = "codex CLI exited without a turn.completed event"

        if error is not None and stderr and self.error is None:
            trace.extra["stderr"] = stderr
        if error is not None:
            raise RuntimeError(error)

    def record_server_item(self, item: dict[str, Any], started_at: str, ended_at: str) -> None:
        """Record a completed app-server item using the same HUD step types as CLI execution."""
        kind = item["type"]
        if kind == "userMessage":
            messages = [
                PromptMessage(role="user", content=TextContent(type="text", text=entry["text"]))
                for entry in item["content"]
                if entry["type"] == "text"
            ]
            setup_prompt, self.pending_setup_prompt = self.pending_setup_prompt, None
            if messages != setup_prompt:
                self.run.record(
                    Step(source="user", messages=messages, started_at=started_at, ended_at=ended_at)
                )
            return
        if kind == "agentMessage":
            item = {"id": item["id"], "type": "agent_message", "text": item["text"]}
        elif kind == "reasoning":
            item = {
                "id": item["id"],
                "type": kind,
                "text": "\n".join(item.get("summary") or item.get("content") or []),
            }
        elif kind == "commandExecution":
            item = {
                "id": item["id"],
                "type": "command_execution",
                "command": item["command"],
                "status": item["status"],
                "exit_code": item.get("exitCode"),
                "aggregated_output": item.get("aggregatedOutput") or "",
            }
        elif kind == "fileChange":
            item = {
                "id": item["id"],
                "type": "file_change",
                "status": item["status"],
                "changes": [
                    {"kind": change["kind"]["type"], "path": change["path"]}
                    for change in item["changes"]
                ],
            }
        elif kind == "mcpToolCall":
            result = item.get("result")
            if result is not None and "structuredContent" in result:
                result = {**result, "structured_content": result["structuredContent"]}
            item = {**item, "type": "mcp_tool_call", "result": result}
        elif kind == "webSearch":
            item = {**item, "type": "web_search", "action": item.get("action")}
        self.record(item, started_at, ended_at)

    def record(self, item: dict[str, Any], started_at: str, received_at: str) -> None:
        match item["type"]:
            case "agent_message":
                text = item["text"]
                self.run.trace.content = text
                self.run.record(
                    AgentStep(
                        content=text,
                        model=self.model,
                        raw=item,
                        started_at=started_at,
                        ended_at=received_at,
                    )
                )
            case "reasoning":
                self.run.record(
                    AgentStep(
                        reasoning=item["text"],
                        model=self.model,
                        raw=item,
                        started_at=started_at,
                        ended_at=received_at,
                    )
                )
            case "command_execution" | "file_change" | "mcp_tool_call" | "web_search":
                self.record_tool(item, started_at, received_at)
            case _:
                self.run.record(
                    Step(
                        source="agent",
                        extra={"codex_item": item},
                        started_at=started_at,
                        ended_at=received_at,
                    )
                )
        self.agent_started_at = received_at

    def record_tool(self, item: dict[str, Any], started_at: str, ended_at: str) -> None:
        call_id = item["id"]
        match item["type"]:
            case "command_execution":
                call = ToolCall(
                    id=call_id,
                    name="shell",
                    arguments={"command": item["command"]},
                )
                result = ToolResult(
                    call_id=call_id,
                    content=[TextContent(type="text", text=item["aggregated_output"])],
                    isError=item["status"] != "completed" or item["exit_code"] not in (None, 0),
                )
            case "file_change":
                changes = item["changes"]
                call = ToolCall(
                    id=call_id,
                    name="apply_patch",
                    arguments={"changes": changes},
                )
                result = ToolResult(
                    call_id=call_id,
                    content=[
                        TextContent(
                            type="text",
                            text="\n".join(
                                f"{change['kind']}: {change['path']}" for change in changes
                            ),
                        )
                    ],
                    isError=item["status"] != "completed",
                )
            case "mcp_tool_call":
                call = ToolCall(
                    id=call_id,
                    name=item["tool"],
                    provider_name=f"{item['server']}.{item['tool']}",
                    arguments=item["arguments"],
                )
                raw_result: dict[str, Any] = item.get("result") or {}
                error = item.get("error")
                result = ToolResult.model_validate(
                    {
                        "call_id": call_id,
                        "content": raw_result.get("content")
                        or ([{"type": "text", "text": error["message"]}] if error else []),
                        "structuredContent": raw_result.get("structured_content"),
                        "_meta": raw_result.get("_meta"),
                        "isError": item["status"] == "failed",
                    }
                )
            case "web_search":
                call = ToolCall(
                    id=call_id,
                    name="web_search",
                    arguments={"query": item["query"], "action": item["action"]},
                )
                result = ToolResult(
                    call_id=call_id,
                    content=[
                        TextContent(
                            type="text",
                            text=json.dumps(item["action"], separators=(",", ":")),
                        )
                    ],
                    isError=False,
                )
            case _:
                raise ValueError(f"unsupported Codex tool item {item['type']!r}")

        self.run.record(
            ToolStep(
                call=call,
                result=result,
                extra={"codex_item": item},
                started_at=started_at,
                ended_at=ended_at,
            )
        )


class CodexCLIAgent(CLIAgent[CodexCLIConfig]):
    """Runs ``codex exec`` over SSH inside the environment workspace."""

    config_cls = CodexCLIConfig
    provider = "openai"

    async def _executable(self, ssh: SSHClient, run: Run, *, guarded: bool) -> str:
        executable = await resolve_executable(
            ssh, "codex", _MANAGED_CODEX_PATHS, run.runtime_config
        )
        if guarded:
            # A launcher script (the npm package's Node shim) runs the real client as a
            # child, which the connection refuses; without this Codex retries silently.
            head = await ssh.run(
                f"head -c 2 -- {shlex.quote(executable)}", check=True, encoding=None
            )
            if head.stdout == b"#!":
                raise RuntimeError(
                    f"{executable} is a launcher script, but a process-bound inference "
                    "connection only reaches the launched process; put the native codex "
                    "binary on PATH or provide the managed runtime bundle"
                )
        return executable

    def _options(
        self, run: Run, endpoint: ModelEndpoint | None
    ) -> tuple[list[str], dict[str, str]]:
        env: dict[str, str] = {}
        args: list[str] = []
        if self.config.reasoning_effort is not None:
            args.extend(
                ["-c", f"model_reasoning_effort={json.dumps(self.config.reasoning_effort)}"]
            )
        manifest = run.client.manifest
        assert manifest is not None
        mcp_bindings = [cap for cap in manifest.bindings if cap.protocol.partition("/")[0] == "mcp"]
        for index, cap in enumerate(mcp_bindings):
            if cap.params["transport"] != "streamable-http":
                raise ValueError(
                    f"MCP server {cap.name!r} uses transport {cap.params['transport']!r}; "
                    "codex exec reaches only streamable-HTTP MCP servers"
                )
            if not _CODEX_SERVER_NAME.fullmatch(cap.name):
                raise ValueError(
                    f"MCP server name {cap.name!r} cannot be a codex config key; "
                    "use letters, digits, '_' and '-'"
                )
            args.extend(["-c", f"mcp_servers.{cap.name}.url={json.dumps(cap.url)}"])
            if trace_headers := get_trace_headers():
                args.extend(
                    ["-c", f"mcp_servers.{cap.name}.http_headers={_toml_table(trace_headers)}"]
                )
            if token := cap.params.get("auth_token"):
                # Codex reads the bearer token from a variable, which keeps it out of argv.
                env[f"HUD_MCP_TOKEN_{index}"] = token
                args.extend(
                    ["-c", f'mcp_servers.{cap.name}.bearer_token_env_var="HUD_MCP_TOKEN_{index}"']
                )

        if endpoint is not None:
            env["INFERENCE_API_KEY"] = endpoint.key
            overrides = {
                "model_provider": "inference",
                "model_providers.inference.name": "Inference",
                "model_providers.inference.base_url": endpoint.url,
                "model_providers.inference.env_key": "INFERENCE_API_KEY",
                "model_providers.inference.wire_api": "responses",
            }
            for name, value in overrides.items():
                args.extend(["-c", f"{name}={json.dumps(value)}"])
            if endpoint.headers:
                headers = _toml_table(endpoint.headers)
                args.extend(["-c", f"model_providers.inference.http_headers={headers}"])

        return args, env

    async def open_thread(
        self, run: Run, *, checkpoint: CodexContinuation | None = None
    ) -> CodexThread:
        """Open or resume a persistent Codex thread through this run's inference connection."""
        connection = run.connections.get("inference")
        if connection is None:
            raise CodexThreadError(
                "Checkpoint-aware Codex requires a process-bound inference connection"
            )
        if connection not in run.client.connections:
            raise CodexThreadError("The inference connection is not bound to this guest session")
        ssh = cast("SSHClient", await run.client.open("ssh"))
        if ssh.capability.params.get("process_connections") is not True:
            raise CodexThreadError(
                "Checkpoint-aware Codex requires a process-guarded SSH workspace"
            )
        if ssh.capability.params.get("shell", "bash") in WINDOWS_SHELLS:
            raise CodexThreadError("Checkpoint-aware Codex requires a Linux workspace")
        executable = await self._executable(ssh, run, guarded=True)
        endpoint = model_endpoint(run, self.provider, gateway=self.config.gateway)
        options, env = self._options(run, endpoint)
        args = [
            executable,
            *options,
            "-c",
            f"model={json.dumps(self.config.model)}",
            "-c",
            "model_providers.inference.supports_websockets=false",
            "-c",
            "model_providers.inference.request_max_retries=0",
            "-c",
            "model_providers.inference.stream_max_retries=0",
            "app-server",
            "--listen",
            "stdio://",
        ]
        events = CodexEvents(run, model=self.config.model, started_at=now_iso())
        if checkpoint is None and run.prompt is not None:
            events.pending_setup_prompt = run.prompt_messages
        return await CodexThread.open(
            run,
            ssh,
            connection,
            argv=args,
            environment=env,
            checkpoint=checkpoint,
            record_item=events.record_server_item,
        )

    async def __call__(self, run: Run) -> None:
        endpoint = model_endpoint(run, self.provider, gateway=self.config.gateway)
        ssh = cast("SSHClient", await run.client.open("ssh"))
        connection = endpoint.connection if endpoint is not None else None
        executable = await self._executable(ssh, run, guarded=connection is not None)
        args = [
            executable,
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--color",
            "never",
            "--sandbox",
            # The workspace already isolates a guarded process; Codex's inner sandbox would
            # block the relay socket it needs.
            "danger-full-access" if connection is not None else self.config.sandbox,
            "--model",
            self.config.model,
        ]
        options, env = self._options(run, endpoint)
        args.extend(options)
        args.append("-")
        # Injected credentials get a throwaway CODEX_HOME; otherwise an ambient login applies.
        if ssh.capability.params.get("shell", "bash") in WINDOWS_SHELLS:
            invocation = (
                f"& {powershell_quote(executable)} "
                f"{' '.join(powershell_quote(arg) for arg in args[1:])}; "
                "$hudExitCode=$LASTEXITCODE"
            )
            statements = [
                *(f"$env:{key}={powershell_quote(value)}" for key, value in env.items()),
                invocation,
            ]
            if endpoint is not None:
                statements = [
                    "$codexHome=Join-Path ([System.IO.Path]::GetTempPath()) "
                    "('hud-codex-' + [System.Guid]::NewGuid())",
                    "New-Item -ItemType Directory -Force -Path $codexHome | Out-Null",
                    "$env:CODEX_HOME=$codexHome",
                    *statements[:-1],
                    f"try {{ {invocation} }} finally {{ Remove-Item -Recurse -Force $codexHome }}",
                ]
            command = powershell(";".join([*statements, "exit $hudExitCode"]))
        else:
            env_prefix = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
            cli = " ".join(shlex.quote(arg) for arg in args)
            statements = ['export PATH="$HOME/.local/bin:$PATH"', f"{env_prefix} {cli}".strip()]
            if connection is not None:
                # A guarded connection is bound to the launched process, so exec the CLI itself;
                # the sandbox is discarded after the rollout, so its CODEX_HOME needs no trap.
                statements = [
                    'codex_home=$(mktemp -d "${TMPDIR:-/tmp}/hud-codex.XXXXXX") || exit 1',
                    'export CODEX_HOME="$codex_home"',
                    statements[0],
                    f"exec env {env_prefix} {cli}",
                ]
            elif endpoint is not None:
                statements = [
                    'codex_home=$(mktemp -d "${TMPDIR:-/tmp}/hud-codex.XXXXXX") || exit 1',
                    "trap 'rm -rf -- \"$codex_home\"' EXIT",
                    'export CODEX_HOME="$codex_home"',
                    *statements,
                ]
            command = "; ".join(statements)

        logger.info("SSH exec codex CLI (%d chars)", len(command))
        events = CodexEvents(run, model=self.config.model, started_at=now_iso())
        returncode, stderr = await run_jsonl(
            ssh,
            command,
            events.consume,
            input_text=run.prompt_text,
            connections=(connection,) if connection is not None else (),
        )
        logger.info("exit=%s stderr=%d", returncode, len(stderr))
        events.finish(returncode=returncode, stderr=stderr)
