"""One print-mode input and its stream of finalized Messages responses."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from hud.agents.claude.cli.events import agent_step, tool_step
from hud.types import PromptMessage, Step, TextContent
from hud.utils.time import now_iso

if TYPE_CHECKING:
    from hud.eval.run import Run
    from hud.types import ToolCall


HISTORY_LIMIT = 64 * 1024 * 1024


class ClaudeTurnError(RuntimeError):
    """A non-gradable turn, including the certainty of delivery."""

    def __init__(
        self, message: str, disposition: Literal["rejected", "failed", "unknown", "error"] = "error"
    ) -> None:
        super().__init__(message)
        self.disposition = disposition


def require(condition: bool, stage: str) -> None:
    if not condition:
        raise ClaudeTurnError(f"Claude checkpoint mismatch at {stage}")


class ClaudeLaunchProfile(BaseModel):
    """Qualified Linux bundle identity supplied by the workspace owner."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    platform: Literal["linux-x64", "linux-x64-musl"]
    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


class ClaudeContinuation(BaseModel):
    """Verified prefix of a private native conversation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    session_id: UUID
    input_uuid: UUID
    assistant_uuid: UUID
    cwd: str = Field(pattern=r"^/[^\x00\r\n]*$")
    home: str = Field(pattern=r"^/tmp/hud-claude-[0-9a-f]{32}$")
    project: str = Field(pattern=r"^[^/.][^/\x00\r\n]*$")
    size: int = Field(gt=0, le=HISTORY_LIMIT)
    sha256: str = Field(pattern="^[0-9a-f]{64}$")
    profile: ClaudeLaunchProfile
    settings_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    event_position: int = Field(ge=1)
    total_cost_usd: float = Field(ge=0, allow_inf_nan=False)


@dataclass(frozen=True, slots=True)
class ClaudeResponse:
    message_id: str
    stop_reason: str
    tool_use_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Outcome:
    input_uuid: UUID
    event_position: int
    responses: tuple[ClaudeResponse, ...]
    result: dict[str, Any]
    exit_status: int
    stderr_bytes: int

    @property
    def model_responses(self) -> int:
        return len(self.responses)


@dataclass(frozen=True, slots=True)
class ClaudeCompleted(_Outcome):
    continuation: ClaudeContinuation


@dataclass(frozen=True, slots=True)
class ClaudeExhausted(_Outcome):
    """A verified max-turns result without a resumable continuation."""


_COUNTERS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    data = dict(pairs)
    require(len(data) == len(pairs), "duplicate JSON field")
    return data


def _nonfinite(_value: str) -> None:
    raise ClaudeTurnError("Invalid non-finite Claude JSON number")


def parse_object(line: bytes) -> dict[str, Any]:
    value = json.loads(line.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_nonfinite)
    require(isinstance(value, dict), "JSON object")
    return value


@dataclass(frozen=True, slots=True)
class ResponseBatch:
    """Half-open frame range reserved for a model response's tool results."""

    first_result: int
    end: int


class TurnStream:
    """Stage trace steps until the exit receipt and persisted graph agree."""

    def __init__(
        self,
        run: Run,
        session: UUID,
        input_uuid: UUID,
        text: str,
        *,
        cwd: str,
        version: str,
        model: str,
        tools: tuple[str, ...],
        first: bool,
        remaining: int | None,
    ) -> None:
        self.run = run
        self.session = str(session)
        self.input = str(input_uuid)
        self.text = text
        self.cwd = cwd
        self.version = version
        self.model = model
        self.tools = tools
        self.first = first
        self.remaining = remaining
        self.started = now_iso()
        self.initialized = False
        self.replayed = False
        self.message: dict[str, Any] | None = None
        self.pending: dict[str, tuple[ToolCall, str]] = {}
        self.call_ids: set[str] = set()
        self.responses: list[ClaudeResponse] = []
        self.frames: list[dict[str, Any]] = []
        self.batches: list[ResponseBatch] = []
        self.frame_bytes = 0
        self.steps: list[Step] = []
        self.tokens = dict.fromkeys(_COUNTERS, 0)
        self.message_ids: set[str] = set()
        self.result: dict[str, Any] | None = None
        self.answer = ""
        self.active_block: dict[str, Any] | None = None
        self.stop_reason: str | None = None
        self.assistant_uuid: UUID | None = None
        self.block_count = 0

    def consume(self, line: bytes) -> None:
        frame = parse_object(line)
        require(
            frame["session_id"] == self.session and frame.get("parent_tool_use_id") is None,
            "session or nested activity",
        )
        kind = frame["type"]
        if kind == "command_lifecycle":
            require(
                frame["command_uuid"] == self.input
                and frame["state"] in {"queued", "started", "completed"},
                "command",
            )
            return
        if kind == "system":
            subtype = frame["subtype"]
            if subtype in {"ui_invalidate", "status", "thinking_tokens"}:
                return
            if subtype == "compact_boundary":
                raise ClaudeTurnError("Conversation was compacted", "failed")
            require(
                subtype == "init"
                and not self.initialized
                and frame["cwd"] == self.cwd
                and frame["model"] == self.model
                and frame["permissionMode"] == "bypassPermissions"
                and frame["claude_code_version"] == self.version
                and sorted(frame["tools"]) == list(self.tools)
                and frame["mcp_servers"] == []
                and frame["slash_commands"] == [],
                "launch identity",
            )
            self.initialized = True
            return
        require(self.result is None and not frame.get("isSynthetic"), "unexpected activity")
        if kind == "result":
            if (
                frame.get("terminal_reason") == "api_error"
                or frame.get("subtype") == "error_during_execution"
            ):
                raise ClaudeTurnError("Claude reported an unsuccessful exchange", "failed")
            require(
                frame["user_message_uuid"] == self.input
                and frame["user_message_uuids"] == [self.input],
                "input receipt",
            )
            self.result = frame
            return
        require(self.initialized, "missing init")
        if kind == "stream_event":
            self._event(frame["event"])
            return
        message = frame["message"]
        content = message["content"]
        require(kind == message["role"] and kind in ("assistant", "user"), "message role")
        if frame.get("isReplay"):
            require(
                kind == "user"
                and not self.replayed
                and frame["uuid"] == self.input
                and content in (self.text, [{"type": "text", "text": self.text}]),
                "input replay",
            )
            self.replayed = True
            messages = [
                PromptMessage(role="user", content=TextContent(type="text", text=self.text))
            ]
            if not (
                self.first and self.run.prompt is not None and messages == self.run.prompt_messages
            ):
                self.steps.append(
                    Step(
                        source="user",
                        messages=messages,
                        started_at=self.started,
                        ended_at=now_iso(),
                    )
                )
        else:
            require(
                isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict),
                "message block",
            )
            block = content[0]
            if kind == "assistant":
                if frame.get("error"):
                    raise ClaudeTurnError("Claude assistant reported an error", "failed")
                if self.message is None or self.active_block is None:
                    raise ClaudeTurnError("Unexpected assistant event")
                require(
                    message["id"] == self.message["id"]
                    and block["type"] == self.active_block["type"]
                    and len(self.message["content"]) == self.block_count,
                    "assistant block",
                )
                if block["type"] == "redacted_thinking":
                    require(
                        isinstance(block.get("data"), str)
                        and bool(block["data"])
                        and block["data"] == self.active_block["data"],
                        "redacted thinking",
                    )
                if block["type"] == "tool_use":
                    require(
                        block["name"] in self.tools
                        and block["id"] == self.active_block["id"]
                        and block["name"] == self.active_block["name"]
                        and isinstance(block["input"], dict),
                        "tool use",
                    )
                self.message["content"].append(block)
                self.assistant_uuid = UUID(frame["uuid"])
            else:
                require(
                    block["type"] == "tool_result" and block["tool_use_id"] in self.pending,
                    "unexpected tool result",
                )
                items = block["content"]
                require(
                    isinstance(items, str)
                    or (
                        isinstance(items, list)
                        and all(
                            isinstance(item, str)
                            or (
                                isinstance(item, dict)
                                and (
                                    item["type"] in ("text", "image")
                                    or (
                                        item["type"] == "document"
                                        and item["source"]["type"] in ("base64", "text")
                                    )
                                )
                            )
                            for item in items
                        )
                    ),
                    "unsupported tool result content",
                )
                call, started = self.pending.pop(block["tool_use_id"])
                self.started = now_iso()
                self.steps.append(tool_step(block, call, started, self.started))
        # Every retained message must also fit in the native history.
        self.frame_bytes += len(line)
        require(self.frame_bytes <= HISTORY_LIMIT, "retained message bytes")
        self.frames.append(frame)

    def _event(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "message_start":
            require(
                self.replayed
                and self.message is None
                and not self.pending
                and (not self.responses or self.responses[-1].stop_reason == "tool_use"),
                "response order",
            )
            self.message = event["message"]
            require(
                self.message["content"] == []
                and self.message["model"] == self.model
                and isinstance(self.message["id"], str)
                and bool(self.message["id"])
                and self.message["id"] not in self.message_ids,
                "response identity",
            )
            self.message_ids.add(self.message["id"])
            self.block_count = 0
            self.stop_reason = None
            return
        if self.message is None:
            raise ClaudeTurnError("Missing message_start")
        if kind.startswith("content_block_"):
            require(self.stop_reason is None and event["index"] == self.block_count, "block index")
            if kind == "content_block_start":
                require(
                    self.active_block is None
                    and event["content_block"]["type"]
                    in ("thinking", "redacted_thinking", "text", "tool_use"),
                    "block start",
                )
                self.active_block = event["content_block"]
            elif kind == "content_block_delta":
                require(
                    self.active_block is not None
                    and self.active_block["type"] != "redacted_thinking",
                    "block delta",
                )
            else:
                require(
                    kind == "content_block_stop"
                    and self.active_block is not None
                    and len(self.message["content"]) == self.block_count + 1,
                    "block end",
                )
                self.active_block = None
                self.block_count += 1
            return
        require(self.active_block is None, "unfinished block")
        if kind == "message_delta":
            require(self.stop_reason is None, "duplicate final delta")
            self.stop_reason = event["delta"]["stop_reason"]
            if self.stop_reason not in ("tool_use", "end_turn"):
                raise ClaudeTurnError("Unsupported Claude stop reason", "failed")
            self.message["stop_reason"] = self.stop_reason
            require("output_tokens" in event["usage"], "missing finalized usage")
            self.message["usage"].update(event["usage"])
            return
        if kind != "message_stop" or not self.stop_reason or not self.block_count:
            raise ClaudeTurnError("Incomplete model response", "unknown")
        step = agent_step(self.message)
        step.started_at = self.started
        step.ended_at = now_iso()
        self.steps.append(step)
        ids = tuple(call.id for call in step.tool_calls)
        require(
            bool(ids) == (self.stop_reason == "tool_use")
            and len(set(ids)) == len(ids) <= 32
            and self.call_ids.isdisjoint(ids),
            "tool batch",
        )
        self.call_ids.update(ids)
        self.pending = {call.id: (call, step.ended_at) for call in step.tool_calls}
        self.batches.append(ResponseBatch(len(self.frames), len(self.frames) + len(ids)))
        self.responses.append(ClaudeResponse(self.message["id"], self.stop_reason, ids))
        for key in _COUNTERS:
            count = self.message["usage"].get(key, 0)
            require(type(count) is int and count >= 0, "model usage")
            self.tokens[key] += count
        self.answer = step.content or ""
        self.message = None

    def settle(self, status: int | None) -> dict[str, Any]:
        r = self.result
        if r is None or status is None or status < 0 or self.pending or self.message is not None:
            raise ClaudeTurnError("Unsettled Claude process or tool effects", "unknown")
        require(
            bool(self.responses)
            and (self.remaining is None or len(self.responses) <= self.remaining),
            "model step count",
        )
        require(all(r["usage"].get(k, 0) == v for k, v in self.tokens.items()), "final token usage")
        require(self.stop_reason == r["stop_reason"], "stop reason")
        require(
            type(r["num_turns"]) is int
            and r["num_turns"] > 0
            and math.isfinite(r["total_cost_usd"])
            and r["total_cost_usd"] >= 0,
            "terminal telemetry",
        )
        require(not r.get("permission_denials"), "unresolved tool permissions")
        if r["subtype"] == "error_max_turns":
            require(
                status == 1
                and r["is_error"] is True
                and r["terminal_reason"] == "max_turns"
                and self.stop_reason == "tool_use"
                and self.remaining == len(self.responses),
                "unverified turn limit",
            )
            self.answer = ""
        else:
            require(
                status == 0
                and r["subtype"] == "success"
                and r["is_error"] is False
                and r["terminal_reason"] == "completed"
                and self.stop_reason == "end_turn",
                "unsuccessful completion",
            )
        return r
