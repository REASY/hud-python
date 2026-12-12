"""One guarded process whose HTTP wait may outlive its controller connection."""

from __future__ import annotations

import base64
import hashlib
from typing import TYPE_CHECKING, Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

PROTOCOL_VERSION = 1
BODY_LIMIT = 16 * 1024 * 1024
CHUNK_SIZE = 256 * 1024
OUTPUT_LIMIT = 1024 * 1024
RECEIPT_HEADER = "X-HUD-Parked-Request"


class InferenceWait(BaseModel):
    """The waiting HTTP call and the process output positions at handoff."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    process_id: UUID
    request_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,127}$")
    stdout_bytes: int = Field(strict=True, ge=0, le=OUTPUT_LIMIT)
    stderr_bytes: int = Field(strict=True, ge=0, le=OUTPUT_LIMIT)


class ProcessExit(BaseModel):
    """Final status and output collected once at EOF."""

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)
    process_id: UUID
    exit_status: int = Field(strict=True, ge=0, le=255)
    stdout: bytes = Field(strict=True, max_length=OUTPUT_LIMIT, repr=False)
    stderr: bytes = Field(strict=True, max_length=OUTPUT_LIMIT, repr=False)


class InferenceProcess:
    """Control a session's noninteractive process across explicit detachment."""

    def __init__(
        self,
        call: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> None:
        self._call = call

    async def start(self, command: str) -> UUID:
        """Start once, with stdin closed and access to the session's inference connection."""
        result = await self._call(
            "inference.start", {"version": PROTOCOL_VERSION, "command": command}
        )
        return UUID(result["process_id"])

    async def wait(self, process_id: UUID) -> InferenceWait | ProcessExit:
        """Wait for a pending request or exit, releasing the control lock between polls."""
        while True:
            result = await self._call("inference.wait", {"process_id": str(process_id)})
            if not result:
                continue
            if "exit_status" in result:
                for key in ("stdout", "stderr"):
                    result[key] = base64.b64decode(result[key], validate=True)
                receipt = ProcessExit.model_validate(result)
            else:
                receipt = InferenceWait.model_validate(result)
            if receipt.process_id != process_id:
                raise ValueError("inference.wait returned the wrong process")
            return receipt

    async def detach(self, wait: InferenceWait) -> None:
        """Permit an intentional disconnect while this exact HTTP call is waiting."""
        await self._call("inference.detach", wait.model_dump(mode="json"))

    async def resume(self, wait: InferenceWait) -> None:
        """Verify the original process, request and output positions on reattachment."""
        await self._call("inference.resume", wait.model_dump(mode="json"))

    async def deliver(self, wait: InferenceWait, *, status: int, body: bytes) -> None:
        """Stage a bounded reply and commit it once to the waiting HTTP client."""
        if status != 200 and not 400 <= status <= 599:
            raise ValueError("expected HTTP 200 or an API error status")
        if not 0 < len(body) <= BODY_LIMIT:
            raise ValueError("response must be nonempty and at most 16 MiB")
        cursor = wait.model_dump(mode="json")
        for offset in range(0, len(body), CHUNK_SIZE):
            await self._call(
                "inference.stage",
                {
                    "wait": cursor,
                    "offset": offset,
                    "data": base64.b64encode(body[offset : offset + CHUNK_SIZE]).decode("ascii"),
                },
            )
        await self._call(
            "inference.commit",
            {
                "wait": cursor,
                "status": status,
                "length": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
            },
        )

    async def advance(self, wait: InferenceWait) -> None:
        """Release a waiting follow-up once the controller has rearmed admission."""
        await self._call("inference.advance", wait.model_dump(mode="json"))

    async def cancel(self, process_id: UUID) -> None:
        """Cancel the process and discard any undelivered response."""
        await self._call("inference.cancel", {"process_id": str(process_id)})
