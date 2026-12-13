"""A place a run reports to that fails never fails the run: the local span directory, the
HUD telemetry service, and the platform's job and trace records. A report retried until
it lands arrives intact; one given up on leaves a warning."""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING

import pytest

from hud import Environment, Task
from hud.agents import Agent
from hud.eval.run import rollout
from hud.runtime import LocalRuntime, Runtime
from hud.telemetry import flush
from hud.types import TraceFailure
from tests.fixtures.agents import ScriptedAgent
from tests.fixtures.environments import checked
from tests.fixtures.services import Reply

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from hud import Run
    from hud.utils.serialization import JsonObject
    from tests.conftest import HudEnv
    from tests.fixtures.services import FakeServices, Request


async def test_a_runtime_failure_at_the_rollout_deadline_is_retried_with_its_classification(
    reporting: FakeServices, tmp_path: Path
) -> None:
    trace_id = uuid.uuid4().hex
    path = f"/v2/trace/{trace_id}/exit"
    reporting.route("api", "POST", path, Reply(status=503, json={}), Reply(status=200, json={}))
    release = asyncio.Event()
    closed = asyncio.Event()

    class EndpointFile:
        failure: TraceFailure | None = None

        def rollout_failure(self, requested_trace: str) -> TraceFailure | None:
            assert requested_trace == trace_id
            return self.failure

        @asynccontextmanager
        async def __call__(self, task: Task) -> AsyncGenerator[Runtime]:
            try:
                url = (tmp_path / "control-url").read_text().strip()
            except FileNotFoundError:
                self.failure = TraceFailure(
                    code="runtime_unavailable",
                    source="provider",
                    public_message="Runtime unavailable",
                )
                try:
                    await asyncio.Event().wait()
                finally:
                    await release.wait()
                    closed.set()
                raise
            yield Runtime(url)

    try:
        trace = await rollout(
            Task(env="checked", id="check"),
            ScriptedAgent("yes"),
            runtime=EndpointFile(),
            trace_id=trace_id,
            job_id=uuid.uuid4().hex,
            rollout_timeout=0.3,
        )
        expected = {
            "status": "error",
            "stop_reason": "timeout",
            "error": "Runtime unavailable",
            "error_code": "runtime_unavailable",
            "error_source": "provider",
        }
        assert reporting.bodies("api", "POST", path) == [expected, expected]
        assert {
            key: value for key, value in trace.exit_payload().items() if value is not None
        } == expected
        assert not closed.is_set()
    finally:
        release.set()
        await asyncio.wait_for(closed.wait(), 5)


@pytest.mark.parametrize("fault", ["provider-failure", "timeout", "cancellation", "reporter-only"])
async def test_a_valid_grade_in_flight_survives_a_runtime_failure(
    reporting: FakeServices,
    fault: str,
) -> None:
    trace_id = uuid.uuid4().hex
    grading = asyncio.Event()
    reply = asyncio.Event()
    env = Environment("grading")

    @env.template(id="delayed")
    async def delayed() -> AsyncGenerator[str | float]:
        yield "Answer"
        grading.set()
        # The task has evaluated the answer and can return it even during shutdown.
        with suppress(asyncio.CancelledError):
            await reply.wait()
        yield 1.0

    class TimedRuntime(LocalRuntime):
        failure: TraceFailure | None = None

        def rollout_failure(self, trace_id: str) -> TraceFailure | None:
            return self.failure

    class SupervisedRuntime(TimedRuntime):
        receipt: JsonObject | None = None

        def rollout_graded(self, trace_id: str, outcome: JsonObject) -> None:
            self.receipt = outcome

    provider = TimedRuntime(env) if fault == "reporter-only" else SupervisedRuntime(env)
    task = asyncio.create_task(
        rollout(
            Task(env=env.name, id="delayed"),
            ScriptedAgent("yes"),
            runtime=provider,
            trace_id=trace_id,
            rollout_timeout=1 if fault == "timeout" else None,
        )
    )
    try:
        await asyncio.wait_for(grading.wait(), 5)
        provider.failure = TraceFailure(
            code="run_timeout", source="user", public_message="Run expired"
        )
    finally:
        if fault == "cancellation":
            task.cancel()
        elif fault != "timeout":
            reply.set()
    if fault == "cancellation":
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        trace = await task
        assert trace.status == "completed" and trace.reward == 1.0
    (outcome,) = reporting.bodies("api", "POST", f"/v2/trace/{trace_id}/exit")
    assert set(outcome) == {"status", "reward", "evaluation_result"}
    assert (outcome["status"], outcome["reward"], outcome["evaluation_result"]["score"]) == (
        "completed",
        1.0,
        1.0,
    )
    if isinstance(provider, SupervisedRuntime):
        assert provider.receipt is not None
        assert {k: v for k, v in provider.receipt.items() if v is not None} == outcome


@pytest.mark.parametrize("fault", ["cleanup-error", "cleanup-deadline", "cancellation"])
async def test_a_supervised_grade_survives_a_later_cleanup_failure(
    reporting: FakeServices, fault: str
) -> None:
    trace_id = uuid.uuid4().hex
    grades: list[JsonObject] = []
    release = asyncio.Event()
    cleaning = asyncio.Event()
    closed = asyncio.Event()

    class SupervisedRuntime:
        def rollout_graded(self, graded_trace_id: str, outcome: JsonObject) -> None:
            assert graded_trace_id == trace_id
            grades.append(outcome)

        @asynccontextmanager
        async def __call__(self, task: Task) -> AsyncGenerator[Runtime]:
            async with LocalRuntime(checked())(task) as runtime:
                yield runtime
            try:
                cleaning.set()
                if fault != "cleanup-error":
                    await release.wait()
                raise ConnectionError("cleanup failed")
            finally:
                closed.set()

    try:
        pending = asyncio.create_task(
            rollout(
                Task(env="checked", id="check"),
                ScriptedAgent("wrong"),
                runtime=SupervisedRuntime(),
                trace_id=trace_id,
                job_id=uuid.uuid4().hex,
                rollout_timeout=2,
            )
        )
        if fault == "cancellation":
            await asyncio.wait_for(cleaning.wait(), 5)
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
        else:
            trace = await pending
            assert trace.stop_reason is None and trace.error is None
        (outcome,) = reporting.bodies("api", "POST", f"/v2/trace/{trace_id}/exit")
        (retained,) = grades
        assert outcome == {key: value for key, value in retained.items() if value is not None}
        assert (outcome["status"], outcome["reward"], outcome["evaluation_result"]["score"]) == (
            "completed",
            0.0,
            0.0,
        )
    finally:
        release.set()
        await asyncio.wait_for(closed.wait(), 5)


async def test_a_span_directory_that_cannot_be_created_does_not_fail_the_run(
    reporting: FakeServices, hud_env: HudEnv, tmp_path: Path
) -> None:
    (tmp_path / "a-file").write_text("")
    hud_env.set(HUD_TRACE_DIR=str(tmp_path / "a-file" / "spans"))

    job = await Task(env="checked", id="check").run(
        ScriptedAgent("yes"), runtime=LocalRuntime(checked())
    )

    assert (job.reward, job.traces[0].status) == (1.0, "completed")


async def test_a_telemetry_service_that_is_down_does_not_fail_the_run(
    reporting: FakeServices, hud_env: HudEnv
) -> None:
    hud_env.set(HUD_TELEMETRY_URL="http://127.0.0.1:9")

    job = await Task(env="checked", id="check").run(
        ScriptedAgent("yes"), runtime=LocalRuntime(checked())
    )
    assert flush(timeout=10)

    assert (job.reward, job.traces[0].status) == (1.0, "completed")


@pytest.mark.parametrize(
    ("service", "path", "statuses", "gave_up"),
    [
        ("telemetry", "/trace/{id}/telemetry-upload", [503, 503, 200], False),
        ("api", "/v2/trace/job/{id}/enter", [500, 200], False),
        ("api", "/v2/trace/job/{id}/enter", [500], True),
    ],
    ids=[
        "span-uploads-answered-503-until-they-land",
        "a-job-report-rejected-once",
        "a-job-report-rejected-twice",
    ],
)
async def test_a_rejected_report_is_retried_intact_and_never_fails_the_run(
    service: str,
    path: str,
    statuses: list[int],
    gave_up: bool,
    reporting: FakeServices,
    caplog: pytest.LogCaptureFixture,
) -> None:
    reporting.route(service, "POST", path, *(Reply(status=code, json={}) for code in statuses))

    job = await Task(env="checked", id="check").run(
        ScriptedAgent("yes"), runtime=LocalRuntime(checked())
    )
    assert flush(timeout=10)

    first, *retries = reporting.requests(service, "POST", path)
    warned = any(r.name == "hud.eval.job" and r.levelno == logging.WARNING for r in caplog.records)
    assert (job.reward, job.traces[0].status) == (1.0, "completed")
    assert retries
    assert retries[-1].json == first.json
    assert warned is gave_up


@pytest.mark.parametrize("during_run", [True, False], ids=["cancelled", "graded"])
async def test_cancellation_during_trace_delivery_preserves_the_original_exit(
    reporting: FakeServices, during_run: bool
) -> None:
    loop = asyncio.get_running_loop()
    running = asyncio.Event()
    path = "/v2/trace/{id}/exit"

    class Answer(Agent):
        async def __call__(self, run: Run) -> None:
            running.set()
            if during_run:
                await asyncio.Event().wait()
            run.trace.content = "yes"

    def interrupt_first_attempt(request: Request) -> Reply:
        if len(reporting.requests("api", "POST", request.path)) == 1:
            loop.call_soon_threadsafe(pending.cancel, "during delivery")
            return Reply(status=503, json={})
        return Reply(json={})

    reporting.route("api", "POST", path, handler=interrupt_first_attempt)
    pending = asyncio.create_task(
        rollout(Task(env="checked", id="check"), Answer(), runtime=LocalRuntime(checked()))
    )
    if during_run:
        await asyncio.wait_for(running.wait(), 5)
        pending.cancel("during run")
    with pytest.raises(asyncio.CancelledError) as caught:
        await pending

    first, retry = reporting.requests("api", "POST", path)
    assert (retry.path, retry.json) == (first.path, first.json)
    assert retry.json["status"] == ("cancelled" if during_run else "completed")
    assert str(caught.value) == ("during run" if during_run else "during delivery")
