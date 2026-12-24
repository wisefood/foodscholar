"""Serve a pipeline over SSE without ever cancelling it for being quiet.

The stream used to read the pipeline with
``asyncio.wait_for(events.__anext__(), timeout=heartbeat)``. On a quiet stretch
``wait_for`` cancels what it waits on, and what it waited on was the
pipeline's own ``__anext__``: the CancelledError landed inside the planner, a
retrieval gather or a model call, the generator died, and the stream ended
with no ``done`` and no ``error``. Any step slower than the heartbeat (a Groq
retry honouring retry-after, a slow reasoning call, the first graph question
loading its embedder) killed the answer, while the model calls already started
kept running, and were billed, in worker threads.

Here the pipeline runs as its own task and feeds a queue. Only the read of the
queue is timed: a timeout there sends a keep-alive and waits again, and the
pipeline never notices. The stream always ends with a terminal event: the
pipeline's own (``done`` / ``clarification`` / ``error``), or an ``error``
when the pipeline failed, ended without one, or ran past the overall deadline.
When the client goes away (or the deadline passes) the pipeline task is
cancelled, which stops the model calls it was awaiting instead of leaving them
to run for nobody.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator, Callable, Optional

from services.qa_pipeline.events import (
    SSE_HEARTBEAT_FRAME,
    PipelineEvent,
    sse_format,
)

logger = logging.getLogger(__name__)

_END = object()


class _Failure:
    __slots__ = ("exc",)

    def __init__(self, exc: BaseException):
        self.exc = exc


def error_event(
    detail: str = "Error generating answer. Please try again.",
    *,
    cause: Optional[str] = None,
    retryable: bool = True,
) -> PipelineEvent:
    """The terminal error every failure path ends with (generic wording)."""
    data = {
        "title": "Error generating answer",
        "detail": detail,
        # Server-side failure, not the asker's: the gateway may use this to
        # not count the attempt against a guest budget.
        "retryable": retryable,
    }
    if cause:
        data["cause"] = cause
    return PipelineEvent(name="error", data=data)


async def sse_frames(
    events_factory: Callable[[], AsyncIterator[PipelineEvent]],
    *,
    heartbeat_seconds: float,
    deadline_seconds: Optional[float] = None,
) -> AsyncIterator[str]:
    """SSE frames for one pipeline run: events, keep-alives, one terminal event."""
    queue: "asyncio.Queue" = asyncio.Queue()

    async def produce() -> None:
        events = None
        try:
            events = events_factory()
            async for event in events:
                queue.put_nowait(event)
                if event.is_terminal:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported as an event
            queue.put_nowait(_Failure(exc))
        finally:
            # Close the generator here, in this task's context, so context
            # managers inside it (the ablation overlay) unwind where they
            # were entered rather than in a finalizer later.
            aclose = getattr(events, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except BaseException:  # noqa: BLE001 - best-effort cleanup
                    pass
            # The queue is unbounded: nothing here waits on the reader.
            queue.put_nowait(_END)

    producer = asyncio.create_task(produce(), name="qa-pipeline")
    started = time.monotonic()
    heartbeat = max(float(heartbeat_seconds), 0.01)
    terminal_sent = False

    try:
        while True:
            wait = heartbeat
            if deadline_seconds:
                remaining = deadline_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    logger.error(
                        "qa.stream_deadline",
                        extra={"deadline_seconds": deadline_seconds},
                    )
                    producer.cancel()
                    terminal_sent = True
                    yield sse_format(
                        error_event(
                            "The answer took too long. Please try again.",
                            cause="Timeout",
                        )
                    )
                    return
                wait = min(wait, remaining)
            try:
                # Cancelling a Queue.get on timeout is safe: it is only the
                # read that is abandoned, never the pipeline.
                item = await asyncio.wait_for(queue.get(), timeout=wait)
            except asyncio.TimeoutError:
                if deadline_seconds and time.monotonic() - started >= deadline_seconds:
                    continue  # the deadline branch above reports it
                yield SSE_HEARTBEAT_FRAME
                continue

            if item is _END:
                if not terminal_sent:
                    logger.error("qa.stream_ended_without_terminal_event")
                    terminal_sent = True
                    yield sse_format(error_event(cause="NoAnswer"))
                return
            if isinstance(item, _Failure):
                logger.error(
                    "Error in ask_question_stream: %s",
                    item.exc,
                    exc_info=(type(item.exc), item.exc, item.exc.__traceback__),
                )
                terminal_sent = True
                yield sse_format(error_event(cause=item.exc.__class__.__name__))
                return

            yield sse_format(item)
            if item.is_terminal:
                terminal_sent = True
                return
    finally:
        # Client disconnect (this generator cancelled or closed), deadline, or
        # a normal end: a pipeline still running has nobody to answer.
        if not producer.done():
            producer.cancel()
            logger.info("qa.stream_pipeline_cancelled")
