"""The SSE stream never cancels the pipeline for being quiet (FS-1).

Before: each read of the pipeline was wrapped in ``asyncio.wait_for``, which
cancelled the pipeline's own ``__anext__`` on a quiet stretch. A step slower
than the heartbeat killed the answer and the stream ended with no terminal
event. These tests pin the replacement: a producer task feeding a queue, a
terminal event on every path, and cancellation only when nobody is listening.
"""
import asyncio
import json
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.qa_pipeline.events import SSE_HEARTBEAT_FRAME, PipelineEvent
from services.qa_pipeline.streaming import sse_frames


def _parse(frames):
    events = []
    heartbeats = 0
    for frame in frames:
        if frame == SSE_HEARTBEAT_FRAME:
            heartbeats += 1
            continue
        lines = frame.strip().split("\n")
        name = lines[0][len("event: "):]
        data = json.loads(lines[1][len("data: "):])
        events.append((name, data))
    return events, heartbeats


async def _collect(gen):
    return [frame async for frame in gen]


class SseFramesTests(unittest.TestCase):
    def test_slow_step_gets_heartbeats_and_still_answers(self):
        async def slow_pipeline():
            yield PipelineEvent("stage.plan", {})
            await asyncio.sleep(0.25)  # far longer than the heartbeat
            yield PipelineEvent("answer_delta", {"text": "Oats are fine."})
            yield PipelineEvent("done", {"ok": True})

        frames = asyncio.run(
            _collect(sse_frames(slow_pipeline, heartbeat_seconds=0.05))
        )
        events, heartbeats = _parse(frames)
        self.assertGreaterEqual(heartbeats, 2)
        self.assertEqual(
            [name for name, _ in events], ["stage.plan", "answer_delta", "done"]
        )

    def test_slow_step_in_a_worker_thread_is_not_cancelled(self):
        """The exact shape that used to die: a to_thread call mid-pipeline."""
        import time as _time

        async def threaded_pipeline():
            yield PipelineEvent("stage.plan", {})
            result = await asyncio.to_thread(lambda: (_time.sleep(0.2), "x")[1])
            yield PipelineEvent("done", {"result": result})

        frames = asyncio.run(
            _collect(sse_frames(threaded_pipeline, heartbeat_seconds=0.05))
        )
        events, heartbeats = _parse(frames)
        self.assertGreaterEqual(heartbeats, 1)
        self.assertEqual(events[-1], ("done", {"result": "x"}))

    def test_pipeline_ending_without_terminal_event_ends_with_error(self):
        async def truncated():
            yield PipelineEvent("stage.plan", {})

        events, _ = _parse(
            asyncio.run(_collect(sse_frames(truncated, heartbeat_seconds=1)))
        )
        self.assertEqual(events[-1][0], "error")
        self.assertTrue(events[-1][1]["retryable"])

    def test_pipeline_exception_ends_with_generic_error(self):
        async def broken():
            yield PipelineEvent("stage.plan", {})
            raise RuntimeError("groq said: org_123 over limit at host x")

        events, _ = _parse(
            asyncio.run(_collect(sse_frames(broken, heartbeat_seconds=1)))
        )
        self.assertEqual(events[-1][0], "error")
        self.assertNotIn("org_123", json.dumps(events[-1][1]))
        self.assertEqual(events[-1][1]["cause"], "RuntimeError")

    def test_deadline_ends_with_error_and_cancels_the_pipeline(self):
        state = {"cancelled": False}

        async def endless():
            yield PipelineEvent("stage.plan", {})
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            yield PipelineEvent("done", {})  # pragma: no cover

        async def run():
            frames = await _collect(
                sse_frames(endless, heartbeat_seconds=0.05, deadline_seconds=0.2)
            )
            await asyncio.sleep(0.05)  # let the cancellation land
            return frames

        events, _ = _parse(asyncio.run(run()))
        self.assertEqual(events[-1][0], "error")
        self.assertEqual(events[-1][1]["cause"], "Timeout")
        self.assertTrue(state["cancelled"])

    def test_client_disconnect_cancels_the_pipeline(self):
        state = {"cancelled": False}

        async def long_answer():
            yield PipelineEvent("stage.plan", {})
            try:
                await asyncio.sleep(10)  # stands in for a model call
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            yield PipelineEvent("done", {})  # pragma: no cover

        async def run():
            gen = sse_frames(long_answer, heartbeat_seconds=5)
            first = await gen.__anext__()
            await gen.aclose()  # what Starlette does when the client goes away
            await asyncio.sleep(0.05)
            return first

        first = asyncio.run(run())
        self.assertIn("stage.plan", first)
        self.assertTrue(state["cancelled"])

    def test_cancelled_reader_cancels_the_pipeline(self):
        """Starlette cancels the response task on disconnect, mid-read."""
        state = {"cancelled": False}

        async def long_answer():
            yield PipelineEvent("stage.plan", {})
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise
            yield PipelineEvent("done", {})  # pragma: no cover

        async def run():
            async def consume():
                async for _ in sse_frames(long_answer, heartbeat_seconds=5):
                    pass

            task = asyncio.create_task(consume())
            await asyncio.sleep(0.1)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            await asyncio.sleep(0.05)

        asyncio.run(run())
        self.assertTrue(state["cancelled"])

    def test_nothing_after_the_terminal_event(self):
        async def chatty():
            yield PipelineEvent("clarification", {"needs_clarification": True})
            yield PipelineEvent("done", {})  # pragma: no cover

        events, _ = _parse(
            asyncio.run(_collect(sse_frames(chatty, heartbeat_seconds=1)))
        )
        self.assertEqual([n for n, _ in events], ["clarification"])


class SseEndpointHeartbeatTests(unittest.TestCase):
    def test_endpoint_survives_a_step_slower_than_the_heartbeat(self):
        import api.v1.qa as qa_api
        from config import config

        app = FastAPI()
        app.include_router(qa_api.router, prefix="/api/v1")

        async def slow_pipeline(_request):
            yield PipelineEvent("stage.start", {"request_id": "r1", "seq": 0})
            await asyncio.sleep(1.2)
            yield PipelineEvent("done", {"request_id": "r1", "seq": 1})

        with patch.object(
            qa_api.qa_service, "run_pipeline", side_effect=slow_pipeline
        ), patch.dict(config.settings, {"QA_STREAM_HEARTBEAT_SECONDS": 1}):
            client = TestClient(app)
            with client.stream(
                "POST",
                "/api/v1/qa/ask/stream",
                json={"question": "Are whole grains healthy?"},
            ) as response:
                body = "".join(response.iter_text())

        self.assertIn(": keep-alive", body)
        self.assertIn("event: done", body)


if __name__ == "__main__":
    unittest.main()
