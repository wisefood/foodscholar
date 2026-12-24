"""Every upstream call is bounded and the API has probes (FS-9).

No timeout on Groq (the SDK takes None as "never"), none on Redis, ES tuning
commented out, chat handlers calling the model on the event loop, and no
endpoint a probe could use without touching Elasticsearch.
"""
import asyncio
import inspect
import os
import threading
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from config import config


class ModelTimeoutTests(unittest.TestCase):
    def test_groq_clients_get_a_timeout_and_bounded_retries(self):
        from backend import groq as groq_module

        captured = {}

        class _FakeChatGroq:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        with patch.object(groq_module, "ChatGroq", _FakeChatGroq), \
                patch.dict(config.settings, {"QA_MODEL_TIMEOUT_SECONDS": 42.0}):
            groq_module.GroqConnectionPool().get_client(model="openai/gpt-oss-20b")
        self.assertEqual(captured["timeout"], 42.0)
        self.assertEqual(captured["max_retries"], 2)

    def test_caller_may_still_choose_a_longer_timeout(self):
        from backend import groq as groq_module

        captured = {}

        class _FakeChatGroq:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        with patch.object(groq_module, "ChatGroq", _FakeChatGroq):
            groq_module.GroqConnectionPool().get_client(model="openai/gpt-oss-20b", timeout=120)
        self.assertEqual(captured["timeout"], 120)


class RedisTimeoutTests(unittest.TestCase):
    def _fresh(self):
        from backend.redis import RedisClientSingleton

        instance = object.__new__(RedisClientSingleton)
        instance._initialize()  # builds pools; connects lazily
        return instance

    def test_pools_have_socket_timeouts_and_block_instead_of_failing(self):
        import redis

        instance = self._fresh()
        kwargs = instance._pool.connection_kwargs
        self.assertIsInstance(instance._pool, redis.BlockingConnectionPool)
        self.assertEqual(kwargs["socket_timeout"], config.settings["REDIS_SOCKET_TIMEOUT_SECONDS"])
        self.assertEqual(
            kwargs["socket_connect_timeout"], config.settings["REDIS_CONNECT_TIMEOUT_SECONDS"]
        )

    def test_blocking_pops_get_a_read_timeout_longer_than_any_poll(self):
        with patch.dict(config.settings, {"GUIDELINE_WORKER_POLL_INTERVAL": 30}):
            instance = self._fresh()
        timeout = instance._blocking_pool.connection_kwargs["socket_timeout"]
        self.assertGreater(timeout, 30)

    def test_blocking_client_of_keeps_test_doubles_working(self):
        from backend.redis import blocking_client_of

        class _Double:
            client = object()

        self.assertIs(blocking_client_of(_Double()), _Double.client)
        instance = self._fresh()
        self.assertIs(blocking_client_of(instance), instance.blocking_client)


class ElasticTimeoutTests(unittest.TestCase):
    def test_client_is_built_with_a_timeout_and_retries(self):
        from backend import elastic

        captured = {}

        def fake_es(**kwargs):
            captured.update(kwargs)
            return object()

        singleton = elastic.ElasticsearchClientSingleton()
        saved = singleton._client
        singleton._client = None
        try:
            with patch.object(elastic, "Elasticsearch", side_effect=fake_es):
                singleton.client
        finally:
            singleton._client = saved
        self.assertEqual(captured["request_timeout"], config.settings["ES_REQUEST_TIMEOUT_SECONDS"])
        self.assertTrue(captured["retry_on_timeout"])


class EventLoopTests(unittest.TestCase):
    def test_session_handlers_do_not_run_on_the_event_loop(self):
        import api.v1.sessions as sessions_api

        for name in ("start_session", "chat", "get_user_sessions", "get_history"):
            self.assertFalse(
                inspect.iscoroutinefunction(getattr(sessions_api, name)), name
            )

    def test_learn_generation_runs_on_its_own_pool_with_the_identity(self):
        import api.v1.qa as qa_api
        import identity

        seen = {}

        def work(**kwargs):
            seen["thread"] = threading.current_thread().name
            seen["who"] = identity.current()
            return kwargs

        async def run():
            token = identity.set_current(identity.Identity(sub="user-1"))
            try:
                return await qa_api._run_learn(work, language="en")
            finally:
                identity.reset_current(token)

        self.assertEqual(asyncio.run(run()), {"language": "en"})
        self.assertTrue(seen["thread"].startswith("learn"))
        self.assertEqual(seen["who"].sub, "user-1")


class ProbeTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("GROQ_API_KEY", "gsk_test_not_used")
        from _isolation import own_modules_first

        own_modules_first()
        import app as app_module

        self.app_module = app_module

    def test_liveness_touches_nothing(self):
        client = TestClient(self.app_module.app)  # no lifespan: no DB, no workers
        with patch.object(self.app_module, "_redis_ping", side_effect=AssertionError), \
                patch.object(self.app_module, "_postgres_ping", side_effect=AssertionError):
            response = client.get("/health/live")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "alive"})

    def test_readiness_reports_dependencies_and_waits_for_startup(self):
        client = TestClient(self.app_module.app)

        def down():
            raise ConnectionError("redis down")

        with patch.object(self.app_module, "_redis_ping", side_effect=down), \
                patch.object(self.app_module, "_postgres_ping", return_value=None):
            starting = client.get("/health/ready")
            with patch.dict(self.app_module._STARTUP, {"done": True}):
                ready = client.get("/health/ready")
        self.assertEqual(starting.status_code, 503)
        self.assertEqual(ready.status_code, 200)
        self.assertEqual(
            ready.json()["checks"],
            {"redis": {"ok": False, "error": "ConnectionError"}, "postgres": {"ok": True}},
        )


if __name__ == "__main__":
    unittest.main()
