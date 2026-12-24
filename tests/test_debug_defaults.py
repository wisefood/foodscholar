"""Debug output is off unless asked for, and never carries personal data (FS-5).

DEBUG used to default to true and production never set it: SQLAlchemy logged
every statement with its parameters (questions, user and member ids, answers)
and FastAPI answered unhandled errors with a traceback page.
"""
import os
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient


class DebugDefaultTests(unittest.TestCase):
    def _fresh_config(self, env):
        from config import Config

        with patch.dict(os.environ, env, clear=False):
            for key in ("DEBUG", "SQL_ECHO"):
                if key not in env:
                    os.environ.pop(key, None)
            cfg = Config()
            cfg.setup()
        return cfg

    def test_debug_and_sql_echo_default_off(self):
        cfg = self._fresh_config({})
        self.assertFalse(cfg.settings["DEBUG"])
        self.assertFalse(cfg.settings["SQL_ECHO"])

    def test_debug_does_not_turn_on_sql_echo(self):
        cfg = self._fresh_config({"DEBUG": "true"})
        self.assertTrue(cfg.settings["DEBUG"])
        self.assertFalse(cfg.settings["SQL_ECHO"])

    def test_engines_hide_parameters_and_follow_sql_echo_only(self):
        from _isolation import own_modules_first

        own_modules_first()
        from backend import postgres
        from config import config

        calls = []
        singleton = postgres.PostgresConnectionSingleton
        saved = (singleton._async_engine, singleton._sync_engine)

        def fake_engine(url, **kwargs):
            calls.append(kwargs)
            return object()

        with patch.object(postgres, "create_async_engine", side_effect=fake_engine), \
                patch.object(postgres, "create_engine", side_effect=fake_engine), \
                patch.dict(config.settings, {"DEBUG": True, "SQL_ECHO": False}):
            postgres.PostgresConnectionSingleton._initialize_async_engine()
            postgres.PostgresConnectionSingleton._initialize_sync_engine()
        singleton._async_engine, singleton._sync_engine = saved

        self.assertEqual(len(calls), 2)
        for kwargs in calls:
            self.assertIs(kwargs["hide_parameters"], True)
            self.assertIs(kwargs["echo"], False)

    def test_unhandled_error_is_generic_without_traceback(self):
        from routers.generic import install_error_handler

        app = FastAPI(debug=False)
        install_error_handler(app)

        @app.get("/boom")
        async def boom():
            raise RuntimeError("password=hunter2 at db-rw.wf-prod:5432")

        client = TestClient(app, raise_server_exceptions=False)
        response = client.get("/boom")
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("hunter2", response.text)
        self.assertNotIn("Traceback", response.text)


if __name__ == "__main__":
    unittest.main()
