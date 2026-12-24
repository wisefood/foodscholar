"""Account deletion reaches FoodScholar's stored questions (FS-12)."""
import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

import access
import identity
from config import config
from routers.generic import install_error_handler

SECRET = "privacy-test-secret"


class _Result:
    def __init__(self, rowcount):
        self.rowcount = rowcount


class _Session:
    def __init__(self, log):
        self.log = log

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def execute(self, statement):
        from sqlalchemy.dialects import postgresql

        sql = str(statement.compile(dialect=postgresql.dialect(),
                                    compile_kwargs={"literal_binds": True}))
        self.log.append(sql)
        return _Result(2)

    async def commit(self):
        self.log.append("COMMIT")


class _Redis:
    def __init__(self, data):
        self.data = data

    def scan_iter(self, match=None, count=None):
        prefix = match.rstrip("*")
        return [k for k in list(self.data) if k.startswith(prefix)]

    def get(self, key):
        return self.data.get(key)

    def delete(self, *keys):
        for key in keys:
            self.data.pop(key, None)


class EraseServiceTests(unittest.TestCase):
    def test_questions_feedback_sessions_and_threads_are_erased(self):
        from services import privacy_service

        log = []
        redis_data = {
            "qa_thread_owner:t-mine": json.dumps({"owner": "user:u1"}),
            "qa_conversation:t-mine": "{}",
            "qa_thread_owner:t-member": json.dumps({"owner": "member:m1"}),
            "qa_notes:t-member": "{}",
            "qa_thread_owner:t-other": json.dumps({"owner": "user:u2"}),
            "qa_conversation:t-other": "{}",
        }
        with patch("backend.postgres.POSTGRES_ASYNC_SESSION_FACTORY",
                   return_value=lambda: _Session(log)), \
                patch("backend.redis.RedisClientSingleton") as singleton, \
                patch("services.session_store.SESSION_STORE.list_user_sessions",
                      return_value=["s1", "s2"]), \
                patch("services.session_store.SESSION_STORE.delete", return_value=True):
            singleton.return_value.client = _Redis(redis_data)
            summary = asyncio.run(privacy_service.erase_user("u1", ["m1", "m1", ""]))

        sql = "\n".join(log)
        self.assertIn("DELETE FROM foodscholar.qa_feedback", sql)
        self.assertIn("DELETE FROM foodscholar.qa_requests", sql)
        self.assertIn("UPDATE foodscholar.qa_feedback SET reason=NULL, user_id=NULL, member_id=NULL", sql)
        self.assertIn("'u1'", sql)
        self.assertIn("'m1'", sql)
        self.assertTrue(log[-1] == "COMMIT")
        self.assertEqual(summary["questions_deleted"], 2)
        self.assertEqual(summary["chat_sessions_deleted"], 2)
        self.assertEqual(summary["threads_deleted"], 2)
        self.assertEqual(summary["member_ids"], ["m1"])
        self.assertEqual(summary["failures"], [])
        # Someone else's thread is untouched.
        self.assertIn("qa_conversation:t-other", redis_data)
        self.assertNotIn("qa_conversation:t-mine", redis_data)
        self.assertNotIn("qa_notes:t-member", redis_data)

    def test_a_failing_step_is_reported_not_raised(self):
        from services import privacy_service

        with patch.object(privacy_service, "_erase_rows", AsyncMock(side_effect=RuntimeError)), \
                patch.object(privacy_service, "_erase_chat_sessions", return_value=0), \
                patch.object(privacy_service, "_erase_threads", return_value=0):
            summary = asyncio.run(privacy_service.erase_user("u1"))
        self.assertEqual(summary["failures"], ["questions"])


class EraseRouteTests(unittest.TestCase):
    def setUp(self):
        import api.v1.privacy as privacy_api

        self.api = privacy_api
        app = FastAPI(dependencies=[Depends(access.enforce_route_policy)])
        install_error_handler(app)
        app.include_router(privacy_api.router, prefix="/api/v1")
        app.add_middleware(identity.IdentityMiddleware)
        self.client = TestClient(app, raise_server_exceptions=False)
        self.erase = AsyncMock(return_value={"ok": True})
        patcher = patch.object(privacy_api, "erase_user", self.erase)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _as(self, sub, roles=()):
        return {identity.HEADER: identity.sign(sub, None, roles, key=SECRET)}

    def test_only_the_subject_or_an_admin_when_enforcing(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}):
            nobody = self.client.delete("/api/v1/privacy/users/u1")
            other = self.client.delete("/api/v1/privacy/users/u1", headers=self._as("u2"))
            own = self.client.delete(
                "/api/v1/privacy/users/u1?member_id=m1&member_id=m2", headers=self._as("u1")
            )
            admin = self.client.delete(
                "/api/v1/privacy/users/u1", headers=self._as("ops", ["admin"])
            )
        self.assertEqual(nobody.status_code, 401)
        self.assertEqual(other.status_code, 403)
        self.assertEqual(own.status_code, 200, own.text)
        self.assertEqual(admin.status_code, 200)
        self.erase.assert_any_await("u1", ["m1", "m2"])

    def test_open_when_assertions_are_off(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": ""}):
            r = self.client.delete("/api/v1/privacy/users/u1")
        self.assertEqual(r.status_code, 200)


if __name__ == "__main__":
    unittest.main()
