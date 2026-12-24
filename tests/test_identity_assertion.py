"""The gateway's signed identity, and the route policies it switches on (FS-6).

Contract (agreed with the gateway): header ``X-WiseFood-Identity:
v1.<payload_b64>.<sig_hex>``, payload compact sorted JSON ``{aud, exp, member,
roles, sub}`` base64url without padding, sig = hex HMAC-SHA256(secret,
"v1." + payload_b64).
"""
import base64
import hashlib
import hmac
import json
import os
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

import access
import identity
from config import config
from routers.generic import install_error_handler

SECRET = "s3cret-for-tests"


def _assert_with(payload, key=SECRET):
    """Build an assertion by hand, exactly as the contract describes."""
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    b64 = base64.urlsafe_b64encode(body.encode()).decode().rstrip("=")
    sig = hmac.new(key.encode(), f"v1.{b64}".encode(), hashlib.sha256).hexdigest()
    return f"v1.{b64}.{sig}"


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.now = 1_800_000_000

    def _payload(self, **overrides):
        payload = {
            "aud": "foodscholar",
            "exp": self.now + 300,
            "member": "m-1",
            "roles": ["expert"],
            "sub": "user-1",
        }
        payload.update(overrides)
        return payload

    def test_valid_assertion(self):
        who = identity.verify(_assert_with(self._payload()), key=SECRET, now=self.now)
        self.assertEqual(who.sub, "user-1")
        self.assertEqual(who.member, "m-1")
        self.assertEqual(who.roles, ("expert",))
        self.assertFalse(who.is_admin)

    def test_sign_matches_the_contract_byte_for_byte(self):
        minted = identity.sign("user-1", "m-1", ["Expert"], key=SECRET, ttl=300, now=self.now)
        self.assertEqual(minted, _assert_with(self._payload()))

    def test_bad_signature(self):
        token = _assert_with(self._payload(), key="another-key")
        with self.assertRaises(identity.AssertionInvalid):
            identity.verify(token, key=SECRET, now=self.now)

    def test_expired(self):
        token = _assert_with(self._payload(exp=self.now - 31))
        with self.assertRaises(identity.AssertionInvalid):
            identity.verify(token, key=SECRET, now=self.now)

    def test_clock_skew_is_tolerated(self):
        token = _assert_with(self._payload(exp=self.now - 10))
        self.assertEqual(identity.verify(token, key=SECRET, now=self.now).sub, "user-1")

    def test_expiry_too_far_ahead(self):
        token = _assert_with(self._payload(exp=self.now + 601))
        with self.assertRaises(identity.AssertionInvalid):
            identity.verify(token, key=SECRET, now=self.now)

    def test_wrong_audience(self):
        token = _assert_with(self._payload(aud="foodchat"))
        with self.assertRaises(identity.AssertionInvalid):
            identity.verify(token, key=SECRET, now=self.now)

    def test_tampered_payload(self):
        token = _assert_with(self._payload())
        version, _b64, sig = token.split(".")
        forged = json.dumps(
            self._payload(roles=["admin"]), separators=(",", ":"), sort_keys=True
        )
        forged_b64 = base64.urlsafe_b64encode(forged.encode()).decode().rstrip("=")
        with self.assertRaises(identity.AssertionInvalid):
            identity.verify(f"{version}.{forged_b64}.{sig}", key=SECRET, now=self.now)

    def test_wrong_version_and_malformed(self):
        token = _assert_with(self._payload())
        for bad in (
            "v2" + token[2:],
            token.replace(".", "", 1),
            "",
            "v1..",
            "garbage",
        ):
            with self.assertRaises(identity.AssertionInvalid, msg=bad):
                identity.verify(bad, key=SECRET, now=self.now)

    def test_missing_subject_or_bad_types(self):
        for payload in (
            self._payload(sub=""),
            self._payload(exp="soon"),
            self._payload(exp=True),
            self._payload(roles="admin"),
            self._payload(member=7),
        ):
            with self.assertRaises(identity.AssertionInvalid, msg=payload):
                identity.verify(_assert_with(payload), key=SECRET, now=self.now)


class BindingTests(unittest.TestCase):
    def tearDown(self):
        identity._IDENTITY.set(None)

    def test_not_enforcing_returns_values_unchanged(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": ""}):
            self.assertEqual(access.bind_subject("u", "m"), ("u", "m"))
            self.assertTrue(access.is_admin(True))

    def test_mismatching_user_id_is_refused(self):
        from exceptions import AuthorizationError

        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}):
            token = identity.set_current(identity.Identity(sub="user-1", member="m-1"))
            try:
                with self.assertRaises(AuthorizationError):
                    access.bind_subject("user-2", None)
                with self.assertRaises(AuthorizationError):
                    access.bind_subject(None, "m-2")
                self.assertEqual(access.bind_subject(None, None), ("user-1", "m-1"))
                self.assertEqual(access.bind_subject("user-1", "m-1"), ("user-1", "m-1"))
                self.assertFalse(access.is_admin(True))
            finally:
                identity.reset_current(token)

    def test_anonymous_request_may_not_name_anyone(self):
        from exceptions import AuthorizationError

        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}):
            with self.assertRaises(AuthorizationError):
                access.bind_subject(None, "m-1")
            self.assertEqual(access.bind_subject(None, None), (None, None))


def _app():
    import api.v1.qa as qa_api
    import api.v1.sessions as sessions_api
    import api.v1.integrator as integrator_api

    app = FastAPI(dependencies=[Depends(access.enforce_route_policy)])
    install_error_handler(app)
    app.include_router(qa_api.router, prefix="/api/v1")
    app.include_router(sessions_api.router, prefix="/api/v1")
    app.include_router(integrator_api.router, prefix="/api/v1")
    app.add_middleware(identity.IdentityMiddleware)
    return app, qa_api, sessions_api, integrator_api


def _answer(request):
    from models.qa import QAAnswer, QAResponse

    return QAResponse(
        question=request.question,
        mode=request.mode,
        primary_answer=QAAnswer(
            answer="ok", citations=[], confidence="low", model_used="m",
            rag_used=False, sources_consulted=0, articles_consulted=0,
        ),
        retrieved_sources=[],
        generated_at="2026-12-24T00:00:00",
        cache_hit=False,
        request_id="00000000-0000-0000-0000-000000000000",
    )


class RoutePolicyTests(unittest.TestCase):
    def setUp(self):
        self.app, self.qa_api, self.sessions_api, self.integrator_api = _app()
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.seen = {}

        async def fake_answer(request):
            self.seen["user_id"] = request.user_id
            self.seen["member_id"] = request.member_id
            return _answer(request)

        self.patches = [
            patch.object(self.qa_api.qa_service, "answer_question", side_effect=fake_answer),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def _header(self, sub="user-1", member=None, roles=()):
        return {identity.HEADER: identity.sign(sub, member, roles, key=SECRET)}

    def test_secret_unset_keeps_todays_behaviour(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": ""}):
            r = self.client.post(
                "/api/v1/qa/ask",
                json={"question": "Is oat milk healthy?", "user_id": "body-user"},
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.seen["user_id"], "body-user")

    def test_identity_comes_from_the_assertion(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}):
            r = self.client.post(
                "/api/v1/qa/ask",
                json={"question": "Is oat milk healthy?"},
                headers=self._header(member="m-1"),
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.seen, {"user_id": "user-1", "member_id": "m-1"})

    def test_body_naming_someone_else_is_403(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}):
            r = self.client.post(
                "/api/v1/qa/ask",
                json={"question": "Is oat milk healthy?", "member_id": "m-2"},
                headers=self._header(member="m-1"),
            )
            anonymous = self.client.post(
                "/api/v1/qa/ask",
                json={"question": "Is oat milk healthy?", "user_id": "someone"},
            )
        self.assertEqual(r.status_code, 403)
        self.assertEqual(anonymous.status_code, 403)
        self.assertEqual(self.seen, {})

    def test_anonymous_question_is_allowed(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}):
            r = self.client.post("/api/v1/qa/ask", json={"question": "Is oat milk healthy?"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(self.seen, {"user_id": None, "member_id": None})

    def test_invalid_assertion_is_401(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}):
            r = self.client.post(
                "/api/v1/qa/ask",
                json={"question": "Is oat milk healthy?"},
                headers={identity.HEADER: identity.sign("user-1", key="wrong")},
            )
        self.assertEqual(r.status_code, 401)
        self.assertNotIn("wrong", r.text)

    def test_review_routes_need_staff_roles(self):
        listing = AsyncMock(return_value={"items": [], "total": 0, "limit": 50, "offset": 0})
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}), \
                patch.object(self.qa_api.QA_REVIEW_SERVICE, "list_requests", listing):
            anonymous = self.client.get("/api/v1/qa/requests")
            member = self.client.get("/api/v1/qa/requests", headers=self._header())
            expert = self.client.get(
                "/api/v1/qa/requests?user_id=someone-else",
                headers=self._header(roles=["expert"]),
            )
        self.assertEqual(anonymous.status_code, 401)
        self.assertEqual(member.status_code, 403)
        # A staff filter on another user is a filter, not an identity claim.
        self.assertNotIn(expert.status_code, (401, 403), expert.text)
        listing.assert_awaited_once()

    def test_cache_clear_is_admin_only_and_confined_to_its_prefix(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}):
            expert = self.client.delete(
                "/api/v1/qa/cache/clear", headers=self._header(roles=["expert"])
            )
            any_key = self.client.delete(
                "/api/v1/qa/cache/clear?pattern=*", headers=self._header(roles=["admin"])
            )
            sessions = self.client.delete(
                "/api/v1/qa/cache/clear?pattern=session:*",
                headers=self._header(roles=["admin"]),
            )
        self.assertEqual(expert.status_code, 403)
        self.assertEqual(any_key.status_code, 400)
        self.assertEqual(sessions.status_code, 400)

    def test_sessions_of_another_user_are_refused(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}):
            other = self.client.get(
                "/api/v1/sessions/users/user-2", headers=self._header()
            )
            history = self.client.get(
                "/api/v1/sessions/abc/history?user_id=user-2", headers=self._header()
            )
        self.assertEqual(other.status_code, 403)
        self.assertEqual(history.status_code, 403)

    def test_integrator_is_admin_comes_from_roles(self):
        service = MagicMock()
        service.tool_calls.return_value = []
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}), \
                patch.object(self.integrator_api, "_service", return_value=service):
            r = self.client.get(
                "/api/v1/integrator/audit?user_sub=user-1&is_admin=true",
                headers=self._header(roles=["expert"]),
            )
            impostor = self.client.get(
                "/api/v1/integrator/audit?user_sub=user-2",
                headers=self._header(roles=["expert"]),
            )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertFalse(service.tool_calls.call_args.kwargs["is_admin"])
        self.assertEqual(impostor.status_code, 403)

    def test_integrator_body_user_sub_is_bound(self):
        service = MagicMock()
        service.create_session.return_value = {"session_id": "s"}
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": SECRET}), \
                patch.object(self.integrator_api, "_service", return_value=service):
            r = self.client.post(
                "/api/v1/integrator/sessions",
                json={"user_sub": "user-2"},
                headers=self._header(roles=["admin"]),
            )
        self.assertEqual(r.status_code, 403)
        service.create_session.assert_not_called()


class EveryRouteHasAPolicyTests(unittest.TestCase):
    def test_every_route_is_declared(self):
        os.environ.setdefault("GROQ_API_KEY", "gsk_test_not_used")
        from fastapi.routing import APIRoute

        from _isolation import own_modules_first

        own_modules_first()

        import app as app_module

        missing = []
        for route in app_module.app.routes:
            if not isinstance(route, APIRoute):
                continue
            for method in route.methods:
                if (method, route.path) not in access.ROUTE_POLICIES:
                    missing.append(f"{method} {route.path}")
        self.assertEqual(missing, [], "declare these in access.ROUTE_POLICIES")


class StartupWarningTests(unittest.TestCase):
    def test_warns_when_secret_unset(self):
        with patch.dict(config.settings, {"FOODSCHOLAR_ASSERTION_SECRET": ""}):
            with self.assertLogs("identity", level="WARNING") as logs:
                identity.log_startup_mode()
        self.assertIn("FOODSCHOLAR_ASSERTION_SECRET is not set", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
