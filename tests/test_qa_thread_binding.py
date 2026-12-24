"""Thread memory belongs to the asker; the shared cache holds only the answer (FS-2).

The audit's scenario: A asks "Is coffee safe?" (thread T_A) and follows up
about being pregnant, so T_A's summary records it. B asks "Is coffee safe?",
hits the cache, and used to receive qa_thread_id=T_A plus A's summary; B's next
follow-up then loaded A's thread and wrote into A's next system prompt.
"""
import asyncio
import unittest
from unittest.mock import AsyncMock, patch

from models.qa import QAAnswer, QARequest, QAResponse
from services.qa_pipeline.evaluator import EvaluationResult

from test_qa_pipeline_orchestrator import (  # noqa: E402 - shared fakes
    _FakeEmbedder,
    _FakePlanner,
    _outcome,
)


class _FakeCache:
    def __init__(self):
        self.store = {}
        self.enabled = True

    def get(self, key):
        value = self.store.get(key)
        return dict(value) if isinstance(value, dict) else value

    def set(self, key, value, ttl=None):
        self.store[key] = value
        return True

    def delete(self, key):
        self.store.pop(key, None)
        return True

    def generate_cache_key(self, prefix, data, exclude_keys=None):
        from utilities.cache import CacheManager

        return CacheManager(enabled=False).generate_cache_key(prefix, data, exclude_keys)


def _final(answer="Coffee is fine in moderation.", *, failed=False, trailer=True, citations=()):
    return {
        "kind": "final",
        "answer": QAAnswer(
            answer=answer,
            citations=list(citations),
            confidence="high",
            model_used="test",
            rag_used=True,
            sources_consulted=1,
        ),
        "follow_ups": [],
        "parsed_trailer": trailer,
        "failed": failed,
    }


class BindThreadTests(unittest.TestCase):
    def setUp(self):
        from services.qa_service import QAService

        self.service = QAService(cache_enabled=False)
        self.service.thread_store = _FakeCache()

    def test_no_thread_gets_a_fresh_server_id(self):
        bound = self.service.bind_thread(QARequest(question="Is coffee safe?", user_id="a"))
        self.assertTrue(bound.qa_thread_id)
        self.assertEqual(self.service._thread_owner(bound.qa_thread_id), "user:a")

    def test_own_thread_is_kept(self):
        first = self.service.bind_thread(QARequest(question="Is coffee safe?", user_id="a"))
        again = self.service.bind_thread(
            QARequest(question="And tea?", user_id="a", qa_thread_id=first.qa_thread_id)
        )
        self.assertEqual(again.qa_thread_id, first.qa_thread_id)

    def test_someone_elses_thread_is_replaced(self):
        mine = self.service.bind_thread(QARequest(question="Is coffee safe?", user_id="a"))
        theirs = self.service.bind_thread(
            QARequest(question="And tea?", user_id="b", qa_thread_id=mine.qa_thread_id)
        )
        self.assertNotEqual(theirs.qa_thread_id, mine.qa_thread_id)
        self.assertEqual(self.service._thread_owner(mine.qa_thread_id), "user:a")

    def test_an_id_the_server_never_issued_is_replaced(self):
        bound = self.service.bind_thread(
            QARequest(question="Is coffee safe?", user_id="a", qa_thread_id="made-up")
        )
        self.assertNotEqual(bound.qa_thread_id, "made-up")

    def test_member_and_anonymous_owners_are_distinct(self):
        member = self.service.bind_thread(QARequest(question="Is coffee safe?", member_id="m"))
        anon = self.service.bind_thread(
            QARequest(question="Is coffee safe?", qa_thread_id=member.qa_thread_id)
        )
        self.assertNotEqual(anon.qa_thread_id, member.qa_thread_id)

    def test_ownership_survives_without_redis(self):
        """The in-process mirror keeps a single replica correct when Redis is down."""
        from utilities.cache import CacheManager

        self.service.thread_store = CacheManager(enabled=False)
        first = self.service.bind_thread(QARequest(question="Is coffee safe?", user_id="a"))
        again = self.service.bind_thread(
            QARequest(question="And tea?", user_id="a", qa_thread_id=first.qa_thread_id)
        )
        self.assertEqual(again.qa_thread_id, first.qa_thread_id)


class CachePayloadTests(unittest.TestCase):
    def test_cacheable_payload_drops_everything_of_the_asker(self):
        from services.qa_service import QAService

        response = QAResponse(
            question="Is coffee safe?",
            mode="simple",
            primary_answer=_final()["answer"],
            retrieved_sources=[],
            generated_at="2026-12-24T00:00:00",
            cache_hit=False,
            request_id="r-1",
            qa_thread_id="T_A",
            user_context={"region": "IE"},
            conversation_context={"summary": "A is pregnant", "notes": [], "turn_count": 2},
            memory_suggestions=[],
        )
        payload = QAService.cacheable_payload(response)
        for key in ("qa_thread_id", "conversation_context", "user_context", "memory_suggestions"):
            self.assertIsNone(payload[key], key)
        self.assertNotIn("pregnant", str(payload))
        self.assertNotIn("r-1", str(payload))

    def test_failures_and_partial_answers_are_not_cacheable(self):
        from services.qa_service import QAService

        self.assertTrue(QAService.answer_is_cacheable(_final()))
        self.assertFalse(QAService.answer_is_cacheable(_final(failed=True)))
        self.assertFalse(
            QAService.answer_is_cacheable(_final(trailer=False))
        )  # no trailer and no citations: a salvaged, unverified answer
        self.assertFalse(QAService.answer_is_cacheable(_final(answer="  ")))
        self.assertFalse(QAService.answer_is_cacheable({}))


SUFFICIENT = EvaluationResult(verdict="sufficient", reason="Good coverage.")


class CrossUserScenarioTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from models.qa import QAUserContext
        from services.qa_service import QAService

        self.service = QAService(cache_enabled=True)
        self.answers = _FakeCache()
        self.threads = _FakeCache()
        self.service.cache_manager = self.answers
        self.service.thread_store = self.threads
        self.service._embedder = _FakeEmbedder()
        self.finals = []
        self.summaries = []

        async def fake_stream_answer(**kwargs):
            self.prompts.append(kwargs.get("prior_conversation"))
            yield {"kind": "delta", "text": "Coffee is fine in moderation."}
            yield self.finals.pop(0) if self.finals else _final()

        def fake_summary(_self, *, thread_id, previous_summary, question, **_kw):
            self.summaries.append((thread_id, question))

        self.prompts = []
        patchers = [
            patch("agents.qa_planner.QAPlannerAgent", _FakePlanner),
            patch.object(type(self.service), "_resolve_user_context",
                         lambda _s, _r: QAUserContext()),
            patch.object(self.service, "_persist_request", new=AsyncMock()),
            patch.object(type(self.service), "_update_conversation_summary", fake_summary),
            patch("services.qa_pipeline.orchestrator.stream_answer", fake_stream_answer),
            patch("services.qa_pipeline.relevance.grade_relevance",
                  AsyncMock(return_value=None)),
            patch("services.qa_pipeline.retrieval.run_branch",
                  side_effect=lambda sq, *, branch, **_k: _outcome(sq.id, branch, [f"{sq.id}-1"])),
            patch("services.qa_pipeline.orchestrator.evaluate",
                  AsyncMock(return_value=SUFFICIENT)),
        ]
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)
        _FakePlanner.plan_to_return = None

    async def _ask(self, **fields):
        events = []
        async for event in self.service.run_pipeline(QARequest(**fields)):
            events.append(event)
        from services.qa_pipeline import orchestrator

        if orchestrator._background_tasks:  # the post-answer summary writes
            await asyncio.gather(*list(orchestrator._background_tasks))
        return events[-1]

    async def test_cache_hit_never_hands_out_another_users_thread_or_summary(self):
        a = await self._ask(question="Is coffee safe?", user_id="user-a")
        thread_a = a.data["qa_thread_id"]
        # A's thread now remembers something personal.
        self.threads.set(
            f"qa_conversation:{thread_a}",
            {"summary": "A is pregnant with gestational diabetes.", "turns": []},
        )

        b = await self._ask(question="Is coffee safe?", user_id="user-b")
        self.assertTrue(b.data["cache_hit"])
        self.assertNotEqual(b.data["qa_thread_id"], thread_a)
        self.assertNotIn("pregnant", str(b.data))
        # B's own thread memory is started for B's follow-ups.
        self.assertIn((b.data["qa_thread_id"], "Is coffee safe?"), self.summaries)

        # B tries to continue A's thread: A's memory is neither read nor written.
        follow = await self._ask(
            question="What about decaf?", user_id="user-b", qa_thread_id=thread_a
        )
        self.assertNotEqual(follow.data["qa_thread_id"], thread_a)
        self.assertTrue(all("pregnant" not in str(p or "") for p in self.prompts))
        self.assertNotIn(thread_a, [t for t, _ in self.summaries[1:]])

    async def test_owner_continues_their_own_thread_without_the_cache(self):
        a = await self._ask(question="Is coffee safe?", user_id="user-a")
        thread_a = a.data["qa_thread_id"]
        self.threads.set(
            f"qa_conversation:{thread_a}",
            {"summary": "A asked about coffee.", "turns": []},
        )
        stored_before = dict(self.answers.store)

        follow = await self._ask(
            question="Is coffee safe?", user_id="user-a", qa_thread_id=thread_a
        )
        self.assertEqual(follow.data["qa_thread_id"], thread_a)
        self.assertFalse(follow.data["cache_hit"])  # a follow-up never reads the cache
        self.assertIn("A asked about coffee.", self.prompts[-1])
        self.assertEqual(self.answers.store, stored_before)  # ...nor writes it

    async def test_a_failed_answer_is_not_cached(self):
        self.finals = [_final("Unable to generate an answer at this time.", failed=True)]
        await self._ask(question="Is coffee safe?", user_id="user-a")
        self.assertFalse([k for k in self.answers.store if k.startswith("qa:")])

        again = await self._ask(question="Is coffee safe?", user_id="user-b")
        self.assertFalse(again.data["cache_hit"])


if __name__ == "__main__":
    unittest.main()
