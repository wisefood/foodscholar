"""Tips, quiz and starter questions cannot be forced to regenerate (FS-4).

Every cache miss used to generate (several model calls, a database row, and a
push of the sources to the back of the shared rotation); concurrent misses all
generated, and any new `language` value was a new key.
"""
import json
import unittest
from unittest.mock import patch

from config import config


class _Redis:
    """Just enough Redis: GET/SETEX, SET NX EX, INCR/EXPIRE, DELETE."""

    def __init__(self):
        self.data = {}

    def get(self, key):
        return self.data.get(key)

    def setex(self, key, ttl, value):
        self.data[key] = value

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.data:
            return None
        self.data[key] = value
        return True

    def incr(self, key):
        self.data[key] = int(self.data.get(key, 0)) + 1
        return self.data[key]

    def expire(self, key, ttl):
        return True

    def delete(self, *keys):
        for key in keys:
            self.data.pop(key, None)


def _service():
    from services.qa_service import QAService

    service = QAService(cache_enabled=False)
    service._simple_question_redis = _Redis()
    service._tip_member_context = lambda _member: None
    service.LEARN_WAIT_SECONDS = 0.05
    service.LEARN_WAIT_POLL_SECONDS = 0.01
    service.generations = 0
    service.persisted = 0

    def fake_generate(**_kwargs):
        service.generations += 1
        return {"tips": [], "did_you_know": []}

    def fake_persist(**_kwargs):
        service.persisted += 1

    service._generate_tips_of_the_day = fake_generate
    service._persist_tips_generation = fake_persist
    service._normalize_tips_payload = lambda payload, **_k: {
        **payload,
        "tips": ["Tip: drink water."] * 2,
        "did_you_know": ["Did you know? Oats have fibre."] * 2,
    }
    service._normalize_tip_details = lambda payload, **_k: ([], [])
    service._is_tips_payload_appropriate = lambda payload, **_k: True
    return service


class LearnGateTests(unittest.TestCase):
    def test_one_generation_then_cache(self):
        service = _service()
        first = service.get_tips_of_the_day(language="en")
        second = service.get_tips_of_the_day(language="EN-gb")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(service.generations, 1)
        self.assertFalse([k for k in service._simple_question_redis.data if k.startswith("lock:")])

    def test_concurrent_miss_does_not_generate_again(self):
        service = _service()
        # Another request holds the generation lock for this key and has not
        # finished within the wait: this one gets the static tips.
        real_set = service._simple_question_redis.set

        def held(key, value, nx=False, ex=None):
            if key.startswith("lock:"):
                return None
            return real_set(key, value, nx=nx, ex=ex)

        service._simple_question_redis.set = held
        response = service.get_tips_of_the_day(language="en")
        self.assertEqual(service.generations, 0)
        self.assertEqual(service.persisted, 0)
        self.assertFalse(response.cache_hit)
        self.assertTrue(response.tips)

    def test_waiter_gets_the_running_generation_result(self):
        service = _service()
        first = service.get_tips_of_the_day(language="hu")  # fills the cache
        key = next(k for k in service._simple_question_redis.data if k.startswith("qa:"))
        service._simple_question_redis.data[f"lock:{key}"] = "1"
        cached = service._simple_question_redis.data[key]
        del service._simple_question_redis.data[key]

        polls = {"n": 0}
        real_get = service._simple_question_redis.get

        def get(k):
            if k == key:
                polls["n"] += 1
                if polls["n"] >= 2:  # the other request finishes
                    return cached
                return None
            return real_get(k)

        service._simple_question_redis.get = get
        again = service.get_tips_of_the_day(language="hu")
        self.assertTrue(again.cache_hit)
        self.assertEqual(service.generations, 1)
        self.assertFalse(first.cache_hit)

    def test_hourly_budget_per_caller(self):
        service = _service()
        with patch.dict(config.settings, {"QA_LEARN_GENERATIONS_PER_HOUR": 2}):
            for language in ("en", "el", "hu", "sl"):
                service.get_tips_of_the_day(language=language)
        self.assertEqual(service.generations, 2)
        self.assertEqual(service.persisted, 2)
        # Over-budget requests leave nothing cached for their key.
        cached = [k for k in service._simple_question_redis.data if k.startswith("qa:")]
        self.assertEqual(len(cached), 2)

    def test_quiz_is_gated_too(self):
        service = _service()
        service._generate_daily_quiz = lambda **_k: (_ for _ in ()).throw(AssertionError("generated"))
        key_holder = {}
        real_set = service._simple_question_redis.set

        def held(key, value, nx=False, ex=None):
            if key.startswith("lock:"):
                key_holder["key"] = key
                return None
            return real_set(key, value, nx=nx, ex=ex)

        service._simple_question_redis.set = held
        response = service.get_daily_quiz(language="random-garbage")
        self.assertEqual(response.questions, [])
        self.assertIn("lock:qa:", key_holder["key"])

    def test_redis_trouble_fails_open_as_before(self):
        service = _service()

        class _Broken(_Redis):
            def set(self, *a, **k):
                raise ConnectionError("down")

        service._simple_question_redis = _Broken()
        service.get_tips_of_the_day(language="en")
        self.assertEqual(service.generations, 1)


if __name__ == "__main__":
    unittest.main()
