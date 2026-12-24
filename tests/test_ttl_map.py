"""The bounded, expiring map behind the in-process thread mirrors (FS-14)."""
import unittest

from utilities.ttl_map import TTLMap


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TTLMapTests(unittest.TestCase):
    def test_entries_expire(self):
        clock = _Clock()
        m = TTLMap(ttl_seconds=10, clock=clock)
        m["a"] = 1
        self.assertEqual(m.get("a"), 1)
        self.assertIn("a", m)
        clock.now = 11
        self.assertIsNone(m.get("a"))
        self.assertNotIn("a", m)
        self.assertEqual(len(m), 0)

    def test_size_is_capped_oldest_first(self):
        m = TTLMap(ttl_seconds=100, max_entries=3)
        for key in "abcd":
            m[key] = key
        self.assertEqual(len(m), 3)
        self.assertIsNone(m.get("a"))
        self.assertEqual(m.get("d"), "d")

    def test_unanswered_clarifications_do_not_accumulate(self):
        clock = _Clock()
        m = TTLMap(ttl_seconds=1800, max_entries=10_000, clock=clock)
        for i in range(1000):
            m[f"t{i}"] = {"question": "?"}
        clock.now = 1801
        m["fresh"] = {}
        self.assertEqual(len(m), 1)

    def test_pop_and_missing_key(self):
        m = TTLMap(ttl_seconds=10)
        m["a"] = 1
        self.assertEqual(m.pop("a"), 1)
        self.assertIsNone(m.pop("a"))
        with self.assertRaises(KeyError):
            m["a"]


if __name__ == "__main__":
    unittest.main()
