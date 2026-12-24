"""Neo4j sessions name the FoodScholar database and are read-only (FS-7).

The service connected with the server's admin secret, and the library opens
every session with no database and write access, on a Neo4j shared with
RecipeWrangler.
"""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from config import Config, config
from services import kg_service


class _Driver:
    def __init__(self):
        self.sessions = []
        self.closed = False

    def session(self, **kwargs):
        self.sessions.append(kwargs)
        return kwargs

    def close(self):
        self.closed = True


class Neo4jScopeTests(unittest.TestCase):
    def test_config_defaults(self):
        with patch.dict(os.environ, {}, clear=False):
            for key in ("KG_NEO4J_DATABASE", "NEO4J_DATABASE", "KG_NEO4J_ACCESS_MODE"):
                os.environ.pop(key, None)
            cfg = Config()
            cfg.setup()
        self.assertEqual(cfg.settings["KG_NEO4J_DATABASE"], "neo4j")
        self.assertEqual(cfg.settings["KG_NEO4J_ACCESS_MODE"], "read")
        with patch.dict(os.environ, {"NEO4J_DATABASE": "foodscholar"}):
            cfg = Config()
            cfg.setup()
        self.assertEqual(cfg.settings["KG_NEO4J_DATABASE"], "foodscholar")

    def test_every_library_session_names_database_and_read_access(self):
        import neo4j

        driver = _Driver()
        fs = SimpleNamespace(graph_store=SimpleNamespace(_driver=driver))
        with patch.dict(config.settings, {"KG_NEO4J_DATABASE": "neo4j",
                                          "KG_NEO4J_ACCESS_MODE": "read",
                                          "KG_NEO4J_USER": "foodscholar_ro"}):
            kg_service._scope_graph_driver(fs)
        fs.graph_store._driver.session()  # how the library calls it
        self.assertEqual(
            driver.sessions[-1],
            {"database": "neo4j", "default_access_mode": neo4j.READ_ACCESS},
        )
        fs.graph_store._driver.close()  # everything else passes through
        self.assertTrue(driver.closed)
        # Idempotent: a second build does not wrap twice.
        wrapped = fs.graph_store._driver
        kg_service._scope_graph_driver(fs)
        self.assertIs(fs.graph_store._driver, wrapped)

    def test_write_only_when_configured(self):
        import neo4j

        driver = _Driver()
        fs = SimpleNamespace(graph_store=SimpleNamespace(_driver=driver))
        with patch.dict(config.settings, {"KG_NEO4J_ACCESS_MODE": "write",
                                          "KG_NEO4J_USER": "builder"}):
            kg_service._scope_graph_driver(fs)
        fs.graph_store._driver.session()
        self.assertEqual(driver.sessions[-1]["default_access_mode"], neo4j.WRITE_ACCESS)

    def test_admin_user_is_called_out(self):
        fs = SimpleNamespace(graph_store=SimpleNamespace(_driver=_Driver()))
        with patch.dict(config.settings, {"KG_NEO4J_USER": "neo4j"}):
            with self.assertLogs("services.kg_service", level="WARNING") as logs:
                kg_service._scope_graph_driver(fs)
        self.assertIn("built-in admin", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
