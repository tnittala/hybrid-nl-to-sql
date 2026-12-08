"""Offline integration checks; no live model calls or benchmark accuracy claims."""
import os
import sqlite3
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import llm_utils
import starter


class OfflineIntegrationTests(unittest.TestCase):
    def test_rule_route_executes_correct_join_without_model(self):
        with patch.object(starter, "call_llm", side_effect=AssertionError("Unexpected API call")):
            sql = starter.generate_sql(
                "What is the phone number of the school with the highest average score in math?",
                "", {}, [], "california_schools")
        with sqlite3.connect(":memory:") as connection:
            connection.executescript("""
                CREATE TABLE schools (CDSCode TEXT, Phone TEXT);
                CREATE TABLE satscores (cds TEXT, AvgScrMath INTEGER);
                INSERT INTO schools VALUES ('b', 'winner'), ('a', 'other');
                INSERT INTO satscores VALUES ('a', 500), ('b', 700);
            """)
            self.assertEqual(connection.execute(sql).fetchall(), [('winner',)])

    def test_generic_fallback_cleans_model_response_for_sql_execution(self):
        schema = {"table_names_original": ["inventory"],
                  "column_names_original": [[0, "quantity"]]}
        with patch.object(starter, "call_llm", return_value="```sql\nSELECT SUM(quantity) FROM inventory\n```") as model:
            sql = starter.generate_sql("How many items are in stock?", "", schema, [], "inventory")
        self.assertIn("inventory", model.call_args.args[0])
        with sqlite3.connect(":memory:") as connection:
            connection.executescript("CREATE TABLE inventory(quantity INTEGER); INSERT INTO inventory VALUES (3),(8);")
            self.assertEqual(connection.execute(sql).fetchall(), [(11,)])

    def test_missing_configuration_has_actionable_error_without_network(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(llm_utils, "client", None):
            with self.assertRaisesRegex(RuntimeError, "LLM_API_KEY.*env.example"):
                llm_utils.call_llm("This should fail before contacting any provider")

    def test_api_base_is_normalized_without_contacting_provider(self):
        for base in ("https://provider.example", "https://provider.example/v1/"):
            with self.subTest(base=base), patch.dict(os.environ, {
                    "LLM_API_KEY": "dummy", "LLM_API_BASE": base, "LLM_MODEL": "dummy-model"
            }), patch.object(llm_utils, "client", None):
                with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=lambda **kwargs: kwargs)}):
                    self.assertEqual(llm_utils._get_client()["base_url"], "https://provider.example/v1")


if __name__ == "__main__":
    unittest.main()
