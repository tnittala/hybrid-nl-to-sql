"""
Assignment 5: NL2SQL — Baseline variant for experiment tracking.

This preserves the original single-pass prompt strategy for A/B evaluation.
"""

import json
from typing import Dict, List

from llm_utils import call_llm, clean_sql


def generate_sql(
    question: str,
    evidence: str,
    schema: dict,
    train_examples: List[Dict[str, str]],
    db_id: str,
) -> str:
    """
    Baseline SQL generation using raw schema dump and one LLM call.
    """
    db_specific_instructions = ""
    if db_id == "california_schools":
        db_specific_instructions = ""
    elif db_id == "formula_1":
        db_specific_instructions = ""

    prompt = f"""Given the following database schema and natural language query,
generate a SQL query that answers the question.

Schema:
{json.dumps(schema, indent=2)}

Question: {question}

Evidence: {evidence}
{db_specific_instructions}
IMPORTANT: Return ONLY the SQL query. No explanations, no markdown."""

    sql_query = call_llm(prompt)
    sql_query = clean_sql(sql_query)
    return sql_query
