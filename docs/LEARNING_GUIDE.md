# Learn the NL-to-SQL pipeline

## Start with a concrete question

Run `python demo.py`. The question asks for the phone number of the school with the highest average math score.

The phone number lives in `schools`. The score lives in `satscores`. The SQL joins those tables using their school identifiers, sorts by math score descending, and takes one row. The example works without a model because a known template handles that question family.

## Follow the decision path

Open `starter.py` and start at `generate_sql()` near the end.

1. The database ID selects California-school or Formula 1 handling.
2. `_maybe_rule_based_sql()` checks known question patterns. A match returns SQL immediately.
3. `_maybe_direct_example_sql()` compares tokens with training questions. A sufficiently similar example supplies its SQL directly.
4. Otherwise, a database-specific generation helper builds a prompt and calls `call_llm()`.
5. California-school generation also normalizes some identifier mistakes and considers a refinement response. Literal alignment decides whether to replace the first query.

The generic branch uses a simpler schema-and-question prompt.

## Understand retrieval versus generation

`_select_examples()` ranks examples using overlapping words. Those examples can teach the model the dataset's query conventions inside a prompt.

`_maybe_direct_example_sql()` does something stronger: it returns a training query without asking the model. That saves an API call but risks copying a county, year, or threshold that belongs to a different question. California matching adds literal checks, though a high-confidence exception can bypass differences.

Question to think through: two questions differ only in the year. Their word overlap is excellent. Is copying the first SQL safe? Only if the new year is correctly represented; similarity alone cannot establish that.

## Why schema matters

The model needs actual table names, column names, and join relationships. In this coursework, some school columns contain spaces and punctuation, and Formula 1 has multiple related tables. Plausible SQL can still fail if it invents an identifier or joins the wrong keys.

Find `_format_schema()` in `starter.py`. Trace how table/column metadata, primary keys, foreign keys, and example values enter prompts. Then inspect the rules: they assume the expected dataset schema even when no schema dictionary is consulted.

## Read the results honestly

The perfect saved validation results came from a small familiar set. The code includes specific question templates. The experiment notes record lower hidden-set performance on an earlier chosen submission. These observations motivate evaluation on untouched questions, rather than a claim that the system solves arbitrary SQL requests.

## Exercises

1. Change the fictional scores in `demo.py`. Predict which phone number should win, then run it.
2. Rephrase the demo question. Determine whether it still takes the rule route. Avoid making a live request until you have configured a provider intentionally.
3. Pick a rule containing a fixed year or county. Identify a paraphrase that should work and a changed-constant question that could produce wrong SQL.
4. Add a small independent fixture and test for that changed-constant case before modifying the rule.
5. Add route counters so evaluation reports how often templates, direct reuse, and LLM generation answer questions.
6. Freeze a new held-out set and compare the baseline with each layer enabled separately. Record accuracy and request counts together.

## Explain the project

"This is a hybrid question-to-SQL experiment. It routes familiar questions to templates, reuses very similar training examples, and falls back to schema-grounded model prompts. The main engineering tradeoff is reducing API work without overfitting or copying incorrect filters."

Be ready to explain why lexical overlap differs from semantic equivalence, why execution success differs from answering correctly, and why a second model call can make an answer worse.
