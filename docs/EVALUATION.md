# Evaluation evidence and scope

## Historical artifacts reviewed

The original folder contained these saved result files:

| Artifact | Correct | Total |
| --- | --- | --- |
| `california_schools_starter_baseline_validation_results.json` | 7 | 20 |
| `california_schools_starter_validation_results.json` | 20 | 20 |
| `formula_1_starter_baseline_validation_results.json` | 16 | 30 |
| `formula_1_starter_validation_results.json` | 30 | 30 |

Counts come from the files' `correct` fields. The raw files, cache, and log are not included in the public repository. These counts have not been regenerated with live API calls for this release, and the exact generating source revision was not recorded with them.

The historical experiment log records 60.5% for California schools and 50.0% for Formula 1 on a selected hidden-set submission. Those values were transcribed from experiment notes, not independently verified against hidden queries. The notes say the selected submission was an earlier run; do not attribute those scores to the exact current source.

## Why 100% validation is not a generalization claim

The strategy includes rules with fixed locations, years, thresholds, and question wording. Those rules were iterated using validation and hidden-submission feedback. A familiar validation set can therefore yield high accuracy while new questions remain difficult. Reusing a similar training query can also copy incorrect constants.

The preserved report describes this tradeoff and failed experiments. An unbiased next experiment needs questions untouched during development, frozen source/configuration, explicit cache state, and per-route results.

## Portfolio checks

Run without credentials or installed API dependencies:

```sh
python demo.py
python -m unittest discover -s tests -v
```

The demo checks a deterministic SQL join on fictional records. Four offline integration tests check execution of a routed query, cleanup/execution of a mocked generic-model response, an actionable missing-configuration error before any network request, and API-base normalization with a fake client.

All four tests and the demo passed locally on December 8, 2026, using Python 3.9.13. No live model requests were made.

These checks validate plumbing and the demonstrated rule. They do not establish live LLM accuracy, schema generalization, current provider availability, or latency.

## Evaluator semantics

The preserved evaluator executes gold and predicted queries and compares `set(cursor.fetchall())`. It ignores ordering and duplicate rows. It uses normal writable SQLite connections and is intended for disposable evaluation copies. Generated SQL is not permission-checked or sandboxed by this project.
