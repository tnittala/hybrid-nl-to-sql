# Hybrid Natural Language to SQL

A Python pipeline that translates questions into SQLite queries using deterministic templates, retrieval of similar training examples, and schema-grounded LLM generation.

Built around two course datasets: California schools and Formula 1. The project explores the tradeoffs between prompt design, accuracy, latency, API reliability, and overfitting to familiar questions.

## Try it without an API key

Requires Python 3.9 or newer. From the repository root:

```sh
python demo.py
python -m unittest discover -s tests -v
```

The demo creates two fictional school records in an in-memory SQLite database. It asks for the phone number of the school with the highest average math score, generates a join query, executes it, and verifies the answer. This demonstrates the deterministic route only; it does not measure model quality.

## How the pipeline works

1. **Rule routing:** recognized query families return SQL templates without calling an LLM.
2. **Example reuse:** sufficiently similar training questions can supply SQL directly. California-school matching includes numeric/location consistency checks, with a high-confidence exception.
3. **LLM fallback:** prompts include schema information, evidence, and selected examples. California-school generation also postprocesses identifiers and considers a second model response using literal alignment.

`starter.py` contains the submitted pipeline. `llm_utils.py` supplies the API client, response cleanup, caching, and request statistics. `experiments/starter_baseline.py` preserves the single-call baseline for comparison. `eval.py` is the course evaluation harness.

The generic fallback accepts other database IDs, but the specialized routing and retrieval were developed for the two named datasets. This is an experimental pipeline rather than a general database assistant.

## Historical results

| Dataset | Saved baseline validation | Saved final validation | Hidden-set result recorded in experiment notes |
| --- | --- | --- | --- |
| California schools | 7/20 (35.0%) | 20/20 (100%) | 60.5% |
| Formula 1 | 16/30 (53.3%) | 30/30 (100%) | 50.0% |

These are historical artifacts, not fresh benchmark runs for this release. Validation questions influenced the rules, and the perfect saved local scores should not be interpreted as accuracy on unseen questions. The hidden-set notes describe an earlier selected submission and may not match this exact source revision. See [evaluation notes](docs/EVALUATION.md) and the original [course report](REPORT.md).

## Configure live model generation

```sh
python -m venv .venv
```

Activate the environment (`.venv\Scripts\Activate.ps1` in PowerShell, or `source .venv/bin/activate` in bash), then:

```sh
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and provide your OpenAI-compatible provider's key, base URL, and model name. The API base may include `/v1`; it is appended if absent. Existing environment variables take precedence over `.env`. Choose a model available from your provider; no current model availability or pricing is assumed here. Live requests consume the provider's quota and may incur charges.

Never commit `.env`. Generated caches and logs are written to `output/`, which is ignored by Git. They can contain prompts, schema context, and model responses.

## Run the course evaluation

The course databases and question sets are **not redistributed**. To reproduce the original evaluation, supply your own authorized copy of the matching assets:

```text
california_schools/
  california_schools.sqlite
  schema.json
  train.json
  validation.json
formula_1/
  formula_1.sqlite
  schema.json
  train.json
  validation.json
```

```sh
python eval.py --db_id california_schools
python eval.py --db_id formula_1
python eval.py --db_id formula_1 --solution experiments/starter_baseline.py
```

Use disposable copies of evaluation databases. The supplied evaluator executes SQL on an ordinary SQLite connection; it does not enforce read-only access. Do not connect it to valuable databases or run arbitrary generated SQL without isolation.

## Limitations and next experiments

- Domain-specific templates can return incorrect SQL for unfamiliar wording or changed constants.
- Lexical similarity does not guarantee equivalent meaning. Direct example reuse can carry over the wrong filters.
- Refinement selects between outputs using literal alignment, not execution correctness or semantic verification.
- The evaluator compares sets of rows, so it ignores row order and duplicate multiplicity.
- The original API cache omits some generation settings from its key, and rate-limit retries have no fixed attempt cap.
- A useful next step is an untouched test set, with rule/retrieval/LLM routing measured separately and compared against the baseline.

See the [learning guide](docs/LEARNING_GUIDE.md) to trace a question through the implementation.

## Attribution

Developed as part of Georgia Tech CS 4440 coursework. The assignment supplied the starter structure, evaluation harness, shared utilities, and data. The submitted generation strategy is retained unchanged; this portfolio edition adds the fictional-data demo, offline checks, documentation, and a small configuration change allowing imports without credentials. See [ATTRIBUTION.md](ATTRIBUTION.md). No blanket license is applied to course-provided material.
