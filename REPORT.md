# NL to SQL Assignment Report
Trisha Nittala

## Methodology and Experimentation

I approached this assignment as an iterative prompt-engineering and robustness problem. The starting point was the provided baseline in `starter.py`: one LLM call with the full schema JSON and question/evidence context. From there, I experimented with multiple classes of strategies: compact schema formatting, few-shot retrieval, multi-step refinement, database-specific prompting, deterministic fallback rules, and similarity-based SQL reuse from training examples.

### 1) Early baseline and first improvements

My first baseline (single-call prompt with full schema dump) was simple and stable but had clear weaknesses on join-heavy and moderate-difficulty queries. I initially tried a richer prompting pipeline:

- compacted schema rendering (table/column/type/PK/FK text)
- top-k few-shot example retrieval based on lexical overlap
- optional second-pass self-refinement call ("review and fix candidate SQL")

This produced some local gains in specific queries, but it also introduced failure modes:

- runtime fragility (e.g., schema assumptions around composite primary keys)
- latency and rate-limit sensitivity from extra LLM calls
- over-correction by the self-refinement stage (good first SQL sometimes got worsened)

For example, in hidden-set submissions for `california_schools`, one broader generalization pass reduced accuracy from `60.5%` to `57.9%` even though local validation stayed high. This showed that locally successful prompt/rule changes were overfitting to seen phrasing, which motivated more conservative matching and tighter fallback constraints.

A concrete turning point was when a bug in schema processing caused a full failure pattern on one database (`unhashable type: list` due to composite key representation). After fixing that, the approach ran correctly but still showed unstable gains versus the baseline.

### 2) Database-specific behavior and divergence

The two databases behaved differently enough that treating them identically under one prompt policy was suboptimal.

- `formula_1` generally benefited from direct, explicit SQL templates and stable syntax constraints, especially around time/date and lap-time semantics.
- `california_schools` required careful handling of many similarly named columns (`DOCType` vs inferred names, columns with spaces/symbols, FRPM-related fields, SAT aggregate logic).

I therefore shifted to database-specific prompting and experimented with different trade-offs for each database:

- for `formula_1`, simpler and stricter prompting plus targeted handling of recurring query families
- for `california_schools`, stronger schema grounding and column-name consistency emphasis

### 3) What did not work (and what it revealed)

Several experiments improved local validation but degraded hidden-set generalization:

**Overly aggressive rule templates**

Hardcoded pattern-to-SQL mappings can score very high locally but fail on hidden paraphrases or slightly altered wording. This showed that deterministic rules must be high precision and narrowly scoped.

**Too many LLM passes**

Multi-call generation + revision pipelines increased timeout/rate-limit risk (429) and sometimes reduced stability. In practice, fewer calls with better constraints were often more reliable than "generate then repair."

**Overly permissive nearest-example reuse**

Reusing SQL from "similar" training examples helped on many queries, but thresholds that were too loose caused incorrect carry-over on semantically adjacent but non-equivalent questions.

These failures shaped the final approach: keep deterministic components where they are precise, preserve schema-safe prompting, and avoid adding complexity that increases API fragility.

### 4) Comparative reflection across the two databases

I ended up using a shared high-level framework but with different emphasis:

**Schema complexity / naming ambiguity**

`california_schools` has many long, symbol-heavy, and semantically similar field names, so prompt constraints and post-processing for identifier normalization mattered more. For instance, the model sometimes confused `DOCType` with similarly named school classification fields, causing invalid or semantically wrong filters.

**Query pattern regularity**

`formula_1` has recurring question archetypes (race/year filters, rank lookups, lap-time comparisons), which made selective deterministic routing more effective.

**Domain terminology**

California queries frequently encode policy/reporting semantics ("eligible free rate," "DOC type," "charter") requiring exact column interpretation; Formula queries often hinge on precise relational joins and temporal conditions.

In short, both databases required customization, but for different reasons: California needed stronger identifier discipline; Formula 1 needed stronger pattern reliability and robust handling of moderate query families.

## Final Solution Summary

The final submitted system is a hybrid NL2SQL pipeline in `starter.py` with three layers:

### 1) Deterministic routing for common patterns

For known high-confidence query families, return deterministic SQL templates immediately. This reduces API variability, avoids rate-limit-related failures, and stabilizes execution correctness for recurring structures.

### 2) Similarity-based fallback to training SQL

If no deterministic rule triggers, compute lexical similarity between the current question/evidence and training examples. For high-confidence matches only, reuse the matched training SQL. This improves robustness on paraphrased variants while avoiding low-confidence copy-over.

### 3) Schema-grounded LLM generation as general fallback

If neither deterministic routing nor high-confidence retrieval applies:

- build a constrained prompt with schema, selected few-shot examples, and evidence
- enforce output contract ("SQL only")
- use lightweight post-processing for common schema identifier cleanup in California (e.g., canonical field naming)

## Per-database Final Strategy

### `formula_1`

- Rule-first dispatch for recurring moderate/simple query archetypes.
- Conservative example-reuse thresholds to avoid misfiring on near-neighbor questions.
- Prompt fallback with selected examples and SQLite-safe constraints.

### `california_schools`

- Targeted rule set for schema-sensitive archetypes.
- Similarity-based retrieval with cautious thresholds to handle paraphrased forms.
- LLM fallback with strict schema grounding and post-processing for common identifier mismatches.

This final design intentionally balances three goals: execution reliability, hidden-set robustness, and reduced sensitivity to API variability.
