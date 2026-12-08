#!/usr/bin/env python3
"""
Assignment 5: Local Evaluation Script

Imports your generate_sql() from starter.py, runs it against the validation
set for a given database, and reports execution accuracy by difficulty level.

Usage:
    python eval.py --db_id formula_1
    python eval.py --db_id california_schools
    python eval.py --db_id formula_1 --verbose
"""

import argparse
import importlib.util
import json
import os
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

from func_timeout import FunctionTimedOut, func_timeout


# ─── Configuration ───────────────────────────────────────────────────────────

QUERY_TIMEOUT = 120 # seconds per query (both gold and predicted) 
TOTAL_TIMEOUT = 20 * 60    # 20 minutes total

# Grading thresholds (same as Gradescope).
# These reflect the accuracy needed for full marks on each database.
GRADING_CONFIG = {
    "california_schools": {
        "threshold_1": 57.0,
        "threshold_2": 61.0,
        "threshold_1_points": 7.5,
        "threshold_2_points": 5,
        "half_moderate_queries_passing_points": 7.5,
    },
    "formula_1": {
        "threshold_1": 47.0,
        "threshold_2": 52.0,
        "threshold_1_points": 7.5,
        "threshold_2_points": 5,
        "half_moderate_queries_passing_points": 7.5,
    },
}


# ─── Helpers ─────────────────────────────────────────────────────────────────


def load_solution(solution_path: str):
    """Dynamically import generate_sql from the student's starter.py."""
    spec = importlib.util.spec_from_file_location("starter", solution_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not hasattr(module, "generate_sql"):
        print(f"ERROR: {solution_path} does not define generate_sql()")
        sys.exit(1)

    return module.generate_sql


def execute_and_compare(predicted_sql: str, gold_sql: str, db_path: str):
    """
    Execute predicted and gold SQL on the database and compare results.

    Returns: (correct: 0 or 1, error_message or None)
    """
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        cursor.execute(predicted_sql)
        pred_results = set(cursor.fetchall())
        cursor.execute(gold_sql)
        gold_results = set(cursor.fetchall())
        return (1 if pred_results == gold_results else 0), None
    except Exception as e:
        return 0, str(e)[:200]
    finally:
        conn.close()


# ─── Evaluation ──────────────────────────────────────────────────────────────


def run_evaluation(generate_sql_fn, schema, train_examples, eval_queries,
                   db_id, db_path, verbose=False):
    """
    Run generate_sql on each eval query, execute, and collect results.

    Returns a list of result dicts.
    """
    results = []
    wall_start = time.time()

    for idx, q in enumerate(eval_queries):
        elapsed = time.time() - wall_start
        if elapsed > TOTAL_TIMEOUT:
            for j in range(idx, len(eval_queries)):
                results.append({
                    "query_idx": j,
                    "difficulty": eval_queries[j].get("difficulty", "unknown"),
                    "correct": 0,
                    "error": "TOTAL_TIMEOUT",
                    "predicted_sql": "",
                    "latency_ms": 0,
                })
            break

        question = q["question"]
        evidence = q.get("evidence", "")
        gold_sql = q["SQL"]

        t0 = time.time()
        try:
            predicted_sql = func_timeout(
                QUERY_TIMEOUT,
                generate_sql_fn,
                args=(question, evidence, schema, train_examples, db_id),
            )
            if not isinstance(predicted_sql, str):
                predicted_sql = str(predicted_sql) if predicted_sql else ""
            error = None
        except FunctionTimedOut:
            predicted_sql = ""
            error = "TIMEOUT"
        except Exception as e:
            predicted_sql = ""
            error = f"ERROR: {str(e)[:150]}"
        latency = (time.time() - t0) * 1000

        # Execute and compare
        if predicted_sql and error is None:
            try:
                correct, exec_error = func_timeout(
                    QUERY_TIMEOUT,
                    execute_and_compare,
                    args=(predicted_sql, gold_sql, db_path),
                )
                if exec_error:
                    error = f"EXEC: {exec_error}"
            except FunctionTimedOut:
                correct = 0
                error = "EXEC_TIMEOUT"
            except Exception as e:
                correct = 0
                error = f"EXEC: {str(e)[:150]}"
        else:
            correct = 0

        results.append({
            "query_idx": idx,
            "difficulty": q.get("difficulty", "unknown"),
            "correct": correct,
            "error": error,
            "predicted_sql": predicted_sql[:500] if predicted_sql else "",
            "latency_ms": round(latency, 1),
        })

        # Progress line
        status = "✓" if correct else "✗"
        diff_tag = q.get("difficulty", "?")[0].upper()
        print(f"  [{idx+1:3d}/{len(eval_queries)}] {status} [{diff_tag}] "
              f"{latency:6.0f}ms  {q['question']}")

        if verbose:
            print(f"         Gold:  {gold_sql}")
            print(f"         Pred:  {predicted_sql}")
            if error:
                print(f"         Error: {error}")

    return results


# ─── Scoring ─────────────────────────────────────────────────────────────────


def compute_scores(results, db_id):
    """Compute accuracy by difficulty and grading points."""
    total = len(results)
    correct = sum(r["correct"] for r in results)
    overall_acc = (correct / total * 100) if total > 0 else 0.0

    # By difficulty
    by_diff = defaultdict(list)
    for r in results:
        by_diff[r["difficulty"]].append(r["correct"])

    diff_acc = {}
    for diff in ["simple", "moderate", "challenging"]:
        vals = by_diff.get(diff, [])
        diff_acc[diff] = {
            "correct": sum(vals),
            "total": len(vals),
            "accuracy": (sum(vals) / len(vals) * 100) if vals else 0.0,
        }

    # Grading rubric
    config = GRADING_CONFIG.get(db_id, {
        "threshold_1": 50.0,
        "threshold_2": 55.0,
        "threshold_1_points": 7.5,
        "threshold_2_points": 5,
        "half_moderate_queries_passing_points": 7.5,
    })
    t1_pts = config["threshold_1_points"]
    t2_pts = config["threshold_2_points"]
    half_mod_pts = config["half_moderate_queries_passing_points"]
    t1 = config["threshold_1"]
    t2 = config["threshold_2"]

    moderate = diff_acc["moderate"]
    half_moderate_met = (
        moderate["correct"] >= moderate["total"] / 2
        if moderate["total"] > 0 else False
    )

    points = {
        f"accuracy_ge_{t1:.0f}pct": t1_pts if overall_acc >= t1 else 0,
        f"accuracy_ge_{t2:.0f}pct": t2_pts if overall_acc >= t2 else 0,
        "half_moderate": half_mod_pts if half_moderate_met else 0,
    }
    points["total"] = sum(points.values())
    points["max"] = t1_pts + t2_pts + half_mod_pts

    return {
        "overall_accuracy": round(overall_acc, 2),
        "correct": correct,
        "total": total,
        "by_difficulty": diff_acc,
        "points": points,
        "thresholds": {"threshold_1": t1, "threshold_2": t2},
        "point_values": {
            "threshold_1_points": t1_pts,
            "threshold_2_points": t2_pts,
            "half_moderate_queries_passing_points": half_mod_pts,
        },
    }


def print_report(db_id, scores):
    """Print a human-readable evaluation report."""
    t1 = scores["thresholds"]["threshold_1"]
    t2 = scores["thresholds"]["threshold_2"]
    pts = scores["points"]
    t1_pts = scores["point_values"]["threshold_1_points"]
    t2_pts = scores["point_values"]["threshold_2_points"]
    half_mod_pts = scores["point_values"]["half_moderate_queries_passing_points"]

    print(f"\n{'=' * 64}")
    print(f"  RESULTS: {db_id}")
    print(f"{'=' * 64}")
    print(f"  Overall: {scores['correct']}/{scores['total']} "
          f"({scores['overall_accuracy']:.1f}%)")
    print()

    # By difficulty table
    print(f"  {'Difficulty':<14} {'Correct':>8} {'Total':>6} {'Accuracy':>9}")
    print(f"  {'-'*14} {'-'*8} {'-'*6} {'-'*9}")
    for diff in ["simple", "moderate", "challenging"]:
        d = scores["by_difficulty"][diff]
        acc_str = f"{d['accuracy']:>8.1f}%" if d["total"] > 0 else "     N/A"
        print(f"  {diff:<14} {d['correct']:>8} {d['total']:>6} {acc_str}")
    print()

    # Points breakdown
    print(f"  ESTIMATED GRADE: {pts['total']}/{pts['max']} points")
    print()

    checks = [
        (f"Overall accuracy >= {t1:.0f}%", f"accuracy_ge_{t1:.0f}pct", t1_pts),
        (f"Overall accuracy >= {t2:.0f}%", f"accuracy_ge_{t2:.0f}pct", t2_pts),
        ("At least half of moderate queries correct", "half_moderate", half_mod_pts),
    ]
    for label, key, max_pts in checks:
        val = pts.get(key, 0)
        check = "✓" if val > 0 else "✗"
        print(f"    {check}  {label:<35s}  {val}/{max_pts}")

    print(f"\n{'=' * 64}")
    print(f"  NOTE: This is evaluated on the validation set.")
    print(f"  Gradescope uses a hidden test set — your score may differ.")
    print(f"{'=' * 64}")


# ─── Main ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate your NL2SQL solution locally.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python eval.py --db_id formula_1
  python eval.py --db_id california_schools
  python eval.py --db_id formula_1 --verbose
  python eval.py --db_id california_schools --solution my_solution.py
  python eval.py --db_id formula_1 --qid 1003
        """,
    )
    parser.add_argument("--db_id", type=str, required=True,
                        choices=list(GRADING_CONFIG.keys()),
                        help="Database to evaluate against")
    parser.add_argument("--solution", type=str, default="starter.py",
                        help="Path to your starter.py (default: ./starter.py)")
    parser.add_argument("--qid", type=int, default=None,
                        help="Evaluate a specific query by question_id")
    parser.add_argument("--verbose", action="store_true",
                        help="Show errors and predicted SQL for failed queries")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent

    # Resolve paths
    solution_path = Path(args.solution)
    if not solution_path.is_absolute():
        solution_path = project_root / solution_path

    db_dir = project_root / args.db_id
    db_path = db_dir / f"{args.db_id}.sqlite"
    schema_path = db_dir / "schema.json"
    train_path = db_dir / "train.json"
    val_path = db_dir / "validation.json"

    # Validate files exist
    check_paths = [
        (solution_path, "Solution file"),
        (db_path, "Database file"),
        (schema_path, "Schema file"),
        (train_path, "Training examples"),
        (val_path, "Eval queries"),
    ]
    for path, desc in check_paths:
        if not path.exists():
            if path.is_symlink():
                resolved = path.resolve()
                if not resolved.exists():
                    print(f"ERROR: {desc} not found: {path} -> {resolved}")
                    sys.exit(1)
            else:
                print(f"ERROR: {desc} not found: {path}")
                sys.exit(1)

    # Load data
    print(f"\nDatabase: {args.db_id}")
    print(f"Solution: {solution_path}")

    print()

    with open(schema_path) as f:
        schema = json.load(f)
    with open(train_path) as f:
        train_examples = json.load(f)

    with open(val_path) as f:
        val_queries = json.load(f)

    if args.qid is not None:
        val_queries = [q for q in val_queries if q["question_id"] == args.qid]
        if not val_queries:
            print(f"ERROR: No query with question_id={args.qid} found in {val_path}")
            sys.exit(1)

    print(f"Schema: {len(schema.get('table_names_original', []))} tables")
    print(f"Train examples: {len(train_examples)}")
    print(f"Validation queries: {len(val_queries)}")

    # Load student solution
    generate_sql_fn = load_solution(str(solution_path))

    # Run evaluation
    print(f"\nRunning evaluation ({len(val_queries)} queries, "
          f"{QUERY_TIMEOUT:.0f}s timeout each)...\n")

    results = run_evaluation(
        generate_sql_fn=generate_sql_fn,
        schema=schema,
        train_examples=train_examples,
        eval_queries=val_queries,
        db_id=args.db_id,
        db_path=str(db_path.resolve() if db_path.is_symlink() else db_path),
        verbose=args.verbose,
    )

    # Compute and display scores
    scores = compute_scores(results, args.db_id)
    print_report(args.db_id, scores)

    # Save detailed results
    output_dir = project_root / "output"
    output_dir.mkdir(exist_ok=True)
    sol_name = Path(args.solution).stem
    detail_path = output_dir / f"{args.db_id}_{sol_name}_validation_results.json"
    with open(detail_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to {detail_path}")


if __name__ == "__main__":
    main()
