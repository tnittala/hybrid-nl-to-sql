"""Run one rule-routed NL-to-SQL query on fictional data, without an API key."""
import sqlite3

from starter import generate_sql


def main():
    question = "What is the phone number of the school with the highest average score in math?"
    # This known query family uses the deterministic California-schools route.
    sql = generate_sql(question, "", {}, [], "california_schools")
    with sqlite3.connect(":memory:") as connection:
        connection.executescript("""
            CREATE TABLE schools (CDSCode TEXT PRIMARY KEY, Phone TEXT);
            CREATE TABLE satscores (cds TEXT, AvgScrMath INTEGER);
            INSERT INTO schools VALUES ('001', '202-555-0101'), ('002', '202-555-0102');
            INSERT INTO satscores VALUES ('001', 550), ('002', 620);
        """)
        # Demo fixture is disposable. General generated SQL requires a read-only sandbox.
        result = connection.execute(sql).fetchall()
    if result != [('202-555-0102',)]:
        raise RuntimeError("Demo returned the wrong school phone number")
    print("Question:", question)
    print("Route: deterministic template (no LLM request)")
    print("SQL:", sql)
    print("Result:", result)
    print("Demo check passed. All school records are fictional.")


if __name__ == "__main__":
    main()
