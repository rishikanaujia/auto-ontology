# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-written SQL reaches a database only as one read-only query."""

from __future__ import annotations

import pytest

from auto_ontology.retrieval.text_to_sql.sql_safety import (
    UnsafeSQLError,
    check_read_only,
)


@pytest.mark.parametrize(
    ("dialect", "sql", "reason"),
    [
        # Writes that parse cleanly and name real tables -- what the agent's
        # earlier gates let through.
        ("postgres", "WITH d AS (DELETE FROM t RETURNING *) SELECT * FROM d", "DELETE"),
        ("postgres", "SELECT 1; DELETE FROM t", "2 statements"),
        ("postgres", "SELECT 1; SELECT 2", "2 statements"),
        ("postgres", "DELETE FROM orders WHERE 1 = 1", "DELETE statement"),
        ("postgres", "INSERT INTO t VALUES (1)", "INSERT statement"),
        ("postgres", "UPDATE t SET a = 1", "UPDATE statement"),
        (
            "postgres",
            "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE",
            "MERGE",
        ),
        ("postgres", "DROP TABLE t", "DROP statement"),
        ("postgres", "CREATE TABLE t2 AS SELECT * FROM t", "CREATE statement"),
        ("postgres", "TRUNCATE TABLE t", "TRUNCATETABLE"),
        ("postgres", "SELECT * INTO new_t FROM t", "INTO"),
        ("postgres", "SELECT * FROM t FOR UPDATE", "LOCK"),
        ("postgres", "COPY t TO '/tmp/x'", "COPY statement"),
        ("postgres", "CALL some_procedure()", "COMMAND statement"),
        ("postgres", "VACUUM t", "COMMAND statement"),
        # Side effects with no write keyword in sight.
        ("postgres", "SELECT pg_sleep(30)", "pg_sleep()"),
        ("postgres", "SELECT dblink_exec('conn', 'DROP TABLE t')", "dblink_exec()"),
        ("postgres", "SELECT set_config('role', 'admin', false)", "set_config()"),
        ("postgres", "SELECT nextval('order_seq')", "nextval()"),
        (
            "postgres",
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity",
            "pg_terminate_backend()",
        ),
        ("mysql", "SELECT SLEEP(30)", "sleep()"),
        ("mysql", "SELECT LOAD_FILE('/etc/passwd')", "load_file()"),
        (
            "snowflake",
            "SELECT SYSTEM$CANCEL_ALL_QUERIES(1)",
            "system$cancel_all_queries()",
        ),
        # Fail closed on what cannot be checked.
        # sqlglot reads this typo as an alias expression, not an error: still
        # refused, as a non-query statement.
        ("postgres", "SELEC * FRM t", "Refused to run"),
        ("postgres", "SELECT 'unterminated FROM t", "could not be parsed"),
    ],
)
def test_unsafe_sql_is_refused(dialect: str, sql: str, reason: str) -> None:
    with pytest.raises(
        UnsafeSQLError,
        match=reason.replace("(", r"\(").replace(")", r"\)").replace("$", r"\$"),
    ):
        check_read_only(sql, dialect)


@pytest.mark.parametrize(
    ("dialect", "sql"),
    [
        ("postgres", "SELECT 1"),
        ("postgres", "SELECT 1;"),
        ("postgres", "(SELECT a FROM t)"),
        ("postgres", "WITH x AS (SELECT a FROM t) SELECT a FROM x"),
        ("postgres", "SELECT a FROM t UNION ALL SELECT a FROM u"),
        ("postgres", "SELECT a FROM t INTERSECT SELECT a FROM u"),
        # Write words only as names, literals and comments: no false alarm.
        ("postgres", "SELECT last_update, deleted_flag, update_count FROM t"),
        ("postgres", "SELECT * FROM notes WHERE body = 'please delete this'"),
        ("postgres", "SELECT a FROM t -- DROP TABLE t\n"),
        ("postgres", "SELECT a /* ; DELETE FROM t */ FROM t"),
        ("postgres", 'SELECT "update", "delete" FROM t'),
        (
            "postgres",
            "SELECT date_trunc('month', o_orderdate), COUNT(*) FROM orders GROUP BY 1",
        ),
        # Shapes the agent really wrote on Snowflake TPC-H.
        (
            "snowflake",
            'SELECT COUNT(DISTINCT o97."O_CUSTKEY") AS customer_count '
            'FROM SNOWFLAKE_SAMPLE_DATA.TPCH_SF1."ORDERS" AS o97 '
            'WHERE YEAR(o97."O_ORDERDATE") = 1997 AND o97."O_CUSTKEY" <> ALL '
            '(SELECT DISTINCT o98."O_CUSTKEY" FROM SNOWFLAKE_SAMPLE_DATA.TPCH_SF1."ORDERS" AS o98 '
            'WHERE YEAR(o98."O_ORDERDATE") = 1998)',
        ),
        (
            "snowflake",
            "SELECT CAST(SUM(CASE WHEN o.\"O_ORDERPRIORITY\" = '1-URGENT' THEN "
            'li."L_EXTENDEDPRICE" * (1 - li."L_DISCOUNT") ELSE 0 END) AS FLOAT) * 100 / '
            'SUM(li."L_EXTENDEDPRICE" * (1 - li."L_DISCOUNT")) AS pct '
            'FROM SNOWFLAKE_SAMPLE_DATA.TPCH_SF1."ORDERS" AS o '
            'INNER JOIN SNOWFLAKE_SAMPLE_DATA.TPCH_SF1."LINEITEM" AS li '
            'ON o."O_ORDERKEY" = li."L_ORDERKEY" WHERE YEAR(o."O_ORDERDATE") = 1995',
        ),
        ("mysql", "SELECT `order`, `delete` FROM t LIMIT 10"),
        (None, "SELECT a FROM t"),
    ],
)
def test_read_only_queries_pass(dialect: str | None, sql: str) -> None:
    check_read_only(sql, dialect)


def test_the_refusal_tells_the_model_what_to_write_instead() -> None:
    """The message goes back through reconstruction, so it must be actionable."""
    with pytest.raises(UnsafeSQLError) as raised:
        check_read_only("SELECT 1; DROP TABLE t", "postgres")

    assert "exactly one SELECT" in str(raised.value)
