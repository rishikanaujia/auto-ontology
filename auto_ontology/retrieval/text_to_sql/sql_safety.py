# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Refuse model-written SQL that could change data before it reaches a database.

Agent SQL runs with the connection's own credentials, and the agent's earlier
gates only check that the SQL *parses* and names catalogued tables: a writable
CTE (``WITH d AS (DELETE ...) SELECT ...``), a second statement
(``SELECT 1; DROP ...``) or ``SELECT ... INTO`` all pass them. This is the gate
in front of execution, so it fails closed: SQL it cannot parse is refused too.

It is a backstop, not the control. Functions can have side effects that no
parser can see (a user-defined function, a procedure behind a view), so the
deny-list below names only the well-known ones. The control is a read-only
database role for every connection the agent queries, plus a read-only
transaction where the engine has one (see ``execute_chat_sql``).
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

# Statement roots a read-only answer can have. ``Subquery`` covers a statement
# wrapped in parentheses; what is inside it is still walked below.
_QUERY_ROOTS = (exp.Query, exp.Subquery)

# Nodes that write, change schema or session state, or that sqlglot could not
# parse (``Command`` is its fallback for CALL, VACUUM, GRANT, ...). Searched in
# the whole tree, so a writing CTE or subquery is caught as well.
_FORBIDDEN_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Copy,
    exp.Command,
    exp.Into,  # SELECT ... INTO new_table
    exp.Lock,  # SELECT ... FOR UPDATE / FOR SHARE takes row locks
)

# Well-known side-effecting functions, lower-cased. Not exhaustive by nature.
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        # Postgres
        "pg_sleep",
        "pg_sleep_for",
        "pg_sleep_until",
        "dblink",
        "dblink_exec",
        "dblink_connect",
        "dblink_send_query",
        "set_config",
        "nextval",
        "setval",
        "lo_import",
        "lo_export",
        "lo_unlink",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "pg_advisory_lock",
        "pg_advisory_xact_lock",
        # MySQL
        "sleep",
        "benchmark",
        "get_lock",
        "load_file",
        # ClickHouse
        "sleepeachrow",
    }
)
# Snowflake SYSTEM$ functions cancel queries, abort sessions, change policies...
_FORBIDDEN_FUNCTION_PREFIXES = ("system$",)


class UnsafeSQLError(ValueError):
    """Model-written SQL that is not a single read-only query.

    The message goes back to the model through the reconstruction loop, so it
    says what to change, not only what was wrong.
    """


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return str(node.name).lower()
    return node.sql_name().lower()


def check_read_only(sql: str, dialect: str | None = None) -> None:
    """Raise :class:`UnsafeSQLError` unless *sql* is one read-only query.

    *dialect* is a sqlglot dialect name (``connector.dialect``); ``None`` or an
    empty string parses with sqlglot's default dialect.
    """
    try:
        statements = [
            s for s in sqlglot.parse(sql, read=dialect or None) if s is not None
        ]
    except SqlglotError as exc:  # ParseError, and TokenError (e.g. open quote)
        raise UnsafeSQLError(
            "Refused to run SQL that could not be parsed, so it could not be "
            f"checked as read-only ({str(exc).splitlines()[0]}). Write a single "
            "standard SELECT statement."
        ) from exc

    if len(statements) != 1:
        raise UnsafeSQLError(
            f"Refused to run {len(statements)} statements. Write exactly one "
            "SELECT statement, with no semicolon-separated statements."
        )
    statement = statements[0]

    if not isinstance(statement, _QUERY_ROOTS):
        raise UnsafeSQLError(
            f"Refused to run a {statement.key.upper()} statement. Only read-only "
            "queries are allowed: write a single SELECT (CTEs and UNION are fine)."
        )

    for node in statement.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            raise UnsafeSQLError(
                f"Refused to run a query containing {node.key.upper()}. Only "
                "read-only queries are allowed: remove it, including from any CTE "
                "or subquery, and do not use SELECT INTO or FOR UPDATE."
            )
        if isinstance(node, exp.Func):
            name = _function_name(node)
            if name in _FORBIDDEN_FUNCTIONS or name.startswith(
                _FORBIDDEN_FUNCTION_PREFIXES
            ):
                raise UnsafeSQLError(
                    f"Refused to run a query calling {name}(), which can have side "
                    "effects. Answer the question without it."
                )


__all__ = ["UnsafeSQLError", "check_read_only"]
