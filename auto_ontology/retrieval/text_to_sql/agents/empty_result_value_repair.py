# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Empty-result value repair, and the last-resort retry behind it.

Runs right after execution, only when the query came back empty. It checks the
filter literals against the columns' actual distinct values and, when a literal
is a near-miss of a real value (wrong case / spelling), routes once to the
existing reconstruction node with a targeted hint. On the common path (non-empty
result) it is a single boolean check — no probes, no LLM call.

An ungrouped aggregate that matched no rows gets the same literal check: it
returns one row holding 0 or NULL rather than nothing, so it would otherwise
pass as an answer. With no bad literal found, that zero stands.

This is the last node before the response, so when the result is still empty and
neither this check nor the empty-LIKE one found anything to fix, it sends the
query back for one undiagnosed regeneration rather than returning nothing. The
measured causes of a surviving empty result are not literal typos: a filter
naming a column that doesn't hold that value, a join dropping the rows, or a
date compared in the wrong format. None are repairable from a probe, and all are
things a fresh derivation can get right — so unlike the targeted paths above,
this one deliberately omits ``error_known_fixable`` and lets reconstruction's
classifier reach for different tables if it judges the data to be elsewhere.

An empty result can legitimately be the correct answer, so the retry is
one-shot and never rejects the regenerated query for also coming back empty —
the cost of being wrong here is one extra reconstruction, not a lost answer.
"""

from __future__ import annotations

from typing import Any, Dict

import sqlglot
from sqlglot import exp

from auto_ontology.retrieval.text_to_sql.agents.empty_like_result_check import (
    _get_sql_code,
    _is_empty_db_result,
    _parse_db_rows,
)
from auto_ontology.retrieval.text_to_sql.base import BaseAgent
from auto_ontology.retrieval.text_to_sql.connector_routing import (
    resolve_connector_from_tables,
)
from auto_ontology.retrieval.text_to_sql.db_probe.executor import ProbeExecutor
from auto_ontology.retrieval.text_to_sql.db_probe.literal_check import (
    build_value_repair_error,
    find_literal_mismatches,
    find_numeric_scale_mismatches,
)
from auto_ontology.retrieval.text_to_sql.state import AgentState


def build_empty_result_retry_error() -> str:
    """Instruction for an empty result no check could diagnose.

    Deliberately names the causes that actually produce one (wrong column for
    the value, over-restrictive join, format mismatch) instead of asking for a
    generic retry, and asks for a re-derivation rather than an edit — a patch of
    the existing SQL tends to preserve the very table choice that is wrong.
    """
    return (
        "SQL executed successfully but returned an empty result set. The query "
        "is valid and its filter literals were checked against the database, so "
        "this is not a typo in a value — the query is asking the wrong question "
        "of the data. Re-derive it from the schema rather than editing it, and "
        "reconsider in particular:\n"
        "- whether each filtered value is stored in the column being filtered, "
        "or actually lives in a different column or table;\n"
        "- whether a join is dropping the rows of interest (a row that exists "
        "in one table may have no counterpart in another);\n"
        "- whether a date, time, or number is compared in the format and units "
        "the column really uses.\n"
        "If the question can be answered from different tables, prefer those."
    )


def _is_zero_or_null(value: Any) -> bool:
    """Whether *value* is what an aggregate yields over no rows: NULL or zero."""
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    try:
        return float(value) == 0.0
    except (TypeError, ValueError):
        return False


def _is_zero_aggregate_result(sql: str, db_result: Any) -> bool:
    """Whether an ungrouped aggregate came back with nothing to aggregate.

    ``SELECT COUNT(*) ... WHERE name = 'France'`` matches no row when the column
    stores ``'FRANCE'``, yet it still returns one row — holding 0 — so it never
    looks empty. That single all-zero-or-NULL row is the aggregate's way of
    saying "no rows", and is worth the same literal check as an empty result.

    Grouped queries are left out: they do return zero rows when nothing
    matches. So is a row of zeros from a query with no aggregate, which is a
    stored value, not an absence.
    """
    rows = _parse_db_rows(db_result)
    if len(rows) != 1 or not rows[0]:
        return False
    if not all(_is_zero_or_null(value) for value in rows[0].values()):
        return False
    try:
        tree = sqlglot.parse_one(sql)
    except Exception:  # noqa: BLE001 — an unparsable query is simply not checked
        return False
    if not isinstance(tree, exp.Select) or tree.args.get("group"):
        return False
    return any(
        aggregate.find_ancestor(exp.Select) is tree
        for aggregate in tree.find_all(exp.AggFunc)
    )


class EmptyResultValueRepairAgent(BaseAgent):
    """Repair a bad filter literal, or regenerate an empty result outright."""

    def __init__(self) -> None:
        super().__init__("empty_result_value_repair")

    def validate_input(self, state: AgentState) -> bool:
        path_state = state.get("path_state", {})
        if path_state.get("sql_response_from_db") is None:
            self.logger.warning("No SQL execution result found for value repair")
            return False
        return True

    def execute(self, state: AgentState) -> Dict[str, Any]:
        path_state = dict(state.get("path_state", {}))
        sql_code = _get_sql_code(path_state)
        db_result = path_state.get("sql_response_from_db")

        empty = _is_empty_db_result(db_result)
        # An ungrouped aggregate over no rows still returns one row (COUNT = 0,
        # SUM = NULL), so it has to be recognized separately.
        zero_aggregate = not empty and _is_zero_aggregate_result(sql_code, db_result)

        # Common path: query returned rows → nothing to repair, zero cost.
        if not empty and not zero_aggregate:
            return {"decision": "valid_sql", "path_state": path_state}
        outcome = "Empty result" if empty else "Aggregate over no rows"

        mismatches: list[dict[str, Any]] = []
        if path_state.get("value_repair_attempted"):
            self.logger.info("Value repair already attempted — skipping the probe")
        else:
            connectors = state.get("connectors") or []
            relevant_tables = list(path_state.get("relevant_tables") or [])
            connector = resolve_connector_from_tables(relevant_tables, connectors)
            dialect = getattr(connector, "dialect", None)

            with ProbeExecutor(connector) as executor:
                # Reached only when the query matched no rows, so the extra
                # high-cardinality literal check is warranted here (and only here).
                mismatches = find_literal_mismatches(
                    executor, dialect, sql_code, result_was_empty=True
                )
                mismatches += find_numeric_scale_mismatches(executor, dialect, sql_code)

        if mismatches:
            path_state["value_repair_attempted"] = True
            path_state["error"] = build_value_repair_error(mismatches)
            # This error was derived from a live probe against the query's own
            # already-joined tables — the fix is always "use the real value we
            # just found there," never "go search for a new table." Skip
            # reconstruction's LLM error-classification for it (see
            # sql_reconstruction.py) so it can't be misread as missing_data.
            path_state["error_known_fixable"] = True
            self.logger.info(
                "[%s] %s — routing to reconstruction to fix %d literal(s): %s",
                path_state.get("task_id", "?"),
                outcome,
                len(mismatches),
                [f"{m['table']}.{m['column']}='{m['used']}'" for m in mismatches],
            )
            return {"decision": "invalid_sql", "path_state": path_state}

        if zero_aggregate:
            # Zero is an answer in a way an empty table is not ("how many
            # orders were late?"), so with no bad literal found it stands. The
            # undiagnosed retry below is for results that answer nothing.
            return {"decision": "valid_sql", "path_state": path_state}

        if path_state.get("empty_result_retry_attempted"):
            self.logger.info(
                "Empty result persisted after an undiagnosed retry — passing through"
            )
            return {"decision": "valid_sql", "path_state": path_state}

        # Nothing diagnosable, and an empty result answers nothing. Regenerate
        # once, without error_known_fixable so the classifier may look elsewhere.
        path_state["empty_result_retry_attempted"] = True
        path_state["error"] = build_empty_result_retry_error()
        self.logger.info(
            "[%s] Empty result with no diagnosable cause — routing to "
            "reconstruction for one undiagnosed retry",
            path_state.get("task_id", "?"),
        )
        return {"decision": "invalid_sql", "path_state": path_state}


__all__ = ["EmptyResultValueRepairAgent", "build_empty_result_retry_error"]
