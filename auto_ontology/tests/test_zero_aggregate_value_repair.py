# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the literal check on an aggregate that matched no rows.

``SELECT COUNT(*) ... WHERE n_name = 'France'`` returns one row holding 0 when
the column stores ``'FRANCE'``. That row is not an empty result, so the literal
repair used to skip it and the zero was reported as the answer.
"""

import json
from typing import Any

import pytest

from auto_ontology.retrieval.text_to_sql.agents import empty_result_value_repair
from auto_ontology.retrieval.text_to_sql.agents.empty_result_value_repair import (
    EmptyResultValueRepairAgent,
    _is_zero_aggregate_result,
)

_COUNT_SQL = (
    'SELECT COUNT(DISTINCT c."C_CUSTKEY") AS customers '
    'FROM "CUSTOMER" AS c JOIN "NATION" AS n ON c."C_NATIONKEY" = n."N_NATIONKEY" '
    "WHERE n.\"N_NAME\" = 'France'"
)
_MISMATCH = {
    "kind": "string",
    "table": "NATION",
    "column": "N_NAME",
    "used": "France",
    "suggested": ["FRANCE"],
    "actual": [],
}


def _state(sql: str, db_result: Any, **path_state: Any) -> dict[str, Any]:
    return {
        "connectors": [],
        "path_state": {
            "sql_code": sql,
            "sql_response_from_db": db_result,
            "relevant_tables": [],
            **path_state,
        },
    }


@pytest.fixture
def probe_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record literal probes, and have each one report the France mismatch."""
    calls: list[dict[str, Any]] = []

    def fake_find(
        _executor: object, _dialect: object, sql: str, result_was_empty: bool = False
    ) -> list[dict[str, Any]]:
        calls.append({"sql": sql, "result_was_empty": result_was_empty})
        return [dict(_MISMATCH)]

    monkeypatch.setattr(empty_result_value_repair, "find_literal_mismatches", fake_find)
    monkeypatch.setattr(
        empty_result_value_repair, "find_numeric_scale_mismatches", lambda *_: []
    )
    return calls


@pytest.mark.parametrize(
    ("sql", "db_result"),
    [
        (_COUNT_SQL, [{"CUSTOMERS": 0}]),
        (_COUNT_SQL, [json.dumps([{"CUSTOMERS": 0}])]),
        (_COUNT_SQL, [{"CUSTOMERS": "0"}]),
        ("SELECT SUM(x) AS total FROM t WHERE a = 'b'", [{"TOTAL": None}]),
        (
            "SELECT COUNT(*) AS n, SUM(x) AS total FROM t WHERE a = 'b'",
            [{"N": 0, "TOTAL": None}],
        ),
        (
            "WITH f AS (SELECT x FROM t WHERE a = 'b') SELECT SUM(x) AS total FROM f",
            [{"TOTAL": 0.0}],
        ),
    ],
)
def test_aggregate_over_no_rows_is_recognized(sql: str, db_result: Any) -> None:
    assert _is_zero_aggregate_result(sql, db_result)


@pytest.mark.parametrize(
    ("sql", "db_result"),
    [
        # The aggregate found something.
        (_COUNT_SQL, [{"CUSTOMERS": 3}]),
        ("SELECT COUNT(*) AS n, SUM(x) AS total FROM t", [{"N": 0, "TOTAL": 5}]),
        # A stored zero, not an aggregate over nothing.
        ("SELECT discount FROM orders WHERE id = 7", [{"DISCOUNT": 0}]),
        # A grouped query returns no rows at all when nothing matches.
        ("SELECT a, COUNT(*) AS n FROM t GROUP BY a", [{"A": None, "N": 0}]),
        # The only aggregate sits in a subquery; the outer row is a real row.
        ("SELECT n FROM (SELECT COUNT(*) AS n FROM t) AS s", [{"N": 0}]),
        (_COUNT_SQL, [{"CUSTOMERS": 0}, {"CUSTOMERS": 0}]),
        (_COUNT_SQL, [{"CUSTOMERS": False}]),
        (_COUNT_SQL, []),
        ("not sql at all (", [{"N": 0}]),
    ],
)
def test_other_results_are_not_mistaken_for_one(sql: str, db_result: Any) -> None:
    assert not _is_zero_aggregate_result(sql, db_result)


def test_zero_count_with_a_miscased_literal_is_sent_for_repair(
    probe_calls: list[dict[str, Any]],
) -> None:
    out = EmptyResultValueRepairAgent().execute(_state(_COUNT_SQL, [{"CUSTOMERS": 0}]))

    assert out["decision"] == "invalid_sql"
    path_state = out["path_state"]
    assert path_state["value_repair_attempted"] is True
    assert path_state["error_known_fixable"] is True
    assert "FRANCE" in path_state["error"]
    # The high-cardinality point probe is what finds a nation name.
    assert probe_calls == [{"sql": _COUNT_SQL, "result_was_empty": True}]


def test_zero_count_with_sound_literals_stands_as_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero can be the right count, so there is no undiagnosed retry for it."""
    monkeypatch.setattr(
        empty_result_value_repair, "find_literal_mismatches", lambda *_, **__: []
    )
    monkeypatch.setattr(
        empty_result_value_repair, "find_numeric_scale_mismatches", lambda *_: []
    )

    out = EmptyResultValueRepairAgent().execute(_state(_COUNT_SQL, [{"CUSTOMERS": 0}]))

    assert out["decision"] == "valid_sql"
    assert "empty_result_retry_attempted" not in out["path_state"]
    assert "error" not in out["path_state"]


def test_zero_count_is_not_probed_twice(probe_calls: list[dict[str, Any]]) -> None:
    out = EmptyResultValueRepairAgent().execute(
        _state(_COUNT_SQL, [{"CUSTOMERS": 0}], value_repair_attempted=True)
    )

    assert out["decision"] == "valid_sql"
    assert probe_calls == []


def test_non_zero_aggregate_is_never_probed(probe_calls: list[dict[str, Any]]) -> None:
    out = EmptyResultValueRepairAgent().execute(_state(_COUNT_SQL, [{"CUSTOMERS": 12}]))

    assert out["decision"] == "valid_sql"
    assert probe_calls == []
