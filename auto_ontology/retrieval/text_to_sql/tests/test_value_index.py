# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for looking a question up in the stored values of the tables in scope."""

from typing import Any

import pytest

from auto_ontology.retrieval.text_to_sql import value_index
from auto_ontology.retrieval.text_to_sql.prompts import format_value_anchors_section
from auto_ontology.retrieval.text_to_sql.value_index import (
    find_indexed_value_anchors,
    merge_value_anchors,
)

_TABLES = [{"id": "t-nation", "name": "NATION"}, {"id": "t-region", "name": "REGION"}]


def _row(table: str, column: str, value: str, **extra: Any) -> dict[str, Any]:
    return {"table_name": table, "column_name": column, "value": value, **extra}


def _found(anchors: list[dict[str, str]]) -> list[tuple[str, str, str, str]]:
    return [(a["phrase"], a["col"], a["stored_value"], a["kind"]) for a in anchors]


def test_value_named_in_another_case_is_reported_with_its_stored_spelling(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("NATION", "N_NAME", "FRANCE")]

    anchors = find_indexed_value_anchors("How many customers are in France?", _TABLES)

    assert anchors == [
        {
            "phrase": "France",
            "tbl": "NATION",
            "col": "N_NAME",
            "stored_value": "FRANCE",
            "kind": "value",
        }
    ]


def test_value_inside_a_longer_word_is_not_a_match(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("REGION", "R_NAME", "ASIA")]

    assert find_indexed_value_anchors("Revenue from Asian suppliers", _TABLES) == []


def test_longer_match_in_a_column_hides_the_shorter_one_inside_it(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # The search returns the longest value first.
    stored_values["exact"] = [
        _row("CITY", "NAME", "New York"),
        _row("CITY", "NAME", "York"),
        _row("COUNTY", "NAME", "York"),
    ]

    anchors = find_indexed_value_anchors("Stores in New York", [{"id": "t"}])

    assert _found(anchors) == [
        ("New York", "NAME", "New York", "value"),
        ("York", "NAME", "York", "value"),
    ]
    assert [a["tbl"] for a in anchors] == ["CITY", "COUNTY"]


@pytest.mark.parametrize(
    ("question", "value"),
    [
        # Grammar, not filters.
        ("What is the total number of orders?", "Total"),
        ("List all suppliers", "ALL"),
        # A limit or a year as easily as a stored code.
        ("Top 5 customers", "5"),
        # 'IN' is Indiana only where the question writes the code.
        ("How many branches are in Texas?", "IN"),
    ],
)
def test_words_of_the_question_itself_are_not_values(
    stored_values: dict[str, list[dict[str, Any]]], question: str, value: str
) -> None:
    stored_values["exact"] = [_row("T", "C", value)]

    assert find_indexed_value_anchors(question, [{"id": "t"}]) == []


def test_short_code_matches_where_the_question_writes_the_code(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("STATE", "CODE", "IN")]

    anchors = find_indexed_value_anchors("How many branches does IN have?", _TABLES)

    assert _found(anchors) == [("IN", "CODE", "IN", "value")]


def test_near_miss_is_reported_as_a_resemblance(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["similar"] = [_row("REGION", "R_NAME", "AMERICA", score=0.6)]

    anchors = find_indexed_value_anchors("Revenue from American suppliers", _TABLES)

    assert _found(anchors) == [("American", "R_NAME", "AMERICA", "similar")]


def test_value_spelled_out_whole_is_never_reported_as_a_resemblance(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # The similarity search returns it at 1.0. Here the exact search refused
    # it as the question's own grammar, and that refusal has to stand.
    stored_values["similar"] = [_row("T", "C", "Total", score=1.0)]

    assert find_indexed_value_anchors("What is the total revenue?", _TABLES) == []


def test_resemblance_too_weak_on_the_actual_words_is_dropped(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    # Trigrams put these close; the words themselves are not.
    stored_values["similar"] = [_row("PART", "P_TYPE", "STANDARD", score=0.6)]

    assert find_indexed_value_anchors("Standing orders by nation", _TABLES) == []


def test_column_with_an_exact_match_gets_no_resemblances(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    stored_values["exact"] = [_row("NATION", "N_NAME", "FRANCE")]
    stored_values["similar"] = [_row("NATION", "N_NAME", "FRANCES", score=0.9)]

    anchors = find_indexed_value_anchors("Customers in France", _TABLES)

    assert _found(anchors) == [("France", "N_NAME", "FRANCE", "value")]


def test_one_column_reports_a_bounded_number_of_values(
    stored_values: dict[str, list[dict[str, Any]]],
) -> None:
    names = ["FRANCE", "GERMANY", "BRAZIL", "CANADA", "PERU"]
    stored_values["exact"] = [_row("NATION", "N_NAME", name) for name in names]

    anchors = find_indexed_value_anchors(
        "Compare France, Germany, Brazil, Canada and Peru", _TABLES
    )

    assert len(anchors) == value_index._MAX_ANCHORS_PER_COLUMN


def test_nothing_is_searched_without_tables_or_a_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_: Any) -> list[dict[str, Any]]:
        raise AssertionError("searched")

    monkeypatch.setattr(value_index, "find_column_values_in_text", fail)
    monkeypatch.setattr(value_index, "find_column_values_resembling_text", fail)

    assert find_indexed_value_anchors("Customers in France", []) == []
    assert find_indexed_value_anchors("Customers in France", [{"name": "x"}]) == []
    assert find_indexed_value_anchors("  ", _TABLES) == []


def test_supplied_anchor_wins_over_the_same_fact_from_the_index() -> None:
    supplied = [
        {
            "phrase": "France",
            "tbl": "nation",
            "col": "n_name",
            "stored_value": "FRANCE",
            "n_rows": "1",
        }
    ]
    found = [
        {
            "phrase": "France",
            "tbl": "NATION",
            "col": "N_NAME",
            "stored_value": "FRANCE",
            "kind": "value",
        },
        {
            "phrase": "Asia",
            "tbl": "REGION",
            "col": "R_NAME",
            "stored_value": "ASIA",
            "kind": "value",
        },
    ]

    merged = merge_value_anchors(supplied, found)

    assert merged == [supplied[0], found[1]]


def test_prompt_states_an_exact_match_and_a_resemblance_differently() -> None:
    section = format_value_anchors_section(
        [
            {
                "phrase": "France",
                "tbl": "NATION",
                "col": "N_NAME",
                "stored_value": "FRANCE",
                "kind": "value",
            },
            {
                "phrase": "American",
                "tbl": "REGION",
                "col": "R_NAME",
                "stored_value": "AMERICA",
                "kind": "similar",
            },
        ]
    )

    assert '- "France": NATION."N_NAME" = \'FRANCE\'' in section
    assert (
        '- "American": REGION."R_NAME" stores no value equal to the phrase; '
        "the closest it stores is 'AMERICA'"
    ) in section
    assert "never on the phrase itself" in section
