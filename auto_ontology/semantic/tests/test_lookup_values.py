# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for collecting a small table's complete value lists during profiling."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from auto_ontology.semantic import visit_enter
from auto_ontology.semantic.visit_enter import (
    _MAX_INDEXED_VALUE_LEN,
    _PROFILING_SAMPLE_LIMIT,
    _lookup_values,
    calculate_columns_profiling,
)
from auto_ontology.utils.sql_identifiers import qualified_name

_NATION_TYPES: dict[str, str | None] = {
    "N_NATIONKEY": "NUMBER(38,0)",
    "N_NAME": "VARCHAR(25)",
    "N_COMMENT": "TEXT",
}


def _nation(rows: int = 3) -> pd.DataFrame:
    names = ["ALGERIA", "FRANCE", "GERMANY"]
    return pd.DataFrame(
        {
            "N_NATIONKEY": list(range(rows)),
            "N_NAME": [names[i % 3] for i in range(rows)],
            "N_COMMENT": ["x" * (_MAX_INDEXED_VALUE_LEN + 1)] * rows,
        }
    )


def _connector(df: pd.DataFrame) -> MagicMock:
    connector = MagicMock()
    connector.dialect = "snowflake"
    connector.supports_statement_timeout = False
    connector.qualify.side_effect = lambda schema, table: qualified_name(
        schema, table, dialect="snowflake"
    )
    connector.execute.return_value = df
    return connector


def test_table_read_in_full_yields_every_text_value() -> None:
    values = _lookup_values(_nation(), _NATION_TYPES)

    # The name column is unique here, as it is in any reference table, and is
    # the one a question names. Numbers and prose are left out.
    assert values == {"N_NAME": ["ALGERIA", "FRANCE", "GERMANY"]}


def test_repeated_values_are_kept_once_in_first_seen_order() -> None:
    values = _lookup_values(_nation(rows=7), _NATION_TYPES)

    assert values == {"N_NAME": ["ALGERIA", "FRANCE", "GERMANY"]}


def test_table_that_filled_the_row_cap_yields_nothing() -> None:
    # At the cap the frame is a prefix of the table, not the table.
    assert _lookup_values(_nation(rows=_PROFILING_SAMPLE_LIMIT), _NATION_TYPES) == {}
    assert _lookup_values(_nation(rows=_PROFILING_SAMPLE_LIMIT - 1), _NATION_TYPES)


@pytest.mark.parametrize("value", [None, "", "   ", 7, ["a"], {"k": "v"}])
def test_blank_and_non_text_values_are_skipped(value: object) -> None:
    df = pd.DataFrame({"C": [value, "kept"]})

    assert _lookup_values(df, {"C": "TEXT"}) == {"C": ["kept"]}


def test_column_without_a_text_type_is_skipped() -> None:
    df = pd.DataFrame({"D": ["2026-01-01"], "U": ["u"], "T": ["t"]})

    assert _lookup_values(df, {"D": "DATE", "U": None, "T": "TEXT"}) == {"T": ["t"]}


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_profiling_stores_the_values_of_a_small_table(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    stored_lookup_values: MagicMock,
) -> None:
    table = {"id": "t-nation", "name": "NATION", "schema_name": "TPCH_SF1"}
    columns = [{"name": n, "data_type": t} for n, t in _NATION_TYPES.items()]

    calculate_columns_profiling(table, columns, _connector(_nation()))

    stored_lookup_values.assert_called_once_with(
        "t-nation", {"N_NAME": ["ALGERIA", "FRANCE", "GERMANY"]}
    )


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_profiling_clears_the_values_of_a_table_that_outgrew_the_cap(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    stored_lookup_values: MagicMock,
) -> None:
    table = {"id": "t-big", "name": "BIG", "schema_name": "S"}
    columns = [{"name": n, "data_type": t} for n, t in _NATION_TYPES.items()]

    calculate_columns_profiling(
        table, columns, _connector(_nation(rows=_PROFILING_SAMPLE_LIMIT))
    )

    stored_lookup_values.assert_called_once_with("t-big", {})


def test_profiling_clears_the_values_of_an_emptied_table(
    stored_lookup_values: MagicMock,
) -> None:
    table = {"id": "t-empty", "name": "EMPTY", "schema_name": "S"}

    result = calculate_columns_profiling(table, [], _connector(pd.DataFrame()))

    assert result == {}
    stored_lookup_values.assert_called_once_with("t-empty", {})


def test_failed_sample_leaves_stored_values_alone(
    stored_lookup_values: MagicMock,
) -> None:
    connector = _connector(pd.DataFrame())
    connector.execute.side_effect = RuntimeError("warehouse suspended")
    table = {"id": "t-down", "name": "DOWN", "schema_name": "S"}

    try:
        assert calculate_columns_profiling(table, [], connector) == {}
    finally:
        visit_enter._sampling_breaker.record_success(connector)

    stored_lookup_values.assert_not_called()


@patch("auto_ontology.semantic.visit_enter.store_column_date_formats")
@patch("auto_ontology.semantic.visit_enter.store_column_uniqueness")
@patch("auto_ontology.semantic.visit_enter.store_column_sample_values")
def test_failure_to_store_values_does_not_fail_profiling(
    _samples: MagicMock,
    _unique: MagicMock,
    _dates: MagicMock,
    stored_lookup_values: MagicMock,
) -> None:
    stored_lookup_values.side_effect = RuntimeError("database unavailable")
    table = {"id": "t-nation", "name": "NATION", "schema_name": "TPCH_SF1"}
    columns = [{"name": n, "data_type": t} for n, t in _NATION_TYPES.items()]

    result = calculate_columns_profiling(table, columns, _connector(_nation()))

    assert result["N_NAME"]["sample_values"] == ["ALGERIA", "FRANCE", "GERMANY"]
