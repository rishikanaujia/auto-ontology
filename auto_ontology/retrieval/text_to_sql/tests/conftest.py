# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from auto_ontology.retrieval.text_to_sql import value_index
from auto_ontology.retrieval.text_to_sql.react import values as react_values


@pytest.fixture(autouse=True)
def stored_values(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, Any]]]:
    """Stand in for the stored-value search, which reads the database.

    Candidate preparation runs the search on every question, so every test
    that prepares candidates would otherwise open a connection. Empty by
    default; a test that wants matches fills ``exact``, ``similar`` or
    ``words`` with the rows that search would return, and ``counts`` with how
    many values a column holds.
    """
    rows: dict[str, list[dict[str, Any]]] = {
        "exact": [],
        "similar": [],
        "words": [],
        "counts": [],
    }
    monkeypatch.setattr(
        value_index, "find_column_values_in_text", lambda *_: rows["exact"]
    )
    monkeypatch.setattr(
        value_index, "find_column_values_resembling_text", lambda *_: rows["similar"]
    )
    monkeypatch.setattr(
        value_index, "find_column_values_with_words", lambda *_: rows["words"]
    )
    # ``counts``: ``{"table_id", "column_name", "n"}`` per column.
    monkeypatch.setattr(
        react_values,
        "count_column_values",
        lambda *_: {(r["table_id"], r["column_name"]): r["n"] for r in rows["counts"]},
    )
    return rows
