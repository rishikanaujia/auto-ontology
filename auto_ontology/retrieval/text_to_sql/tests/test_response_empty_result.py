# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An empty result is reported as no data, not described as an answer."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from auto_ontology.retrieval.text_to_sql.agents import response
from auto_ontology.retrieval.text_to_sql.agents.response import (
    NO_ROWS,
    ResponseAgent,
    state_no_rows,
)

# What the agent wrote for "closing price of AAPL on 2024-03-16", a Saturday.
_EXPLANATION = (
    "This query retrieves the closing stock price of ticker AAPL on March 16, "
    "2024. The result is the numeric price value for that date."
)


@pytest.fixture(autouse=True)
def _plain_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        response, "format_response", lambda candidates, response: response
    )


def _run(db_result: Any) -> str:
    state = {
        "messages": [],
        "path_state": {
            "sql_generation_result": SimpleNamespace(
                sql_code="SELECT 1", response=_EXPLANATION
            ),
            "sql_response_from_db": db_result,
        },
    }
    out = ResponseAgent().execute(state)
    return out["path_state"]["final_response"]["response"]


@pytest.mark.parametrize("db_result", [[], ["[]"], "[]"])
def test_an_empty_result_leads_with_no_data(db_result: Any) -> None:
    text = _run(db_result)

    assert text.startswith(NO_ROWS)
    assert text.endswith(_EXPLANATION)  # still says what was checked


def test_rows_leave_the_explanation_as_it_is() -> None:
    assert _run(['[{"VALUE": 172.62}]']) == _EXPLANATION


def test_a_query_that_never_ran_is_not_called_empty() -> None:
    assert _run(None) == _EXPLANATION


def test_no_explanation_still_says_no_data() -> None:
    assert state_no_rows("  ") == NO_ROWS
