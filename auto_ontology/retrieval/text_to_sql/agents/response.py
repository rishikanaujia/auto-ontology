# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Calculation Response Agent

Formats SQL generation results into user-friendly markdown, assembles the
final response dict (with DB result, sql_code, custom analyses, etc.),
and stores it in ``path_state["final_response"]``.

Combines the responsibilities of the former SQLResponseFormattingAgent and
ResponseAgent into a single graph node.
"""

import logging
from typing import Dict, Any

from langchain_core.messages import AIMessage
from auto_ontology.retrieval.text_to_sql.agents.empty_like_result_check import (
    _is_empty_db_result,
)
from auto_ontology.retrieval.text_to_sql.base import BaseAgent
from auto_ontology.retrieval.text_to_sql.state import AgentState
from auto_ontology.retrieval.data_access.response_formatting import format_response

logger = logging.getLogger(__name__)

NO_ROWS = (
    "**No data found.** The query ran, but no rows in the source match this "
    "question, so there is no value to report."
)


def state_no_rows(explanation: str) -> str:
    """Lead an empty result's reply with the fact that nothing was found.

    The explanation is written with the SQL, before it runs, and describes what
    the query *would* return ("returns the closing price for that day"). Shown
    alone over an empty result, it reads as an answer that never came. The
    repair steps before this one have already retried an empty result, so by
    here it stands: say so first, then what was checked.
    """
    explanation = (explanation or "").strip()
    if not explanation:
        return NO_ROWS
    return f"{NO_ROWS}\n\nWhat was checked: {explanation}"


class ResponseAgent(BaseAgent):
    """
    Final-step agent: format SQL results into markdown, attach DB output,
    and set ``path_state["final_response"]``.

    Input Requirements:
    - path_state["sql_generation_result"]: SQLGenerationModel
    - path_state["sql_response_from_db"]: DB execution result (optional)
    - path_state["relevant_tables"]: table dicts
    - path_state["candidates"]: semantic candidates

    Output:
    - path_state["final_response"]: complete response dict
    - messages: appended AIMessage with formatted text
    """

    def __init__(self):
        super().__init__("calculation_response")

    def validate_input(self, state: AgentState) -> bool:
        path_state = state.get("path_state", {})
        llm_response = path_state.get("sql_generation_result")
        if not llm_response:
            self.logger.warning("No LLM response found for calculation response")
            return False
        return True

    def execute(self, state: AgentState) -> Dict[str, Any]:
        path_state = state.get("path_state", {})
        llm_response = path_state.get("sql_generation_result")

        sql_code = getattr(llm_response, "sql_code", "")
        response_explanation = getattr(llm_response, "response", "")
        candidates_with_entities = path_state.get("candidates", [])
        candidates = [
            item["candidate"]
            if isinstance(item, dict) and "candidate" in item
            else item
            for item in candidates_with_entities
        ]

        sql_response_from_db = path_state.get("sql_response_from_db")
        if _is_empty_db_result(sql_response_from_db):
            response_explanation = state_no_rows(response_explanation)

        formatted_response = format_response(
            candidates=candidates,
            response=response_explanation,
        )

        # --- final dict assembly ---
        sql_columns = path_state.get("sql_columns", [])

        response = {
            "response": formatted_response,
            "sql_code": sql_code,
            "sql_columns": sql_columns,
            "custom_analyses_used": [],
            "sql_response_from_db": sql_response_from_db,
        }

        self.logger.info("Calculation response prepared and returned")

        return {
            "messages": state["messages"] + [AIMessage(content=formatted_response)],
            "path_state": {
                **path_state,
                "formatted_response": formatted_response,
                "final_response": response,
            },
        }
