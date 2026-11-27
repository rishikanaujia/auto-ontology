# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Find the stored values a question names, among the tables in scope.

The schema shown to SQL generation carries a few sample values per column. A
question that names any other value leaves the model to guess how it is stored,
and 'France' against a stored 'FRANCE' is a query that runs and matches
nothing. Profiling keeps the complete value list of every table it could read
in full (see ``auto_ontology.dal.column_values``); this looks the question up
in those lists and reports what it finds as value anchors, the same
observations a caller can supply with a request.

The search runs from the values toward the question, not the other way. The
question's filter values are not known in advance: the phrases extraction
produces name concepts ('ASIA region', 'order placement date'), not literals.
A stored value that appears in the question is a literal by construction.

Two kinds of match are reported. A value that occurs in the question as whole
words, ignoring case and punctuation, is stated as a fact (``kind="value"``).
A value that only resembles a word run in it, a plural or a derived form away,
is stated as a resemblance (``kind="similar"``), so that it is never read as proof
that the phrase itself is stored.
"""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from typing import Any

from auto_ontology.dal.column_values import (
    find_column_values_in_text,
    find_column_values_resembling_text,
)

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[A-Za-z0-9]+")

# A value this short matches only where the question spells it in the same
# case. Two- and three-letter codes are ordinary words in lower case ('IN',
# 'OR', 'ME' are states), and a question that means the code writes the code.
_CASE_SENSITIVE_MAX_LEN = 3

# Words a question uses to ask, which some column somewhere stores as a
# category ('Total', 'All', 'Other'). Matching them would turn the question's
# own grammar into filters.
_QUESTION_WORDS = frozenset(
    """
    a all an and any are as at average avg be by count data date day did do
    does each for from had has have how id in is it list many month much name
    names no none not number of on or other others per show sum than that the
    their there these this to total type unknown value values was were what
    when where which who with year yes
    """.split()
)

# pg_trgm strict word similarity a stored value must reach to be offered as a
# resemblance, and the character-level ratio the matched words must then reach.
# Both are needed: trigrams alone favour long values that share a common stem,
# and the ratio alone would compare against every word run in the question.
_SIMILARITY_THRESHOLD = 0.55
_SIMILAR_RATIO = 0.8
# Shorter values resemble too many words for a resemblance to mean anything.
_SIMILAR_MIN_LEN = 4

_MAX_ANCHORS_PER_COLUMN = 3
_MAX_ANCHORS = 12


def _span_in_question(value: str, question: str) -> tuple[int, int] | None:
    """Where *value* occurs in *question* as whole words, or None.

    The match never starts or ends inside a longer word, which is the part the
    database search cannot judge: it finds 'ASIA' inside "Asian".
    """
    tokens = _TOKEN.findall(value)
    if not tokens:
        return None
    pattern = (
        r"(?<![A-Za-z0-9])"
        + r"[^A-Za-z0-9]+".join(re.escape(token) for token in tokens)
        + r"(?![A-Za-z0-9])"
    )
    flags = 0 if len(value.strip()) <= _CASE_SENSITIVE_MAX_LEN else re.IGNORECASE
    match = re.search(pattern, question, flags)
    return match.span() if match else None


def _is_filter_phrase(phrase: str) -> bool:
    """Whether *phrase* can be a filter value rather than the question's grammar."""
    words = [word.lower() for word in _TOKEN.findall(phrase)]
    if not words or all(word.isdigit() for word in words):
        # A bare number is as likely a limit or a year as a stored code.
        return False
    if phrase.isupper() and len(phrase) <= _CASE_SENSITIVE_MAX_LEN:
        # Written as a code, so meant as one: "IN" is not the preposition.
        return True
    return not all(word in _QUESTION_WORDS for word in words)


def _closest_phrase(value: str, question: str) -> tuple[str, float]:
    """The run of question words most like *value*, and how alike it is."""
    size = max(1, len(_TOKEN.findall(value)))
    words = list(_TOKEN.finditer(question))
    best, best_ratio = "", 0.0
    for start in range(0, max(0, len(words) - size + 1)):
        phrase = question[words[start].start() : words[start + size - 1].end()]
        ratio = SequenceMatcher(None, value.lower(), phrase.lower()).ratio()
        if ratio > best_ratio:
            best, best_ratio = phrase, ratio
    return best, best_ratio


def _anchor(row: dict[str, Any], phrase: str, kind: str) -> dict[str, str]:
    return {
        "phrase": phrase,
        "tbl": str(row["table_name"]),
        "col": str(row["column_name"]),
        "stored_value": str(row["value"]),
        "kind": kind,
    }


def find_indexed_value_anchors(
    question: str, relevant_tables: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """Value anchors for the stored values *question* names in *relevant_tables*.

    Exact matches come first, longest phrase first; within one column a match
    lying inside a longer one is dropped, so "New York" does not also report
    "York". Resemblances follow, and only for columns with no exact match: a
    column that already holds the question's word needs no second guess.
    """
    table_ids = [str(table["id"]) for table in relevant_tables if table.get("id")]
    if not table_ids or not question.strip():
        return []

    anchors: list[dict[str, str]] = []
    spans_by_column: dict[tuple[str, str], list[tuple[int, int]]] = {}

    for row in find_column_values_in_text(table_ids, question):
        span = _span_in_question(str(row["value"]), question)
        if span is None:
            continue
        phrase = question[span[0] : span[1]]
        if not _is_filter_phrase(phrase):
            continue
        column = (str(row["table_name"]), str(row["column_name"]))
        taken = spans_by_column.setdefault(column, [])
        # Rows arrive longest value first, so anything already taken is at
        # least as long as this one.
        if any(start <= span[0] and span[1] <= end for start, end in taken):
            continue
        if len(taken) >= _MAX_ANCHORS_PER_COLUMN:
            continue
        taken.append(span)
        anchors.append(_anchor(row, phrase, "value"))

    similar_per_column: dict[tuple[str, str], int] = {}
    for row in find_column_values_resembling_text(
        table_ids, question, _SIMILARITY_THRESHOLD
    ):
        value = str(row["value"])
        column = (str(row["table_name"]), str(row["column_name"]))
        if column in spans_by_column or len(value.strip()) < _SIMILAR_MIN_LEN:
            continue
        if _span_in_question(value, question) is not None:
            # Spelled out whole: the exact search's to report or to refuse.
            continue
        if similar_per_column.get(column, 0) >= _MAX_ANCHORS_PER_COLUMN:
            continue
        phrase, ratio = _closest_phrase(value, question)
        if ratio < _SIMILAR_RATIO or not _is_filter_phrase(phrase):
            continue
        similar_per_column[column] = similar_per_column.get(column, 0) + 1
        anchors.append(_anchor(row, phrase, "similar"))

    return anchors[:_MAX_ANCHORS]


def merge_value_anchors(
    supplied: list[dict[str, Any]], found: list[dict[str, str]]
) -> list[dict[str, Any]]:
    """*supplied* anchors followed by the *found* ones they do not already state.

    A caller's anchor was looked up in the live database and carries a row
    count; the index's says the same thing with less, so the caller's wins.
    """
    stated = {
        (
            str(anchor.get("tbl") or "").lower(),
            str(anchor.get("col") or "").lower(),
            str(anchor.get("stored_value") or ""),
        )
        for anchor in supplied
    }
    merged = list(supplied)
    for anchor in found:
        key = (anchor["tbl"].lower(), anchor["col"].lower(), anchor["stored_value"])
        if key not in stated:
            stated.add(key)
            merged.append(anchor)
    return merged


__all__ = ["find_indexed_value_anchors", "merge_value_anchors"]
