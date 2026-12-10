# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The stored values a question names, for the ``retrieve`` tool to show.

A table block lists a few sample values per column. A question that names any
other value leaves the model to guess how it is stored, and ``= 'France'``
against a stored ``'FRANCE'`` runs, returns nothing, and reads as "none". The
model can look with ``run_sql``, but only if it thinks to, and each look costs
a turn and a query.

Profiling keeps the complete value list of the text columns it could read in
full (``catalog_column_value``). This looks the question up in the lists of
the tables a ``retrieve`` call shows and names what it finds under them:

    STORED VALUES named in the question:
    - "France": dw.NATION.N_NAME = 'FRANCE'
    - "medium boxes": dw.PART.P_CONTAINER has no value equal to it; closest is 'MED BOX'
    - "urgent": dw.ORDERS.O_PRIORITY has it only inside values like '1-URGENT'

Each kind is worded as what it is, because only the first supports an
equality filter on the stored spelling. No model call and no warehouse query
is made: the search is over the catalog, scoped to the tables shown, and
PII-tagged columns are never searched (see ``auto_ontology.dal.column_values``).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from auto_ontology.dal.column_values import count_column_values
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.retrieval.text_to_sql.value_index import find_indexed_value_anchors

logger = logging.getLogger(__name__)

_HEADER = "STORED VALUES named in the question:"


@dataclass(frozen=True)
class StoredValues:
    """A STORED VALUES block, the tables it names, and the values it names.

    ``keys`` go into :attr:`ToolContext.shown_values` only once the block is
    known to be in the result, so one cut for space is named again later.
    """

    text: str
    tables: list[dict[str, Any]]
    keys: set[tuple[str, str, str]]


def _qualified(table: dict[str, Any]) -> str:
    return ".".join(p for p in (table.get("schema_name"), table.get("name")) if p)


def _search_text(ctx: ToolContext, query: str) -> str:
    """The question as asked, and the model's query when it adds to it.

    The question carries the literals; a query can carry one the model took
    from a clarification or an earlier result.
    """
    question = (ctx.question or "").strip()
    query = (query or "").strip()
    if not question:
        return query
    if not query or query.lower() in question.lower():
        return question
    return f"{question}\n{query}"


def _line(anchor: dict[str, str], tables: dict[str, dict[str, Any]]) -> str:
    table = tables.get(anchor["table_id"], {})
    column = f"{_qualified(table) or anchor['tbl']}.{anchor['col']}"
    phrase, value = anchor["phrase"], anchor["stored_value"]
    if anchor["kind"] == "contains":
        return (
            f'- "{phrase}": {column} has it only inside values like {value!r} '
            "(no value equals it)"
        )
    if anchor["kind"] == "similar":
        return f'- "{phrase}": {column} has no value equal to it; closest is {value!r}'
    return f'- "{phrase}": {column} = {value!r}'


# A column's name split into words: 'DOCType' is "doc type", 'County Name'
# "county name", 'StatusType' "status type".
_NAME_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")
_WORD = re.compile(r"[^\W_]+")
# Words most column names carry, which say nothing about which column is meant.
_GENERIC_COLUMN_WORDS = frozenset(
    "name names code codes type id value values text label desc description".split()
)


def _column_words(column: str) -> set[str]:
    words = {w.lower() for w in _NAME_WORD.findall(column)}
    return {w for w in words if len(w) >= 3 and w not in _GENERIC_COLUMN_WORDS}


def _question_words(question: str, phrase: str) -> set[str]:
    """The question's words other than the value's own, plurals as singulars."""
    own = {w.lower() for w in _WORD.findall(phrase)}
    words = {w.lower() for w in _WORD.findall(question)} - own
    return words | {w[:-1] for w in words if w.endswith("s") and len(w) > 3}


def _ranked(
    group: list[dict[str, str]], question: str, counts: dict[tuple[str, str], int]
) -> list[dict[str, str]]:
    """The columns sharing one matched value, the likeliest filter first.

    First a column whose name the question uses beside the value ('Orange
    County' names a County column); then the column of fewer distinct values,
    the coarser category: a place name that is both a county and a city is
    more often asked of by the county. Otherwise the order found.
    """
    words = _question_words(question, group[0]["phrase"])

    def key(entry: tuple[int, dict[str, str]]) -> tuple[int, float, int]:
        order, anchor = entry
        named = bool(_column_words(anchor["col"]) & words)
        n = counts.get((anchor["table_id"], anchor["col"]))
        return (0 if named else 1, n if n is not None else float("inf"), order)

    return [anchor for _, anchor in sorted(enumerate(group), key=key)]


def _shared_line(group: list[dict[str, str]], tables: dict[str, dict[str, Any]]) -> str:
    """One line for a value stored in several columns, which are not alike.

    Listed as one choice, likeliest first, so the model reads them as
    alternatives to pick from by meaning, not as facts that all hold.
    """
    columns = "; ".join(
        f"{_qualified(tables.get(a['table_id'], {})) or a['tbl']}.{a['col']} = "
        f"{a['stored_value']!r}"
        for a in group
    )
    return (
        f'- "{group[0]["phrase"]}" is stored in {len(group)} columns, each a '
        f"different filter, likeliest first: {columns}. Filter on the one the "
        "question means."
    )


def _with_shared_values(
    anchors: list[dict[str, str]],
    question: str,
    table_ids: list[str],
    tables: dict[str, dict[str, Any]],
) -> list[str]:
    """Lines for *anchors*, one per phrase that names a value in several columns.

    Only equal values are grouped: a resemblance or a containment is already
    worded as uncertain. The grouped line takes the place of the first of its
    anchors. Counts are read only when some phrase is shared.
    """
    groups: dict[str, list[dict[str, str]]] = {}
    for anchor in anchors:
        if anchor["kind"] == "value":
            groups.setdefault(anchor["phrase"].lower(), []).append(anchor)
    shared = {phrase for phrase, group in groups.items() if len(group) > 1}
    counts = count_column_values(table_ids) if shared else {}
    lines: list[str] = []
    for anchor in anchors:
        phrase = anchor["phrase"].lower()
        if anchor["kind"] != "value" or phrase not in shared:
            lines.append(_line(anchor, tables))
        elif groups[phrase][0] is anchor:
            lines.append(
                _shared_line(_ranked(groups[phrase], question, counts), tables)
            )
    return lines


def stored_value_lines(
    ctx: ToolContext, query: str, tables: list[dict[str, Any]]
) -> StoredValues | None:
    """The STORED VALUES block for *tables*, or None when it would be empty.

    A value already named earlier in the episode is not named again. A failed
    search returns None: the lines help, and the tables are the result.
    """
    by_id = {str(t["id"]): t for t in tables if t.get("id")}
    text = _search_text(ctx, query)
    if not by_id or not text:
        return None
    try:
        anchors = find_indexed_value_anchors(text, list(by_id.values()))
    except Exception:
        logger.warning("stored value lookup failed", exc_info=True)
        return None
    kept: list[dict[str, str]] = []
    named: dict[str, dict[str, Any]] = {}
    keys: set[tuple[str, str, str]] = set()
    for anchor in anchors:
        key = (anchor["table_id"], anchor["col"], anchor["stored_value"])
        if key in ctx.shown_values or key in keys or anchor["table_id"] not in by_id:
            continue
        keys.add(key)
        kept.append(anchor)
        named[anchor["table_id"]] = by_id[anchor["table_id"]]
    if not kept:
        return None
    lines = _with_shared_values(kept, ctx.question or text, list(by_id), by_id)
    return StoredValues("\n".join([_HEADER, *lines]), list(named.values()), keys)


# Tables one ``retrieve`` call adds for the values the question names. A
# question names few values; more tables than this would be ones whose values
# match a common word.
_MAX_TABLES_FOR_VALUES = 2


def _reads_as_name(phrase: str) -> bool:
    """Whether *phrase* reads as a name the question gives, not a word it uses.

    Only such a phrase brings in a table the search did not find. A lower-case
    single word ("set", "status", "human") is as likely the question's grammar
    as a value, and every catalog stores some ordinary words; a capitalised
    word, several words, or a word with digits is how a question writes a name
    ('Monterey', 'North Bohemia', 'Brand#23').
    """
    words = phrase.split()
    return len(words) > 1 or any(c.isupper() or c.isdigit() for c in phrase)


def tables_named_by_value(
    ctx: ToolContext, query: str, candidates: list[dict[str, Any]]
) -> list[str]:
    """Ids of *candidates* that store a value the question names, best first.

    For the tables the search missed: the question's value is often the only
    sign of the lookup table its filter belongs to ('Monterey' is a
    ``schools.County``). Only a value the question spells out as whole words
    counts, and only one that reads as a name (:func:`_reads_as_name`). A
    table naming more of the question's values comes first. Nothing is
    searched when there are no candidates, and a failed search adds nothing.
    """
    text = _search_text(ctx, query)
    if not candidates or not text:
        return []
    try:
        anchors = find_indexed_value_anchors(text, candidates)
    except Exception:
        logger.warning("database-wide stored value lookup failed", exc_info=True)
        return []
    phrases: dict[str, set[str]] = {}
    for anchor in anchors:
        if anchor["kind"] == "value" and _reads_as_name(anchor["phrase"]):
            phrases.setdefault(anchor["table_id"], set()).add(anchor["phrase"].lower())
    ranked = sorted(phrases, key=lambda tid: -len(phrases[tid]))
    return ranked[:_MAX_TABLES_FOR_VALUES]


__all__ = ["StoredValues", "stored_value_lines", "tables_named_by_value"]
