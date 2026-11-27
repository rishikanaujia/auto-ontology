# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The distinct values columns store, and the search over them.

Written once per table by profiling, for the tables it could read in full.
Read on every question, scoped to the tables retrieval kept, to find which of
the question's words are stored values and how each is actually spelled.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import and_, delete, func, literal, select
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import IN_QUERY_BATCH, store, write_transaction

logger = logging.getLogger(__name__)

# Rows returned by one search. A question names a handful of values; anything
# near this many matches is a column of common words, and the caller keeps only
# a few anchors per column anyway.
_MATCH_LIMIT = 200


def store_column_values(table_id: str, values: dict[str, list[str]]) -> int:
    """Replace the stored values of every column of a table; return the count.

    Replaces rather than adds, across the whole table and not only the columns
    named: a value deleted at the source must stop matching, and a table that
    outgrew full profiling is passed ``{}`` so that its stale list goes too.
    A name with no catalog column is skipped.
    """
    with write_transaction():
        column_ids = {
            row["name"]: row["id"]
            for row in store().query_read(
                select(s.catalog_column.c.id, s.catalog_column.c.name).where(
                    s.catalog_column.c.table_id == table_id
                )
            )
        }
        if not column_ids:
            return 0
        store().query_write(
            delete(s.catalog_column_value).where(
                s.catalog_column_value.c.column_id.in_(list(column_ids.values()))
            )
        )
        rows = [
            {"column_id": column_ids[name], "value": value}
            for name, column_values in values.items()
            if name in column_ids
            for value in dict.fromkeys(column_values)
        ]
        for offset in range(0, len(rows), IN_QUERY_BATCH):
            store().query_write(
                insert(s.catalog_column_value).values(
                    rows[offset : offset + IN_QUERY_BATCH]
                )
            )
        return len(rows)


def fetch_tables_with_column_types(database_name: str) -> list[dict[str, Any]]:
    """Every table of a database with the name and declared type of its columns.

    What profiling needs to read a table and decide which of its columns hold
    text: ``{id, name, schema_name, columns: [{name, data_type}]}`` per table,
    in schema and table order. The database name is matched without regard to
    case, as connectors are.
    """
    rows = store().query_read(
        select(
            s.catalog_table.c.id,
            s.catalog_table.c.name,
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_column.c.name.label("column_name"),
            s.catalog_column.c.data_type,
        )
        .select_from(
            s.catalog_database.join(
                s.catalog_schema,
                s.catalog_schema.c.database_id == s.catalog_database.c.id,
            )
            .join(s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
            .join(s.catalog_column, s.catalog_column.c.table_id == s.catalog_table.c.id)
        )
        .where(func.lower(s.catalog_database.c.name) == database_name.lower())
        .order_by(
            s.catalog_schema.c.name,
            s.catalog_table.c.name,
            s.catalog_column.c.ordinal_position,
        )
    )
    tables: dict[str, dict[str, Any]] = {}
    for row in rows:
        table = tables.setdefault(
            row["id"],
            {
                "id": row["id"],
                "name": row["name"],
                "schema_name": row["schema_name"],
                "columns": [],
            },
        )
        table["columns"].append(
            {"name": row["column_name"], "data_type": row["data_type"]}
        )
    return list(tables.values())


def _matches(table_ids: list[str], *conditions: Any) -> Any:
    """Stored values of *table_ids*' columns that meet *conditions*."""
    return (
        select(
            s.catalog_table.c.name.label("table_name"),
            s.catalog_column.c.name.label("column_name"),
            s.catalog_column_value.c.value,
        )
        .select_from(
            s.catalog_column_value.join(
                s.catalog_column,
                s.catalog_column.c.id == s.catalog_column_value.c.column_id,
            ).join(
                s.catalog_table,
                s.catalog_table.c.id == s.catalog_column.c.table_id,
            )
        )
        .where(and_(s.catalog_column.c.table_id.in_(table_ids), *conditions))
    )


def find_column_values_in_text(table_ids: list[str], text: str) -> list[dict[str, Any]]:
    """Stored values of *table_ids*' columns that occur inside *text*.

    Case is ignored and nothing else is: the value has to appear in the text
    letter for letter. Whether it appears as whole words is the caller's to
    judge, since that depends on what the text is.

    Each row is ``{table_name, column_name, value}``. Returns ``[]`` if the
    query fails: this decorates a prompt, and a question answered without the
    decoration beats one not answered.
    """
    if not table_ids or not text.strip():
        return []
    value = s.catalog_column_value.c.value
    try:
        return store().query_read(
            _matches(
                table_ids,
                func.strpos(func.lower(literal(text)), func.lower(value)) > 0,
            )
            .order_by(func.length(value).desc(), value)
            .limit(_MATCH_LIMIT)
        )
    except Exception:
        logger.warning("find_column_values_in_text: query failed", exc_info=True)
        return []


def find_column_values_resembling_text(
    table_ids: list[str], text: str, threshold: float
) -> list[dict[str, Any]]:
    """Stored values close to some run of whole words in *text*, best first.

    For what an exact search cannot use: 'airports' against a stored 'AIRPORT',
    'Asian' against 'ASIA'. Closeness is ``pg_trgm``'s strict word similarity,
    which compares the value with word-bounded stretches of the text, so a
    value scores on the words it resembles and not on being short.

    A value the text spells out whole scores 1.0 and is returned too; telling
    it from a near miss is the caller's, which already has to judge word
    boundaries for :func:`find_column_values_in_text`.

    Each row is ``{table_name, column_name, value, score}``. Returns ``[]`` if
    the query fails.
    """
    if not table_ids or not text.strip():
        return []
    value = s.catalog_column_value.c.value
    score = func.strict_word_similarity(value, literal(text))
    try:
        return store().query_read(
            _matches(table_ids, score >= threshold)
            .add_columns(score.label("score"))
            .order_by(score.desc(), value)
            .limit(_MATCH_LIMIT)
        )
    except Exception:
        logger.warning(
            "find_column_values_resembling_text: query failed", exc_info=True
        )
        return []
