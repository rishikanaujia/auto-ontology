# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A join that repeats the rows an aggregate reads is caught before it runs."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pytest
from sqlglot import exp

from auto_ontology.retrieval.text_to_sql import fan_out
from auto_ontology.retrieval.text_to_sql.fan_out import (
    detect_fan_out,
    sample_repeat_probe,
)

# What Auto-Ontology's compiled catalog reported for TPC-H on Snowflake: no
# declared keys, columns confirmed unique from sampled data.
_UNIQUE = {
    "customer": ["c_custkey", "c_name"],
    "orders": ["o_orderkey"],
    "lineitem": [],
    "nation": ["n_nationkey", "n_name"],
    "region": ["r_regionkey"],
    "supplier": ["s_suppkey"],
}
# What really repeats, for the stand-in probe.
_REPEATS = {
    ("lineitem", "l_orderkey"),
    ("customer", "c_mktsegment"),
    ("orders", "o_custkey"),
}


_COLUMNS = {
    "customer": ["c_custkey", "c_name", "c_nationkey", "c_acctbal", "c_mktsegment"],
    "orders": ["o_orderkey", "o_custkey", "o_totalprice", "o_orderdate"],
    "lineitem": ["l_orderkey", "l_quantity", "l_extendedprice", "l_discount"],
}


def _lookup(table: str, database: str | None) -> dict:
    return {
        "pk": [],
        "unique": _UNIQUE.get(table.lower(), []),
        "columns": _COLUMNS.get(table.lower(), []),
    }


def test_an_unqualified_measure_is_resolved_through_the_catalog() -> None:
    """Exactly what the agent wrote for "total balance of customers with an
    order": the measure has no table qualifier, so only the catalog's column
    list says it is CUSTOMER's -- and ORDERS repeats per customer."""
    reason = _check(
        'SELECT SUM("C_ACCTBAL") AS total_account_balance '
        'FROM "SNOWFLAKE_SAMPLE_DATA"."TPCH_SF1"."CUSTOMER" AS cust '
        'INNER JOIN "SNOWFLAKE_SAMPLE_DATA"."TPCH_SF1"."ORDERS" AS ord '
        'ON cust."C_CUSTKEY" = ord."O_CUSTKEY"',
        _Probe(),
    )

    assert "fan-out" in reason and "CUSTOMER" in reason


def test_an_unqualified_column_on_two_tables_stays_unresolved() -> None:
    """A name both tables have can't be attributed; it is left alone."""
    assert (
        detect_fan_out(
            "SELECT SUM(amount) FROM a JOIN b ON a.id = b.a_id",
            None,
            None,
            key_lookup=lambda t, d: {
                "pk": [],
                "unique": [],
                "columns": ["amount", "id", "a_id"],
            },
            probe=lambda table, cols: True,
        )
        == ""
    )


class _Probe:
    def __init__(self) -> None:
        self.asked: list[tuple[str, list[str]]] = []

    def __call__(self, table: exp.Table, cols: list[exp.Column]) -> Optional[bool]:
        self.asked.append((table.name.lower(), [c.name.lower() for c in cols]))
        return any((table.name.lower(), c.name.lower()) in _REPEATS for c in cols)


def _check(sql: str, probe: _Probe | None = None) -> str:
    return detect_fan_out(
        sql, "snowflake", "SNOWFLAKE_SAMPLE_DATA", key_lookup=_lookup, probe=probe
    )


@pytest.mark.parametrize(
    "sql",
    [
        # An order-level value summed at line grain.
        "SELECT SUM(o.o_totalprice) FROM orders o "
        "JOIN lineitem l ON o.o_orderkey = l.l_orderkey",
        # Orders counted once per line item.
        "SELECT c.c_name, COUNT(o.o_orderkey) FROM customer c "
        "JOIN orders o ON c.c_custkey = o.o_custkey "
        "JOIN lineitem l ON l.l_orderkey = o.o_orderkey GROUP BY c.c_name",
        # The same, with the join spelled in WHERE.
        "SELECT SUM(o.o_totalprice) FROM orders o, lineitem l "
        "WHERE o.o_orderkey = l.l_orderkey",
        # What the agent wrote for "average line items per order by segment":
        # a per-order subquery joined back to CUSTOMER on the segment.
        'SELECT cust."C_MKTSEGMENT", AVG(olc.line_item_count) FROM '
        '(SELECT ord."O_ORDERKEY", c2."C_MKTSEGMENT", COUNT(li."L_LINENUMBER") '
        'AS line_item_count FROM lineitem AS li JOIN orders AS ord ON li."L_ORDERKEY" '
        '= ord."O_ORDERKEY" JOIN customer AS c2 ON ord."O_CUSTKEY" = c2."C_CUSTKEY" '
        'GROUP BY ord."O_ORDERKEY", c2."C_MKTSEGMENT") AS olc '
        'JOIN customer AS cust ON olc."C_MKTSEGMENT" = cust."C_MKTSEGMENT" '
        'GROUP BY cust."C_MKTSEGMENT"',
    ],
)
def test_a_multiplying_join_is_flagged(sql: str) -> None:
    reason = _check(sql, _Probe())

    assert "fan-out" in reason
    assert "Aggregate" in reason  # says how to fix it, not only what is wrong


@pytest.mark.parametrize(
    "sql",
    [
        # Line-grain measure through dimensions that are unique on their keys.
        "SELECT r.r_name, SUM(l.l_extendedprice * (1 - l.l_discount)) FROM lineitem l "
        "JOIN orders o ON l.l_orderkey = o.o_orderkey "
        "JOIN customer c ON o.o_custkey = c.c_custkey "
        "JOIN nation n ON c.c_nationkey = n.n_nationkey "
        "JOIN region r ON n.n_regionkey = r.r_regionkey GROUP BY r.r_name",
        # An order column used only as a CASE condition is not a measured value.
        "SELECT SUM(CASE WHEN o.o_orderpriority = '1-URGENT' "
        "THEN l.l_extendedprice ELSE 0 END) FROM orders o "
        "JOIN lineitem l ON o.o_orderkey = l.l_orderkey",
        # DISTINCT, MIN/MAX and COUNT(*) are not multiplied by repeats.
        "SELECT COUNT(DISTINCT o.o_orderkey) FROM orders o "
        "JOIN lineitem l ON o.o_orderkey = l.l_orderkey",
        "SELECT MAX(o.o_totalprice) FROM orders o "
        "JOIN lineitem l ON o.o_orderkey = l.l_orderkey",
        "SELECT COUNT(*) FROM orders o JOIN lineitem l ON o.o_orderkey = l.l_orderkey",
        # The right shape for the segment question: aggregate, then join.
        "SELECT c.c_mktsegment, AVG(x.cnt) FROM (SELECT l_orderkey, COUNT(*) AS cnt "
        "FROM lineitem GROUP BY l_orderkey) x "
        "JOIN orders o ON x.l_orderkey = o.o_orderkey "
        "JOIN customer c ON o.o_custkey = c.c_custkey GROUP BY c.c_mktsegment",
        # No join at all.
        "SELECT SUM(o_totalprice) FROM orders",
    ],
)
def test_a_correct_query_passes(sql: str) -> None:
    assert _check(sql, _Probe()) == ""


def test_the_catalog_answers_before_any_probe() -> None:
    probe = _Probe()

    _check(
        "SELECT SUM(l.l_quantity) FROM lineitem l "
        "JOIN orders o ON l.l_orderkey = o.o_orderkey",
        probe,
    )

    assert probe.asked == []  # orders.o_orderkey is known unique


def test_an_unknown_cardinality_is_not_a_fan_out() -> None:
    """No catalog answer and no probe: leave the query alone."""
    assert (
        _check(
            "SELECT SUM(o.o_totalprice) FROM orders o "
            "JOIN lineitem l ON o.o_orderkey = l.l_orderkey",
            probe=None,
        )
        == ""
    )


def test_a_catalog_failure_does_not_block_the_query() -> None:
    def broken(table: str, database: str | None) -> dict:
        raise RuntimeError("catalog down")

    assert (
        detect_fan_out(
            "SELECT SUM(o.o_totalprice) FROM orders o "
            "JOIN lineitem l ON o.o_orderkey = l.l_orderkey",
            "snowflake",
            None,
            key_lookup=broken,
            probe=lambda table, cols: None,
        )
        == ""
    )


def test_unparseable_sql_is_left_to_the_parse_gate() -> None:
    assert _check("SELECT FROM WHERE (", _Probe()) == ""


class _Connector:
    database_name = "SNOWFLAKE_SAMPLE_DATA"
    dialect = "snowflake"
    supports_statement_timeout = True

    def __init__(self, frame: pd.DataFrame | Exception) -> None:
        self.frame = frame
        self.calls: list[tuple[str, dict]] = []

    def execute(self, sql: str, **kwargs: object) -> pd.DataFrame:
        self.calls.append((sql, kwargs))
        if isinstance(self.frame, Exception):
            raise self.frame
        return self.frame


@pytest.fixture(autouse=True)
def _empty_probe_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fan_out, "_probe_cache", {})


def _table_and_cols() -> tuple[exp.Table, list[exp.Column]]:
    select = exp.maybe_parse(
        'SELECT 1 FROM SNOWFLAKE_SAMPLE_DATA.TPCH_SF1."CUSTOMER" AS c '
        'WHERE c."C_MKTSEGMENT" = 1',
        dialect="snowflake",
    )
    return select.find(exp.Table), [select.find(exp.Column)]


def test_the_probe_asks_a_capped_read_only_sample_and_caches_it() -> None:
    connector = _Connector(pd.DataFrame({"1": [1]}))
    probe = sample_repeat_probe(connector, "snowflake")
    table, cols = _table_and_cols()

    assert probe(table, cols) is True
    assert probe(table, cols) is True  # cached: asked once

    assert len(connector.calls) == 1
    sql, kwargs = connector.calls[0]
    assert 'SNOWFLAKE_SAMPLE_DATA.TPCH_SF1."CUSTOMER"' in sql
    assert " AS c" not in sql  # the query's alias is not carried into the probe
    assert "LIMIT 20000" in sql and "HAVING COUNT(*) > 1" in sql
    assert kwargs == {"timeout_s": fan_out._PROBE_TIMEOUT_S}


def test_a_unique_sample_answers_no() -> None:
    probe = sample_repeat_probe(_Connector(pd.DataFrame()), "snowflake")

    assert probe(*_table_and_cols()) is False


def test_a_failed_probe_answers_unknown() -> None:
    probe = sample_repeat_probe(_Connector(RuntimeError("warehouse down")), "snowflake")

    assert probe(*_table_and_cols()) is None
