# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Catch a join that multiplies the rows an aggregate is computed over.

``SUM(o.o_totalprice)`` over ``orders JOIN lineitem`` counts each order once
per line item. The SQL parses, runs and returns a plausible number, and an LLM
reviewer reading it usually agrees -- the agent's intent check passed one
that joined a per-order subquery back to ``customer`` on ``c_mktsegment``, a
~30,000x row explosion whose AVG only came out right because the multiplier
happened to be uniform per group.

The check, per SELECT block: start from each table whose *values* an
aggregate reads (SUM, AVG, COUNT(col); not COUNT(DISTINCT), MIN/MAX or
COUNT(*)), walk its joins outwards, and ask of each table joined in whether it
holds several rows per value of its join key. If one does, every measured row
is repeated that many times. Columns used only in a CASE/IF condition are not
measured values, so ``SUM(CASE WHEN o.prio = '1' THEN li.price END)`` is
judged from ``lineitem`` alone.

"Several rows per key" is answered, cheapest first, from:
1. the catalog: a primary key or a column confirmed unique from the data;
2. a probe of the database on a sample (``GROUP BY key HAVING COUNT(*) > 1``
   over the first rows), cached per table and key.
When neither can answer -- including any derived table joined in -- the join
is left alone: an unknown is not a fan-out. A sample can also miss a key that
repeats rarely, so this under-reports rather than over-reports.

Adapted from ZiStats' ``sql_checks`` fan-out check, which works the same way
on the AST but asks the database every time; here the compiled catalog
answers most joins before any probe.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

import sqlglot
from sqlglot import exp

logger = logging.getLogger(__name__)

# Rows read per probe. Enough to see a repeating key in clustered or random
# order; small enough to stay a sub-second read on any warehouse.
_PROBE_SAMPLE_ROWS = 20_000
_PROBE_TIMEOUT_S = 10.0

KeyLookup = Callable[[str, Optional[str]], dict]
Probe = Callable[[exp.Table, list[exp.Column]], Optional[bool]]

_probe_cache: dict[tuple, Optional[bool]] = {}
_probe_cache_lock = threading.Lock()


@dataclass(frozen=True)
class _Node:
    """A table or derived table introduced in one SELECT block's FROM/JOIN."""

    key: str  # alias, else table name; lower-cased
    expr: exp.Expression  # exp.Table or exp.Subquery

    @property
    def label(self) -> str:
        if isinstance(self.expr, exp.Table):
            return self.expr.name
        return self.expr.alias_or_name


def _block_nodes(select: exp.Select) -> dict[str, _Node]:
    sources: list[exp.Expression] = []
    from_clause = select.args.get("from") or select.args.get("from_")
    if from_clause is not None:
        sources.append(from_clause.this)
    for join in select.args.get("joins") or []:
        sources.append(join.this)
    nodes: dict[str, _Node] = {}
    for source in sources:
        if isinstance(source, exp.Table) and source.name:
            node = _Node(source.alias_or_name.lower(), source)
            nodes[node.key] = node
            # An unaliased table is also reachable by its bare name.
            nodes.setdefault(source.name.lower(), node)
        elif isinstance(source, exp.Subquery) and source.alias:
            node = _Node(source.alias.lower(), source)
            nodes[node.key] = node
    return nodes


ColumnsOf = Callable[[_Node], set[str]]


def _columns_resolver(database_name: str | None, key_lookup: KeyLookup) -> ColumnsOf:
    """Lower-cased column names a node exposes, looked up once per node.

    A table's come from the catalog (``key_lookup(...)["columns"]``); a derived
    table's are its projection's output names.
    """
    cache: dict[int, set[str]] = {}

    def columns_of(node: _Node) -> set[str]:
        if id(node.expr) in cache:
            return cache[id(node.expr)]
        names: set[str] = set()
        if isinstance(node.expr, exp.Table):
            try:
                keys = key_lookup(node.expr.name, database_name)
                names = {c.lower() for c in keys.get("columns") or []}
            except Exception:  # noqa: BLE001 - unknown, resolved elsewhere or not
                logger.debug("column lookup failed for %s", node.expr.name)
        elif isinstance(node.expr.this, exp.Query):
            names = {
                p.alias_or_name.lower()
                for p in node.expr.this.selects
                if p.alias_or_name
            }
        cache[id(node.expr)] = names
        return names

    return columns_of


def _owner(
    col: exp.Column, nodes: dict[str, _Node], columns_of: ColumnsOf | None = None
) -> _Node | None:
    """The node *col* belongs to, or ``None`` when that can't be told.

    A qualified column resolves by its qualifier. An unqualified one resolves
    when the block has a single node, or when exactly one node has a column of
    that name -- models often drop the qualifier on prefixed names such as
    ``SUM("C_ACCTBAL")`` over ``customer JOIN orders``.
    """
    if col.table:
        return nodes.get(col.table.lower())
    distinct = list({id(n.expr): n for n in nodes.values()}.values())
    if len(distinct) == 1:
        return distinct[0]
    if columns_of is None:
        return None
    name = col.name.lower()
    holders = [n for n in distinct if name in columns_of(n)]
    return holders[0] if len(holders) == 1 else None


def _in_this_block(node: exp.Expression, select: exp.Select) -> bool:
    return node.find_ancestor(exp.Select) is select


def _is_condition(col: exp.Column, stop: exp.Expression) -> bool:
    """True when *col* sits in a CASE WHEN / IF condition below *stop*."""
    child: exp.Expression = col
    parent = col.parent
    while parent is not None and child is not stop:
        if isinstance(parent, exp.If) and parent.this is child:
            return True
        child, parent = parent, parent.parent
    return False


def _measured(
    select: exp.Select, nodes: dict[str, _Node], columns_of: ColumnsOf
) -> list[tuple[_Node, exp.Expression]]:
    """(node, aggregate) for every node whose values a multipliable aggregate reads."""
    found: list[tuple[_Node, exp.Expression]] = []
    seen: set[tuple[str, int]] = set()
    for agg in select.find_all(exp.Sum, exp.Avg, exp.Count):
        if not _in_this_block(agg, select):
            continue
        if isinstance(agg, exp.Count):
            arg = agg.this
            if arg is None or isinstance(arg, (exp.Star, exp.Distinct)):
                continue
        for col in agg.find_all(exp.Column):
            if not _in_this_block(col, select) or _is_condition(col, agg):
                continue
            node = _owner(col, nodes, columns_of)
            if node is None:
                continue
            mark = (node.key, id(agg))
            if mark not in seen:
                seen.add(mark)
                found.append((node, agg))
    return found


def _equalities(select: exp.Select) -> list[exp.EQ]:
    """Column = column predicates of this block's JOIN ... ON and WHERE."""
    preds: list[exp.Expression] = [
        j.args["on"] for j in select.args.get("joins") or [] if j.args.get("on")
    ]
    where = select.args.get("where")
    if where is not None:
        preds.append(where.this)
    eqs: list[exp.EQ] = []
    for pred in preds:
        for eq in pred.find_all(exp.EQ):
            if (
                _in_this_block(eq, select)
                and isinstance(eq.left, exp.Column)
                and isinstance(eq.right, exp.Column)
            ):
                eqs.append(eq)
    return eqs


def _edges(
    select: exp.Select, nodes: dict[str, _Node], columns_of: ColumnsOf
) -> dict[tuple[str, str], list[exp.Column]]:
    """(from_key, to_key) -> the to-side's join columns."""
    edges: dict[tuple[str, str], list[exp.Column]] = {}
    for eq in _equalities(select):
        a = _owner(eq.left, nodes, columns_of)
        b = _owner(eq.right, nodes, columns_of)
        if a is None or b is None or a.key == b.key:
            continue
        edges.setdefault((a.key, b.key), []).append(eq.right)
        edges.setdefault((b.key, a.key), []).append(eq.left)
    return edges


def _repeats(
    node: _Node,
    cols: list[exp.Column],
    database_name: str | None,
    key_lookup: KeyLookup,
    probe: Probe | None,
) -> bool:
    """True only when *node* is known to hold several rows per join key."""
    if isinstance(node.expr, exp.Subquery):
        # A derived table joined *in* has no catalog keys and can't be probed
        # by name; its cardinality is unknown, and unknown is never a flag.
        # (As the measured side it is still checked: see _measured.)
        return False
    names = {c.name.lower() for c in cols}
    try:
        keys = key_lookup(node.expr.name, database_name)
    except Exception:  # noqa: BLE001 - catalog trouble must not block a query
        logger.debug("key lookup failed for %s", node.expr.name, exc_info=True)
        keys = {"pk": [], "unique": []}
    unique = {c.lower() for c in keys.get("unique") or []}
    pk = {c.lower() for c in keys.get("pk") or []}
    if names & unique or (pk and pk <= names):
        return False
    if probe is None:
        return False
    return probe(node.expr, cols) is True


def detect_fan_out(
    sql: str,
    dialect: str | None,
    database_name: str | None,
    *,
    key_lookup: KeyLookup,
    probe: Probe | None = None,
) -> str:
    """A reason when a join multiplies the rows an aggregate reads, else ``""``.

    Unparseable SQL returns ``""``: parse errors are another gate's job.
    """
    try:
        parsed = sqlglot.parse_one(sql, read=dialect or None)
    except Exception:  # noqa: BLE001
        return ""
    if parsed is None:
        return ""

    for select in parsed.find_all(exp.Select):
        if not select.args.get("joins"):
            continue
        nodes = _block_nodes(select)
        if len({id(n.expr) for n in nodes.values()}) < 2:
            continue
        columns_of = _columns_resolver(database_name, key_lookup)
        edges = _edges(select, nodes, columns_of)
        if not edges:
            continue
        for start, agg in _measured(select, nodes, columns_of):
            reason = _walk(start, agg, nodes, edges, database_name, key_lookup, probe)
            if reason:
                return reason
    return ""


def _walk(
    start: _Node,
    agg: exp.Expression,
    nodes: dict[str, _Node],
    edges: dict[tuple[str, str], list[exp.Column]],
    database_name: str | None,
    key_lookup: KeyLookup,
    probe: Probe | None,
) -> str:
    visited = {start.key}
    queue: deque[_Node] = deque([start])
    while queue:
        here = queue.popleft()
        for (src, dst), cols in edges.items():
            if src != here.key or dst in visited:
                continue
            there = nodes[dst]
            if _repeats(there, cols, database_name, key_lookup, probe):
                on = ", ".join(f"{there.label}.{c.name}" for c in cols)
                return (
                    f'{agg.sql()} reads values from "{start.label}", but the join '
                    f'to "{there.label}" on {on} matches several "{there.label}" '
                    f'rows per "{here.label}" row, so each value is counted more '
                    f"than once (join fan-out) and the result is inflated or "
                    f'skewed. Aggregate "{start.label}" to the grain you need '
                    f"first (a CTE or subquery grouped by the join key) and join "
                    f'that, join "{there.label}" on a key that is unique in it, or '
                    f"use COUNT(DISTINCT ...) when counting. Keep the question's "
                    f"filters and groupings unchanged."
                )
            visited.add(dst)
            queue.append(there)
    return ""


def sample_repeat_probe(connector: Any, dialect: str | None) -> Probe:
    """A :data:`Probe` that asks *connector* on a sample, cached per key.

    Runs through ``execute_chat_sql``: read-only checked, read-only
    transaction, and a short time cap. Any failure answers ``None`` (unknown).
    """
    from auto_ontology.retrieval.text_to_sql.chat_sql import execute_chat_sql

    database = getattr(connector, "database_name", None)

    def probe(table: exp.Table, cols: list[exp.Column]) -> Optional[bool]:
        bare = table.copy()
        bare.set("alias", None)
        idents = [c.this.copy() for c in cols]
        cache_key = (
            database,
            bare.sql(dialect=dialect),
            tuple(sorted(i.sql(dialect=dialect) for i in idents)),
        )
        with _probe_cache_lock:
            if cache_key in _probe_cache:
                return _probe_cache[cache_key]
        sample = (
            exp.select(*[exp.column(i.copy()) for i in idents])
            .from_(bare)
            .limit(_PROBE_SAMPLE_ROWS)
        )
        query = (
            exp.select("1")
            .from_(sample.subquery("s"))
            .group_by(*[exp.column(i.copy()) for i in idents])
            .having(
                exp.GT(
                    this=exp.Count(this=exp.Star()), expression=exp.Literal.number(1)
                )
            )
            .limit(1)
        )
        try:
            frame = execute_chat_sql(
                connector,
                query.sql(dialect=dialect),
                kind="fan-out probe",
                timeout_s=_PROBE_TIMEOUT_S,
            )
            answer: Optional[bool] = not frame.empty
        except Exception:  # noqa: BLE001 - unknown, never a block
            logger.info("fan-out probe failed for %s", cache_key[1], exc_info=True)
            answer = None
        with _probe_cache_lock:
            _probe_cache[cache_key] = answer
        return answer

    return probe


__all__ = ["detect_fan_out", "sample_repeat_probe"]
