# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Candidate Retrieval Agent

Searches both VDBs per extracted entity, applies an LLM intent filter on each
entity's raw hits, and stores typed results in path_state.

Responsibilities:
- Search the semantic VDB (ontology_retriever) for ColumnAttribute candidates.
- Search ColumnAttributes with the complete evidence text when evidence is present.
- Search the semantic VDB (semantic_retriever) for CustomAnalysis candidates.
- Search the semantic VDB for one Term hit using path_state["subject"].
- Filter each entity's hits by intent using the LLM (full question, not entity).
- Deduplicate across entities and store results in path_state.
"""

import logging

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict

from langchain_core.messages import SystemMessage

from auto_ontology.catalog.constants import Labels

from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
    SQL_ATTR_SOURCE_BRIDGE,
)

from auto_ontology.dal.custom_analyses import custom_analysis_exists
from auto_ontology.retrieval.data_access.semantic_search import search_semantic_index
from auto_ontology.utils.llm_invoke import invoke_with_structured_output
from auto_ontology.retrieval.text_to_sql.base import BaseAgent
from auto_ontology.retrieval.text_to_sql.models import (
    CandidateFilterModel,
    ColumnAttributeSpec,
    CombinedCandidateFilterModel,
    CustomAnalysisFilterModel,
)
from auto_ontology.retrieval.text_to_sql.state import (
    AgentState,
    get_question_for_processing,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Search / dedup helpers
# ---------------------------------------------------------------------------


def _search_by_label(
    retriever: object,
    entity: str,
    label: str,
    k: int,
    database_name: str | None = None,
) -> list[dict]:
    """Return up to *k* VDB hits for *label*."""
    try:
        return list(
            search_semantic_index(
                retriever,
                entity,
                label_filter=[label],
                per_label_k=k,
                database_name=database_name,
            )
        )
    except Exception:
        logger.warning("%s search failed for entity %r", label, entity, exc_info=True)
        return []


def _dedupe_best_score(hits: list[dict]) -> list[dict]:
    """Deduplicate by id, keeping the hit with the lowest score.

    When hits carry ``query_entity``, accumulate all entities that retrieved
    the same id into ``query_entities`` so per-entity coverage is preserved.
    """
    best: dict[str, dict] = {}
    entities_by_id: dict[str, set[str]] = {}
    evidence_by_id: dict[str, str] = {}
    for hit in hits:
        hid = hit.get("id")
        if hid is None:
            continue
        key = str(hid)
        qe = hit.get("query_entity")
        if qe:
            entities_by_id.setdefault(key, set()).add(str(qe))
        evidence_query = hit.get("query_evidence")
        if evidence_query:
            evidence_by_id[key] = str(evidence_query)
        prev = best.get(key)
        if prev is None or float(hit.get("score") or float("inf")) < float(
            prev.get("score") or float("inf")
        ):
            best[key] = hit
    result: list[dict] = []
    for key, hit in best.items():
        out = dict(hit)
        ents = entities_by_id.get(key)
        if ents:
            out["query_entities"] = sorted(ents)
        if key in evidence_by_id:
            out["query_evidence"] = evidence_by_id[key]
        result.append(out)
    return sorted(
        result,
        key=lambda h: float(h.get("score") or float("inf")),
    )


def _database_name(hit: dict) -> str | None:
    """Return a normalized database name from a semantic hit."""
    database_name = str(hit.get("database_name") or "").strip()
    return database_name or None


def _score(hit: dict) -> float:
    """Return a sortable semantic distance, treating missing scores as worst."""
    score = hit.get("score")
    return float(score) if score is not None else float("inf")


# What a database is charged for a query it has no hit for at all. Cosine
# distance between unrelated texts sits around 0.9-1.0 here, so a missing hit
# costs about as much as an irrelevant one.
_MISSING_DISTANCE = 1.0


@dataclass
class _SearchHits:
    """The raw hits of one retrieval pass, by candidate type."""

    column_attributes: list[dict] = field(default_factory=list)
    custom_analyses: list[dict] = field(default_factory=list)
    sql_attributes: list[dict] = field(default_factory=list)
    subject_terms: list[dict] = field(default_factory=list)

    def database_names(self) -> set[str]:
        """Databases named by any column, custom-analysis or SQL-attribute hit."""
        hits = [*self.column_attributes, *self.custom_analyses, *self.sql_attributes]
        return {name for hit in hits if (name := _database_name(hit)) is not None}

    def scoped_to(self, database_name: str) -> "_SearchHits":
        """Drop the candidate hits that belong to another (or no) database."""
        return _SearchHits(
            column_attributes=_filter_hits_to_database(
                self.column_attributes, database_name
            ),
            custom_analyses=_filter_hits_to_database(
                self.custom_analyses, database_name
            ),
            sql_attributes=_filter_hits_to_database(self.sql_attributes, database_name),
            subject_terms=self.subject_terms,
        )


def _column_query(hit: dict) -> str:
    """The entity (or evidence text) whose search returned this column hit."""
    return str(hit.get("query_entity") or hit.get("query_evidence") or "").strip()


def _best_distance(hits: list[dict]) -> float:
    """Distance of the closest hit, or the missing-hit charge when there is none."""
    best = min((_score(hit) for hit in hits), default=_MISSING_DISTANCE)
    return _MISSING_DISTANCE if best == float("inf") else best


def _database_distance(hits: _SearchHits, column_queries: list[str]) -> float:
    """How far one database's own best matches are from the question.

    The sum of the closest ColumnAttribute distance for each of
    *column_queries*, plus the closest whole-question match (SqlAttribute or
    CustomAnalysis). Lower is better.
    """
    by_query: dict[str, list[dict]] = defaultdict(list)
    for hit in hits.column_attributes:
        by_query[_column_query(hit)].append(hit)
    return sum(
        _best_distance(by_query.get(query, [])) for query in column_queries
    ) + _best_distance([*hits.custom_analyses, *hits.sql_attributes])


def _select_candidate_database(
    hits_by_database: dict[str, _SearchHits],
    column_queries: list[str],
) -> tuple[str | None, dict[str, float]]:
    """Select the database whose own best matches sit closest to the question.

    *hits_by_database* holds, per database, the hits of a search scoped to that
    database, so every database is judged on its own best match for each query.
    Ranking the hits of one search across all databases instead lets the
    database with the most rows take the few top slots on near-ties, whatever
    the quality of the match. Ties go to the database name, for determinism.
    """
    distances = {
        database_name: _database_distance(hits, column_queries)
        for database_name, hits in hits_by_database.items()
    }
    if not distances:
        return None, {}
    selected = min(distances, key=lambda name: (distances[name], name))
    return selected, distances


def _filter_hits_to_database(hits: list[dict], database_name: str) -> list[dict]:
    """Keep only semantic hits belonging to *database_name*."""
    return [hit for hit in hits if _database_name(hit) == database_name]


# ---------------------------------------------------------------------------
# LLM intent filter
# ---------------------------------------------------------------------------

_FILTER_PROMPT_TEMPLATE = """\
You are selecting the single best candidate that matches a user's question.

User question: {question}
Entity being searched: {entity}

Candidates:
{candidates_block}

Return the ID of the single best matching candidate.
Return null if none genuinely match the intent of the question.
"""


def _llm_filter(llm, question: str, entity: str, candidates: list[dict]) -> list[str]:
    """Use the LLM to pick the single best candidate by relevance to *question*.

    Each candidate must have an ``id`` field in its metadata.
    Returns a list with the single best ID, or all IDs on LLM failure.
    """
    if not candidates:
        return []

    all_ids = [str(c.get("id") or "") for c in candidates if c.get("id")]

    candidates_block = "\n".join(
        f"- id: {c.get('id')} | {c.get('text', '')}" for c in candidates if c.get("id")
    )

    messages = [
        SystemMessage(
            content=_FILTER_PROMPT_TEMPLATE.format(
                question=question,
                entity=entity,
                candidates_block=candidates_block,
            )
        )
    ]

    result = invoke_with_structured_output(llm, messages, CandidateFilterModel)
    if result is None or not result.best_id:
        return all_ids

    return [result.best_id]


_CANDIDATE_FILTER_PROMPT = """\
You are filtering candidate {candidate_type} for relevance to a user question.
Keep only candidates that could meaningfully contribute to answering the question.
Remove any that share no common domain, idea, or intent with the question.

User question: {question}

Candidates:
{candidates_block}

Return the list of IDs to KEEP. If none are relevant, return an empty list.
"""

_COMBINED_FILTER_PROMPT = """\
You are filtering two sets of candidates for relevance to a user question.
Keep only candidates that could meaningfully contribute to answering the question.
Remove any that share no common domain, idea, or intent with the question.

User question: {question}

Custom analyses:
{custom_block}

SQL attributes:
{sql_attr_block}

Return the IDs to KEEP for each set separately. Use empty lists if none are relevant.
"""


def _llm_filter_candidates(
    llm, question: str, candidates: list[dict], candidate_type: str
) -> list[dict]:
    """Keep only candidates relevant to *question* via LLM.

    Falls back to the original list on LLM failure.
    """
    if not candidates:
        return []

    candidates_block = "\n".join(
        f"- id: {c.get('id')} | {c.get('text', '')}" for c in candidates if c.get("id")
    )

    messages = [
        SystemMessage(
            content=_CANDIDATE_FILTER_PROMPT.format(
                candidate_type=candidate_type,
                question=question,
                candidates_block=candidates_block,
            )
        )
    ]

    result = invoke_with_structured_output(llm, messages, CustomAnalysisFilterModel)
    if result is None:
        return candidates

    kept_ids = set(result.kept_ids)
    filtered = [c for c in candidates if str(c.get("id") or "") in kept_ids]
    logger.debug(
        "%s filter: %d → %d (kept ids: %s)",
        candidate_type,
        len(candidates),
        len(filtered),
        kept_ids,
    )
    return filtered


def _llm_filter_both(
    llm,
    question: str,
    custom_hits: list[dict],
    sql_attr_hits: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Filter custom analyses and SQL attributes in a single LLM call.

    Falls back to the original lists on LLM failure.
    """
    if not custom_hits and not sql_attr_hits:
        return [], []

    def _fmt(candidates: list[dict]) -> str:
        lines = [
            f"- id: {c.get('id')} | {c.get('text', '')}"
            for c in candidates
            if c.get("id")
        ]
        return "\n".join(lines) if lines else "(none)"

    messages = [
        SystemMessage(
            content=_COMBINED_FILTER_PROMPT.format(
                question=question,
                custom_block=_fmt(custom_hits),
                sql_attr_block=_fmt(sql_attr_hits),
            )
        )
    ]

    result = invoke_with_structured_output(llm, messages, CombinedCandidateFilterModel)
    if result is None:
        return custom_hits, sql_attr_hits

    kept_custom = set(result.custom_analysis_ids)
    kept_sql = set(result.sql_attribute_ids)
    filtered_custom = [c for c in custom_hits if str(c.get("id") or "") in kept_custom]
    filtered_sql = [c for c in sql_attr_hits if str(c.get("id") or "") in kept_sql]

    logger.debug(
        "combined filter: custom %d→%d, sql_attr %d→%d",
        len(custom_hits),
        len(filtered_custom),
        len(sql_attr_hits),
        len(filtered_sql),
    )
    return filtered_custom, filtered_sql


def _all_bridge_sourced(sql_attr_hits: list[dict]) -> bool:
    """Whether every hit in *sql_attr_hits* is a bridge-table structural join.

    Bridge-table SqlAttributes (``source="bridgeTable"``) are LLM-generated,
    schema-only join patterns with no business filter to judge for intent —
    they are always structurally relevant when retrieved. Skipping the LLM
    filter for a pure-bridge batch avoids its latency; any other source (or
    an empty/mixed batch) still goes through the filter as usual. ``source``
    rides along on the hit's own VDB metadata (see ``embed_docs_into_vdb``),
    so this needs no extra lookup.
    """
    if not sql_attr_hits:
        return False
    return all(h.get("source") == SQL_ATTR_SOURCE_BRIDGE for h in sql_attr_hits)


# ---------------------------------------------------------------------------
# ColumnAttributeSpec builder
# ---------------------------------------------------------------------------


def _build_column_attribute_spec(hit: dict) -> ColumnAttributeSpec | None:
    """Build a :class:`ColumnAttributeSpec` from a raw VDB hit dict.

    Expects the hit (or its ``metadata`` sub-dict) to contain ``name`` and
    ``source_column``. Returns ``None`` when required fields are absent.
    """
    # The hit may carry fields directly or nested under ``metadata``.
    meta: dict = hit.get("metadata") or {}
    if isinstance(meta, str):
        import json as _json

        try:
            meta = _json.loads(meta)
        except Exception:
            meta = {}

    def _get(key: str) -> Any:
        return hit.get(key) or meta.get(key)

    name = _get("name") or (hit.get("text") or "").strip() or None
    source_column = _get("source_column")

    if not name or not source_column:
        return None

    return ColumnAttributeSpec(
        name=name,
        source_column=source_column,
        display_name=_get("display_name") or "",
        datatype=_get("datatype") or "",
        description=_get("description"),
    )


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class CandidateRetrievalAgent(BaseAgent):
    """Retrieve ColumnAttribute, CustomAnalysis, SqlAttribute, and subject Term candidates.

    - ColumnAttributes: searched per entity from the semantic VDB.
    - Evidence: the complete evidence text performs one additional
      ColumnAttribute search, and those hits are merged with entity hits.
    - CustomAnalysis: searched once with the full question from the semantic VDB.
    - SqlAttribute: searched once with the full question from the semantic VDB.
    - Subject Term: searched once with ``path_state["subject"]`` (top-1 hit)
      when that key is a non-empty string; skipped when absent/None/blank.

    Deduplicate across entities and store:
    - ``path_state["retrieved_column_attributes"]``: ``list[dict]``
      (each ColumnAttribute hit may include ``query_entity`` /
      ``query_entities`` naming the extraction string(s) that retrieved it)
    - ``path_state["retrieved_custom_analyses"]``:   ``list[dict]``
    - ``path_state["retrieved_sql_attributes"]``:    ``list[dict]``
    - ``path_state["retrieved_subject_term"]``:      ``dict | None``
    """

    def __init__(self):
        super().__init__("candidate_retrieval")

    def validate_input(self, state: AgentState) -> bool:
        question = get_question_for_processing(state)
        if not question:
            self.logger.warning("No question available for retrieval")
            return False
        return True

    def _search(
        self,
        semantic_retriever: object,
        question: str,
        entities: list[str],
        evidence: str,
        subject: str,
        database_name: str | None,
    ) -> _SearchHits:
        """Run every candidate search once, scoped to *database_name* if given."""
        has_custom = custom_analysis_exists(database_name)
        if not has_custom:
            self.logger.info(
                "No CustomAnalysis nodes found for database %r — skipping VDB search",
                database_name,
            )

        search_tasks: list[tuple[str, tuple[str, str, int]]] = [
            *(
                [("custom", (question, Labels.CUSTOM_ANALYSIS, 3))]
                if has_custom
                else []
            ),
            ("sql_attr", (question, LABEL_SQL_ATTRIBUTE, 3)),
            *(
                [("evidence_col_attr", (evidence, LABEL_COLUMN_ATTRIBUTE, 3))]
                if evidence
                else []
            ),
            *[
                (f"col_attr:{entity}", (entity, LABEL_COLUMN_ATTRIBUTE, 2))
                for entity in entities
            ],
            *([("subject_term", (subject, LABEL_TERM, 1))] if subject else []),
        ]

        hits = _SearchHits()
        with ThreadPoolExecutor(max_workers=len(search_tasks) or 1) as pool:
            futures = {
                pool.submit(
                    _search_by_label, semantic_retriever, *args, database_name
                ): key
                for key, args in search_tasks
            }
            for future in as_completed(futures):
                key = futures[future]
                result = future.result()
                if key == "custom":
                    hits.custom_analyses = result
                elif key == "sql_attr":
                    hits.sql_attributes = result
                elif key == "subject_term":
                    hits.subject_terms = result
                elif key == "evidence_col_attr":
                    for hit in result:
                        tagged = dict(hit)
                        tagged["query_evidence"] = evidence
                        hits.column_attributes.append(tagged)
                else:
                    # key is "col_attr:{entity}" — tag each hit for coverage.
                    entity = key.split(":", 1)[1]
                    for hit in result:
                        tagged = dict(hit)
                        tagged["query_entity"] = entity
                        hits.column_attributes.append(tagged)
        return hits

    def execute(self, state: AgentState) -> Dict[str, Any]:
        path_state = state.get("path_state", {})
        question = get_question_for_processing(state)
        raw_entities = path_state.get("entities")
        entities: list[str] = [
            e.strip()
            for e in (raw_entities if isinstance(raw_entities, list) else [])
            if isinstance(e, str) and e.strip()
        ]
        raw_subject = path_state.get("subject")
        subject = (
            raw_subject.strip()
            if isinstance(raw_subject, str) and raw_subject.strip()
            else ""
        )
        llm = state["llm"]
        semantic_retriever = state.get("semantic_retriever")
        target_db = path_state.get("target_db")
        raw_evidence = state.get("evidence")
        evidence = (
            raw_evidence.strip()
            if isinstance(raw_evidence, str) and raw_evidence.strip()
            else ""
        )

        hits = _SearchHits()
        if semantic_retriever is not None:
            hits = self._search(
                semantic_retriever, question, entities, evidence, subject, target_db
            )
            if target_db is None:
                candidates = sorted(hits.database_names())
                if not candidates:
                    self.logger.warning(
                        "No database-scoped semantic hits found; dropping %d "
                        "hits without database_name",
                        len(hits.column_attributes)
                        + len(hits.custom_analyses)
                        + len(hits.sql_attributes),
                    )
                    hits = _SearchHits(subject_terms=hits.subject_terms)
                else:
                    # Search each candidate again on its own. The unscoped pass
                    # only says which databases are in play; its few top slots
                    # per query go to whichever database has the most rows.

                    def _search_scoped(database_name: str) -> _SearchHits:
                        return self._search(
                            semantic_retriever,
                            question,
                            entities,
                            evidence,
                            subject,
                            database_name,
                        ).scoped_to(database_name)

                    with ThreadPoolExecutor(max_workers=len(candidates)) as pool:
                        scoped = dict(
                            zip(candidates, pool.map(_search_scoped, candidates))
                        )
                    column_queries = list(
                        dict.fromkeys([*entities, *([evidence] if evidence else [])])
                    )
                    target_db, distances = _select_candidate_database(
                        scoped, column_queries
                    )
                    self.logger.info(
                        "Selected candidate database %r; distance per candidate: %s",
                        target_db,
                        {name: round(d, 4) for name, d in sorted(distances.items())},
                    )
                    hits = scoped[target_db]

        all_col_attr_hits = hits.column_attributes
        all_custom_hits = hits.custom_analyses
        all_sql_attr_hits = hits.sql_attributes
        subject_term_hits = hits.subject_terms

        if _all_bridge_sourced(all_sql_attr_hits):
            # All hits are structural bridge-table joins — nothing to judge
            # for intent, so only run the (cheaper) single-list filter on
            # custom analyses and skip the combined LLM call entirely.
            all_custom_hits = _llm_filter_candidates(
                llm, question, all_custom_hits, "custom analyses"
            )
        else:
            all_custom_hits, all_sql_attr_hits = _llm_filter_both(
                llm, question, all_custom_hits, all_sql_attr_hits
            )

        deduped_col_attr = _dedupe_best_score(all_col_attr_hits)
        deduped_custom = _dedupe_best_score(all_custom_hits)
        deduped_sql_attr = _dedupe_best_score(all_sql_attr_hits)
        subject_term = subject_term_hits[0] if subject_term_hits else None

        path_state["retrieved_column_attributes"] = deduped_col_attr
        path_state["retrieved_custom_analyses"] = deduped_custom
        path_state["retrieved_sql_attributes"] = deduped_sql_attr
        if subject:
            path_state["retrieved_subject_term"] = subject_term
        else:
            path_state.pop("retrieved_subject_term", None)
        if target_db:
            # Persist the explicit or automatically selected database as the
            # effective scope for every downstream step. Without this,
            # candidate preparation searches all databases again and can combine
            # tables that no single connector can query.
            path_state["target_db"] = target_db

        self.logger.info(
            "Retrieved %d ColumnAttributes, %d CustomAnalysis, "
            "%d SqlAttribute candidates, and subject Term %s "
            "(%d entities queried, subject=%r)",
            len(deduped_col_attr),
            len(deduped_custom),
            len(deduped_sql_attr),
            (
                f"id={subject_term.get('id')!r} score={subject_term.get('score')}"
                if subject_term
                else "None"
            ),
            len(entities),
            subject,
        )

        return {"path_state": path_state}
