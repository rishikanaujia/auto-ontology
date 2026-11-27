# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Any, cast

import pytest

from auto_ontology.retrieval.text_to_sql.agents import candidates_retrieval
from auto_ontology.retrieval.text_to_sql.agents.candidates_retrieval import (
    CandidateRetrievalAgent,
    _SearchHits,
    _select_candidate_database,
)
from auto_ontology.retrieval.text_to_sql.state import AgentState
from auto_ontology.semantic.constants import (
    LABEL_COLUMN_ATTRIBUTE,
    LABEL_SQL_ATTRIBUTE,
    LABEL_TERM,
)


def _hit(
    hit_id: str,
    database_name: str | None,
    score: float,
    *,
    query_entity: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    hit: dict[str, Any] = {
        "id": hit_id,
        "text": hit_id,
        "score": score,
    }
    if database_name is not None:
        hit["database_name"] = database_name
    if query_entity is not None:
        hit["query_entity"] = query_entity
    if source is not None:
        hit["source"] = source
    return hit


def _state(
    entities: list[str],
    *,
    target_db: str | None = None,
    evidence: str | None = None,
) -> AgentState:
    path_state: dict[str, Any] = {"entities": entities}
    if target_db is not None:
        path_state["target_db"] = target_db
    state = {
        "initial_question": "question",
        "llm": object(),
        "path_state": path_state,
        "semantic_retriever": object(),
    }
    if evidence is not None:
        state["evidence"] = evidence
    return cast(AgentState, state)


def test_selects_database_by_match_distance_not_hit_count() -> None:
    # db-b has more hits, but its best match for each query is further away.
    hits_by_database = {
        "db-a": _SearchHits(
            column_attributes=[
                _hit("a-revenue", "db-a", 0.3, query_entity="revenue"),
                _hit("a-region", "db-a", 0.4, query_entity="region"),
            ],
            sql_attributes=[_hit("a-sql", "db-a", 0.5)],
        ),
        "db-b": _SearchHits(
            column_attributes=[
                _hit("b-revenue-1", "db-b", 0.6, query_entity="revenue"),
                _hit("b-revenue-2", "db-b", 0.7, query_entity="revenue"),
                _hit("b-region-1", "db-b", 0.6, query_entity="region"),
                _hit("b-region-2", "db-b", 0.7, query_entity="region"),
            ],
            custom_analyses=[_hit("b-custom", "db-b", 0.6)],
            sql_attributes=[_hit("b-sql", "db-b", 0.7)],
        ),
    }

    selected, distances = _select_candidate_database(
        hits_by_database, ["revenue", "region"]
    )

    assert selected == "db-a"
    assert distances == pytest.approx({"db-a": 1.2, "db-b": 1.8})


def test_one_strong_match_outweighs_several_narrow_wins() -> None:
    # The shape of the misrouted TPCH question: the large database edges the
    # small one on three generic entities, the small one owns the specific one
    # and the whole-question match.
    hits_by_database = {
        "large": _SearchHits(
            column_attributes=[
                _hit("l-order", "large", 0.63, query_entity="order"),
                _hit("l-date", "large", 0.70, query_entity="order date"),
                _hit("l-revenue", "large", 0.72, query_entity="revenue"),
                _hit("l-region", "large", 0.59, query_entity="region"),
            ],
            sql_attributes=[_hit("l-sql", "large", 0.76)],
        ),
        "small": _SearchHits(
            column_attributes=[
                _hit("s-order", "small", 0.65, query_entity="order"),
                _hit("s-date", "small", 0.43, query_entity="order date"),
                _hit("s-revenue", "small", 0.89, query_entity="revenue"),
                _hit("s-region", "small", 0.63, query_entity="region"),
            ],
            sql_attributes=[_hit("s-sql", "small", 0.62)],
        ),
    }

    selected, _ = _select_candidate_database(
        hits_by_database, ["order", "order date", "revenue", "region"]
    )

    assert selected == "small"


def test_query_without_a_hit_is_charged_the_missing_distance() -> None:
    hits_by_database = {
        # Close on revenue, nothing at all for region or the whole question.
        "db-a": _SearchHits(
            column_attributes=[_hit("a-revenue", "db-a", 0.1, query_entity="revenue")]
        ),
        "db-b": _SearchHits(
            column_attributes=[
                _hit("b-revenue", "db-b", 0.5, query_entity="revenue"),
                _hit("b-region", "db-b", 0.5, query_entity="region"),
            ],
            sql_attributes=[_hit("b-sql", "db-b", 0.5)],
        ),
    }

    selected, distances = _select_candidate_database(
        hits_by_database, ["revenue", "region"]
    )

    assert selected == "db-b"
    assert distances == pytest.approx({"db-a": 2.1, "db-b": 1.5})


def test_evidence_hits_count_as_their_own_query() -> None:
    evidence = "Revenue is extended price times one minus discount."
    hits_by_database = {
        "db-a": _SearchHits(
            column_attributes=[
                _hit("a-revenue", "db-a", 0.5, query_entity="revenue"),
                {**_hit("a-evidence", "db-a", 0.2), "query_evidence": evidence},
            ]
        ),
        "db-b": _SearchHits(
            column_attributes=[
                _hit("b-revenue", "db-b", 0.4, query_entity="revenue"),
                {**_hit("b-evidence", "db-b", 0.8), "query_evidence": evidence},
            ]
        ),
    }

    selected, _ = _select_candidate_database(hits_by_database, ["revenue", evidence])

    assert selected == "db-a"


def test_database_selection_ties_go_to_the_name() -> None:
    hits_by_database = {
        name: _SearchHits(
            column_attributes=[_hit(name, name, 0.2, query_entity="revenue")]
        )
        for name in ("db-b", "db-a")
    }

    selected, _ = _select_candidate_database(hits_by_database, ["revenue"])

    assert selected == "db-a"


def test_no_candidate_databases_selects_nothing() -> None:
    assert _select_candidate_database({}, ["revenue"]) == (None, {})


def test_unscoped_retrieval_rescopes_every_search_to_the_closest_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str | None]] = []
    # Closest hit per database for a search scoped to it. db-b outranks db-a on
    # every unscoped search, by a hair; db-a is the only one with a customer.
    scoped_scores = {"db-a": 0.2, "db-b": 0.19}

    def fake_search(
        _retriever: object,
        entity: str,
        label: str,
        _k: int,
        database_name: str | None = None,
    ) -> list[dict]:
        calls.append((entity, label, database_name))
        if label == LABEL_TERM:
            return [_hit(f"{database_name}-term", database_name, 0.3)]
        if database_name is None:
            # The unscoped pass: db-b takes the slots, and customer only turns
            # up a hit that names no database.
            if entity == "customer":
                return [_hit("missing-customer-db", None, 0.1)]
            return [
                _hit(f"db-b-{label}-{entity}", "db-b", scoped_scores["db-b"]),
                _hit(f"db-a-{label}-{entity}", "db-a", scoped_scores["db-a"]),
                _hit("missing-db", None, 0.01),
            ]
        if entity == "customer":
            score = 0.2 if database_name == "db-a" else 0.9
        else:
            score = scoped_scores[database_name]
        return [
            _hit(f"{database_name}-{label}-{entity}", database_name, score),
            # A stray row from elsewhere must not survive the scoping.
            _hit("stray", "db-other", 0.01),
        ]

    filtered_inputs: dict[str, list[dict]] = {}

    def fake_filter(
        _llm: object,
        _question: str,
        custom_hits: list[dict],
        sql_hits: list[dict],
    ) -> tuple[list[dict], list[dict]]:
        filtered_inputs["custom"] = custom_hits
        filtered_inputs["sql"] = sql_hits
        return custom_hits, sql_hits

    monkeypatch.setattr(candidates_retrieval, "_search_by_label", fake_search)
    monkeypatch.setattr(candidates_retrieval, "_llm_filter_both", fake_filter)
    monkeypatch.setattr(candidates_retrieval, "custom_analysis_exists", lambda *_: True)

    state = _state(["revenue", "region", "customer"])
    state["path_state"]["subject"] = "revenue"
    result = CandidateRetrievalAgent().execute(state)
    path_state = result["path_state"]

    # db-b: 0.19 + 0.19 + 0.9 + 0.19 = 1.47; db-a: 0.2 * 4 = 0.8.
    assert path_state["target_db"] == "db-a"
    for key in (
        "retrieved_column_attributes",
        "retrieved_custom_analyses",
        "retrieved_sql_attributes",
    ):
        assert {hit["database_name"] for hit in path_state[key]} == {"db-a"}
    assert [hit["id"] for hit in filtered_inputs["sql"]] == [
        f"db-a-{LABEL_SQL_ATTRIBUTE}-question"
    ]
    assert len(filtered_inputs["custom"]) == 1

    # Every entity was searched again inside each candidate database, so the
    # one the unscoped pass missed is covered without a separate backfill.
    for database_name in ("db-a", "db-b"):
        for entity in ("revenue", "region", "customer"):
            assert (entity, LABEL_COLUMN_ATTRIBUTE, database_name) in calls
    assert not any(database_name == "db-other" for _, _, database_name in calls)

    column_by_id = {hit["id"]: hit for hit in path_state["retrieved_column_attributes"]}
    assert column_by_id[f"db-a-{LABEL_COLUMN_ATTRIBUTE}-customer"][
        "query_entities"
    ] == ["customer"]
    assert "missing-db" not in column_by_id
    assert "stray" not in column_by_id
    # The subject Term comes from the selected database, not the unscoped pass.
    assert path_state["retrieved_subject_term"]["id"] == "db-a-term"


def test_unscoped_retrieval_without_database_hits_drops_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str | None] = []

    def fake_search(
        _retriever: object,
        _entity: str,
        _label: str,
        _k: int,
        database_name: str | None = None,
    ) -> list[dict]:
        calls.append(database_name)
        return [_hit("missing-db", None, 0.1)]

    monkeypatch.setattr(candidates_retrieval, "_search_by_label", fake_search)
    monkeypatch.setattr(
        candidates_retrieval,
        "_llm_filter_both",
        lambda _llm, _question, custom, sql: (custom, sql),
    )
    monkeypatch.setattr(
        candidates_retrieval, "custom_analysis_exists", lambda *_: False
    )

    path_state = CandidateRetrievalAgent().execute(_state(["revenue"]))["path_state"]

    assert path_state["retrieved_column_attributes"] == []
    assert path_state["retrieved_sql_attributes"] == []
    assert "target_db" not in path_state
    assert set(calls) == {None}


def test_all_bridge_sourced_true_when_every_hit_is_bridge() -> None:
    hits = [
        _hit("bridge-1", "db-a", 0.1, source="bridgeTable"),
        _hit("bridge-2", "db-a", 0.2, source="bridgeTable"),
    ]

    assert candidates_retrieval._all_bridge_sourced(hits) is True


@pytest.mark.parametrize(
    "sources",
    [
        ("bridgeTable", "sql"),
        ("sql", "sql"),
        (None, None),
    ],
)
def test_all_bridge_sourced_false_for_mixed_missing_or_non_bridge(
    sources: tuple[str | None, str | None],
) -> None:
    hits = [
        _hit("a", "db-a", 0.1, source=sources[0]),
        _hit("b", "db-a", 0.2, source=sources[1]),
    ]

    assert candidates_retrieval._all_bridge_sourced(hits) is False


def test_all_bridge_sourced_false_for_empty_hits() -> None:
    assert candidates_retrieval._all_bridge_sourced([]) is False


def test_bridge_sourced_sql_attrs_skip_llm_filter_but_custom_still_filtered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_search(
        _retriever: object,
        entity: str,
        label: str,
        _k: int,
        database_name: str | None = None,
    ) -> list[dict]:
        if label == LABEL_SQL_ATTRIBUTE:
            return [_hit("bridge-1", "db-a", 0.1, source="bridgeTable")]
        if label == LABEL_COLUMN_ATTRIBUTE:
            return [_hit(f"a-{entity}", "db-a", 0.1)]
        return [_hit("a-custom", "db-a", 0.2)]

    both_calls: list[object] = []
    single_calls: list[tuple[list[dict], str]] = []

    monkeypatch.setattr(candidates_retrieval, "_search_by_label", fake_search)
    monkeypatch.setattr(
        candidates_retrieval,
        "_llm_filter_both",
        lambda *args: both_calls.append(args) or (args[2], args[3]),
    )

    def fake_single_filter(
        _llm: object, _question: str, candidates: list[dict], candidate_type: str
    ) -> list[dict]:
        single_calls.append((candidates, candidate_type))
        return candidates

    monkeypatch.setattr(
        candidates_retrieval, "_llm_filter_candidates", fake_single_filter
    )

    result = CandidateRetrievalAgent().execute(_state(["revenue"], target_db="db-a"))

    assert not both_calls
    assert len(single_calls) == 1
    assert single_calls[0][1] == "custom analyses"
    assert [h["id"] for h in result["path_state"]["retrieved_sql_attributes"]] == [
        "bridge-1"
    ]


def test_explicit_target_db_preserves_existing_search_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, str | None]] = []

    def fake_search(
        _retriever: object,
        entity: str,
        label: str,
        _k: int,
        database_name: str | None = None,
    ) -> list[dict]:
        calls.append((entity, label, database_name))
        return [_hit(f"{label}-{entity}", "db-a", 0.2)]

    monkeypatch.setattr(candidates_retrieval, "_search_by_label", fake_search)
    monkeypatch.setattr(
        candidates_retrieval,
        "_llm_filter_both",
        lambda _llm, _question, custom, sql: (custom, sql),
    )
    monkeypatch.setattr(candidates_retrieval, "custom_analysis_exists", lambda *_: True)

    result = CandidateRetrievalAgent().execute(
        _state(["revenue", "region"], target_db="db-a")
    )

    assert len(calls) == 4
    assert {database_name for _, _, database_name in calls} == {"db-a"}
    assert result["path_state"]["target_db"] == "db-a"
    assert len(result["path_state"]["retrieved_column_attributes"]) == 2


def test_full_evidence_adds_column_attribute_vector_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = "Eligible rate equals eligible count divided by total enrollment."
    calls: list[tuple[str, str, int, str | None]] = []

    def fake_search(
        _retriever: object,
        query: str,
        label: str,
        k: int,
        database_name: str | None = None,
    ) -> list[dict]:
        calls.append((query, label, k, database_name))
        if label == LABEL_COLUMN_ATTRIBUTE:
            score = 0.1 if query == evidence else 0.2
            return [_hit("eligible-rate", "db-a", score)]
        return []

    monkeypatch.setattr(candidates_retrieval, "_search_by_label", fake_search)
    monkeypatch.setattr(
        candidates_retrieval,
        "_llm_filter_both",
        lambda _llm, _question, custom, sql: (custom, sql),
    )
    monkeypatch.setattr(
        candidates_retrieval, "custom_analysis_exists", lambda *_: False
    )

    result = CandidateRetrievalAgent().execute(
        _state(["eligible rate"], target_db="db-a", evidence=evidence)
    )

    assert (evidence, LABEL_COLUMN_ATTRIBUTE, 3, "db-a") in calls
    hits = result["path_state"]["retrieved_column_attributes"]
    assert len(hits) == 1
    assert hits[0]["id"] == "eligible-rate"
    assert hits[0]["query_evidence"] == evidence
    assert hits[0]["query_entities"] == ["eligible rate"]
