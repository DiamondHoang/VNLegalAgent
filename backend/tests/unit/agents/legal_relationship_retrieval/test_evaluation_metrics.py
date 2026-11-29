"""Distinguish depth-correct retrieval from deeper graph coverage."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def evaluation(monkeypatch):
    backend = Path(__file__).resolve().parents[4]
    monkeypatch.syspath_prepend(str(backend / "scripts" / "agents"))
    return importlib.import_module("test_legal_relationship_retrieval")


def test_exact_at_requested_depth_can_have_lower_deeper_coverage(evaluation):
    shallow_nodes = {"A": 0, "B": 1}
    shallow_edges = {("B", "A", "amends")}
    deep_nodes = {**shallow_nodes, "C": 2}
    deep_edges = shallow_edges | {("C", "B", "amends")}
    correct = evaluation.score_graph(shallow_nodes, shallow_edges, shallow_nodes, shallow_edges)
    coverage = evaluation.score_graph(shallow_nodes, shallow_edges, deep_nodes, deep_edges)
    assert correct["exact_match"] and correct["edge_recall"] == 1
    assert not coverage["exact_match"] and coverage["edge_recall"] == 0.5
    assert coverage["edge_precision"] == 1


def test_failed_empty_retrieval_is_not_a_perfect_match(evaluation):
    score = evaluation.score_graph({}, set(), {}, set(), failed=True)
    assert all(value == 0 for value in score.values())


def test_summary_has_only_five_metrics_and_nearest_rank_p95(evaluation):
    score = evaluation.score_graph({"A": 0}, set(), {"A": 0}, set())
    summary = evaluation.summarize(
        [{"latency_ms": i, "algorithm_accuracy": score} for i in range(1, 21)], "algorithm_accuracy"
    )
    assert set(summary) == {
        "edge_precision",
        "edge_recall",
        "edge_f1",
        "exact_match",
        "latency_ms_p95",
    }
    assert summary["latency_ms_p95"] == 19
