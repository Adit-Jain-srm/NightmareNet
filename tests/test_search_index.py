"""Unit tests for the in-memory behavior of :class:`SearchIndex`."""

import numpy as np
import pytest

from nightmarenet_server.search.index import SearchIndex


@pytest.fixture
def index(monkeypatch, tmp_path):
    """Return a small NumPy-backed index without exercising persistence."""
    monkeypatch.setattr(SearchIndex, "persist", lambda self: None)
    return SearchIndex(backend="numpy", path=str(tmp_path), dimension=3)


def test_empty_search_returns_no_hits(index):
    assert index.search(np.array([1.0, 0.0, 0.0], dtype=np.float32)) == []


def test_search_ranks_vectors_by_similarity(index):
    index.add("near", np.array([1.0, 0.0, 0.0]), {"label": "near"})
    index.add("far", np.array([0.0, 1.0, 0.0]), {"label": "far"})

    hits = index.search(np.array([1.0, 0.0, 0.0]), top_k=2)

    assert [hit.run_id for hit in hits] == ["near", "far"]
    assert hits[0].metadata == {"label": "near"}


def test_add_rejects_wrong_embedding_dimension(index):
    with pytest.raises(ValueError, match=r"expected embedding shape \(3,\)"):
        index.add("invalid", np.array([1.0, 0.0]), {})


def test_duplicate_id_replaces_vector_and_metadata(index):
    index.add("run-1", np.array([1.0, 0.0, 0.0]), {"version": 1})
    index.add("run-2", np.array([0.0, 1.0, 0.0]), {"version": 1})

    index.add("run-1", np.array([0.0, 1.0, 0.0]), {"version": 2})
    hits = index.search(np.array([0.0, 1.0, 0.0]), top_k=3)

    assert [hit.run_id for hit in hits].count("run-1") == 1
    assert len(hits) == 2
    assert hits[0].run_id == "run-1"
    assert hits[0].metadata == {"version": 2}


def test_delete_removes_vector_and_metadata(index):
    index.add("run-1", np.array([1.0, 0.0, 0.0]), {"status": "done"})
    index.delete("run-1")

    assert index.search(np.array([1.0, 0.0, 0.0])) == []


def test_search_top_k_limits_results(index):
    for run_id, vector in (
        ("run-1", [1.0, 0.0, 0.0]),
        ("run-2", [0.0, 1.0, 0.0]),
        ("run-3", [0.0, 0.0, 1.0]),
    ):
        index.add(run_id, np.array(vector), {})

    assert len(index.search(np.array([1.0, 0.0, 0.0]), top_k=2)) == 2
