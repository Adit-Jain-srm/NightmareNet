"""Offline tests for batch experiment embeddings."""

import numpy as np

from nightmarenet_server.search.embedder import ExperimentEmbedder


class RecordingEncoder:
    """Encoder fixture that records batches and maps tokens to vectors."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            vector = np.zeros(384, dtype=np.float32)
            vector[sum(text.encode("utf-8")) % vector.size] = 1.0
            vectors.append(vector)
        return np.asarray(vectors)


def test_embed_texts_passes_whole_batch_once_and_preserves_order() -> None:
    encoder = RecordingEncoder()
    embedder = ExperimentEmbedder(model=encoder)
    texts = ["alpha", "beta", "alpha"]

    vectors = embedder.embed_texts(texts)

    assert encoder.calls == [texts]
    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    assert np.array_equal(vectors[0], vectors[2])
    assert not np.array_equal(vectors[0], vectors[1])


def test_embed_texts_matches_single_item_encoding() -> None:
    batched_encoder = RecordingEncoder()
    single_encoder = RecordingEncoder()
    texts = ["first", "second", "first"]

    batch = ExperimentEmbedder(model=batched_encoder).embed_texts(texts)
    singles = np.stack(
        [ExperimentEmbedder(model=single_encoder).embed_text(text) for text in texts]
    )

    assert np.array_equal(batch, singles)
    assert batched_encoder.calls == [texts]
    assert single_encoder.calls == [[text] for text in texts]


def test_embed_texts_empty_batch_has_expected_shape_without_loading_model() -> None:
    encoder = RecordingEncoder()
    embedder = ExperimentEmbedder(model=encoder)

    vectors = embedder.embed_texts([])

    assert vectors.shape == (0, 384)
    assert vectors.dtype == np.float32
    assert encoder.calls == []


def test_embed_texts_hash_fallback_is_deterministic_and_ordered() -> None:
    embedder = ExperimentEmbedder(model=False)
    texts = ["alpha", "beta", "alpha"]

    vectors = embedder.embed_texts(texts)
    expected = np.stack([embedder.embed_text(text) for text in texts])

    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    assert np.array_equal(vectors, expected)
    assert np.array_equal(vectors[0], vectors[2])
    assert not np.array_equal(vectors[0], vectors[1])
