import numpy as np
import pytest

from word2vec.corpus import make_corpus, topic_of
from word2vec.model import SkipGram, build_vocab, make_pairs


@pytest.fixture(scope="module")
def trained():
    corpus = make_corpus(n_sentences=400, seed=3)
    word2id, words, counts = build_vocab(corpus)
    pairs = make_pairs(corpus, word2id, window=2)
    model = SkipGram(len(words), dim=16, negatives=5, lr=0.05, seed=0)
    model.fit(pairs, len(words), epochs=6)
    return model, words, word2id, pairs


def test_vocab_and_counts():
    corpus = [["a", "b", "a"], ["b", "c"]]
    word2id, words, counts = build_vocab(corpus)
    assert words == ["a", "b", "c"]
    assert counts["a"] == 2
    assert word2id["c"] == 2


def test_pairs_respect_window():
    corpus = [["a", "b", "c", "d"]]
    word2id, _, _ = build_vocab(corpus)
    pairs = make_pairs(corpus, word2id, window=1)
    assert (0, 1) in pairs and (1, 0) in pairs and (1, 2) in pairs
    assert (0, 2) not in pairs
    assert all(c != x for c, x in pairs)


def test_loss_decreases(trained):
    model, *_ = trained
    assert model.losses[-1] < model.losses[0]


def test_embeddings_are_normalised_and_finite(trained):
    model, *_ = trained
    U = model.unit()
    assert np.all(np.isfinite(U))
    assert np.allclose(np.linalg.norm(U, axis=1), 1.0, atol=1e-6)


def test_nearest_neighbour_shares_topic(trained):
    model, words, word2id, _ = trained
    good = 0
    for word, idx in word2id.items():
        nbrs = model.nearest(idx, words, k=1)
        good += topic_of(nbrs[0][0]) == topic_of(word)
    assert good / len(words) >= 0.8


def test_similarity_symmetric(trained):
    model, words, word2id, _ = trained
    a, b = word2id["stock"], word2id["rain"]
    assert abs(model.similarity(a, b) - model.similarity(b, a)) < 1e-9
