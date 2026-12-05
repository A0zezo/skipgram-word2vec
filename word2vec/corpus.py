"""A tiny synthetic corpus with topic structure, so embeddings can be checked."""
import numpy as np

TOPICS = {
    "finance": ["stock", "bond", "dividend", "equity", "trader", "market", "yield", "hedge"],
    "weather": ["rain", "storm", "cloud", "sunny", "humidity", "breeze", "frost", "fog"],
    "cooking": ["onion", "garlic", "simmer", "bake", "flour", "yeast", "spice", "oven"],
    "sports": ["goal", "referee", "striker", "tackle", "match", "penalty", "coach", "dribble"],
}


def make_corpus(n_sentences: int = 800, length: int = 7, seed: int = 0):
    """Each sentence is drawn from exactly one topic. Returns list of token lists."""
    rng = np.random.default_rng(seed)
    names = list(TOPICS)
    corpus = []
    for _ in range(n_sentences):
        topic = names[rng.integers(0, len(names))]
        words = TOPICS[topic]
        corpus.append([words[rng.integers(0, len(words))] for _ in range(length)])
    return corpus


def topic_of(word: str):
    for name, words in TOPICS.items():
        if word in words:
            return name
    return None
