import numpy as np

from word2vec.corpus import TOPICS, make_corpus, topic_of
from word2vec.model import SkipGram, build_vocab, make_pairs

corpus = make_corpus(n_sentences=1200, length=7, seed=11)
word2id, words, counts = build_vocab(corpus)
pairs = make_pairs(corpus, word2id, window=2)
print(f"corpus: {len(corpus)} sentences, {len(words)} unique words, {len(pairs)} training pairs")

model = SkipGram(len(words), dim=16, negatives=5, lr=0.05, seed=0)
print(f"training: dim=16, negatives=5, lr=0.05, {len(pairs)} pairs per epoch")
model.fit(pairs, len(words), epochs=8, verbose=True)

print("\nnearest neighbours (cosine):")
for probe in ("stock", "rain", "garlic", "referee"):
    idx = word2id[probe]
    nbrs = model.nearest(idx, words, k=4)
    txt = ", ".join(f"{w} {s:.2f}" for w, s in nbrs)
    print(f"  {probe:<8} -> {txt}")

good = sum(topic_of(model.nearest(i, words, k=1)[0][0]) == topic_of(w) for w, i in word2id.items())
print(f"\n1-NN shares topic for {good}/{len(words)} words = {good / len(words):.3f}")

U = model.unit()
same, diff = [], []
for i, a in enumerate(words):
    for j in range(i + 1, len(words)):
        s = float(U[i] @ U[j])
        (same if topic_of(a) == topic_of(words[j]) else diff).append(s)
print(f"mean cosine, same topic: {np.mean(same):.3f} (n={len(same)})")
print(f"mean cosine, cross topic: {np.mean(diff):.3f} (n={len(diff)})")
print(f"loss: {model.losses[0]:.3f} -> {model.losses[-1]:.3f}")

# every vector shares a large common component (the "frequency" direction).
# Centring removes it and the topic structure becomes much clearer.
Uc = U - U.mean(axis=0, keepdims=True)
Uc = Uc / np.clip(np.linalg.norm(Uc, axis=1, keepdims=True), 1e-12, None)
same_c, diff_c = [], []
for i, a in enumerate(words):
    for j in range(i + 1, len(words)):
        s = float(Uc[i] @ Uc[j])
        (same_c if topic_of(a) == topic_of(words[j]) else diff_c).append(s)
print(f"after centring - same topic: {np.mean(same_c):.3f}, cross topic: {np.mean(diff_c):.3f}")
good_c = 0
for w, i in word2id.items():
    sims = Uc @ Uc[i]
    order = [j for j in np.argsort(-sims) if j != i]
    good_c += topic_of(words[order[0]]) == topic_of(w)
print(f"after centring - 1-NN shares topic for {good_c}/{len(words)} words")

# what the model does NOT learn: nothing about syntax or senses, one word one vector
amb = [w for w in words if w not in {x for ws in TOPICS.values() for x in ws}]
print(f"\nwords outside the topic lists: {amb}")
