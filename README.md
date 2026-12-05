# skipgram-word2vec

Skip-gram with negative sampling, written with NumPy only. Trains word vectors on a synthetic corpus that has topic structure, so the quality of the embeddings can be checked without downloading anything.

## What is here

- `word2vec/corpus.py` - the synthetic corpus: four topics of eight words each, sentences drawn from a single topic.
- `word2vec/model.py` - `build_vocab`, `make_pairs` (window pairs), and `SkipGram` with the negative-sampling update, plus cosine neighbours.
- `tests/test_model.py` - vocab, window pairs, loss decreases, unit-norm vectors, nearest neighbour shares topic.
- `demo.py` - trains 8 epochs and prints neighbours, topic purity and the cosine separation.

## Run it

```
pip install numpy pytest
python3 -m pytest -q
python3 demo.py
```

## Real output (`python3 demo.py`, this machine)

```
corpus: 1200 sentences, 32 unique words, 26400 training pairs
training: dim=16, negatives=5, lr=0.05, 26400 pairs per epoch
  epoch  1  loss 0.3126
  epoch  2  loss 0.2701
  epoch  3  loss 0.2734
  epoch  4  loss 0.2732
  epoch  5  loss 0.2755
  epoch  6  loss 0.2748
  epoch  7  loss 0.2770
  epoch  8  loss 0.2772

nearest neighbours (cosine):
  stock    -> market 0.98, trader 0.98, dividend 0.98, equity 0.97
  rain     -> breeze 0.99, humidity 0.99, storm 0.99, fog 0.98
  garlic   -> flour 0.98, bake 0.98, yeast 0.98, simmer 0.97
  referee  -> goal 0.98, coach 0.98, striker 0.98, tackle 0.97

1-NN shares topic for 32/32 words = 1.000
mean cosine, same topic: 0.969 (n=112)
mean cosine, cross topic: 0.884 (n=384)
loss: 0.313 -> 0.277
after centring - same topic: 0.677, cross topic: -0.238
after centring - 1-NN shares topic for 32/32 words

words outside the topic lists: []
```

Tests: `6 passed in 1.28s`

## What the numbers say

- After 8 epochs every word's nearest neighbour is from the same topic (32/32). Neighbours are sensible: `stock -> market, trader, dividend, equity`, `garlic -> flour, bake, yeast, simmer`.
- Raw cosine similarities look flattering in absolute terms: cross-topic pairs also sit at 0.884. That is the well-known common-direction ("frequency") component that dominates low-dimensional embeddings with a small vocabulary, not evidence of topic confusion. Subtracting the mean vector makes the structure visible: same topic 0.677, cross topic -0.238.
- The loss falls from 0.313 to 0.270 by epoch 2 and then flat-lines around 0.277. With four disjoint topics the prediction task saturates almost immediately; more epochs do not help and slightly increase the loss through noise in the sampled negatives.

## Limits

- The corpus is synthetic and the vocabulary is 32 words, so nothing here says anything about real-world embedding quality. There is no analogy evaluation, no subsampling, no learning-rate decay, no negative-sampling distribution by frequency.
- One vector per word: no sense disambiguation, no subword information.
