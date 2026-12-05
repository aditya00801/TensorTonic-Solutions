
import numpy as np

def bigram_probabilities(tokens: list) -> dict:
    """
    Returns a dictionary with vocab, counts, and probabilities.
    """
    vocab = sorted(set(tokens))
    V = len(vocab)

    index = {word: i for i, word in enumerate(vocab)}
    counts = np.zeros((V, V), dtype=int)

    for i in range(len(tokens) - 1):
        counts[index[tokens[i]], index[tokens[i + 1]]] += 1

    probabilities = (counts + 1) / (counts.sum(axis=1, keepdims=True) + V)

    return {
        "vocab": vocab,
        "counts": counts,
        "probabilities": probabilities
    }
