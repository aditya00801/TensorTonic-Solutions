import numpy as np

def recalibrate_after_downsampling(p: list, negative_keep_rate: float) -> np.ndarray:
    """
    Returns the corrected probabilities for a model trained after keeping only a fraction of the negatives.
    """
    scores = np.array(p, dtype=float)  # always a new 1-D float array

    if negative_keep_rate == 1:
        return scores

    weighted = negative_keep_rate * scores
    return weighted / (weighted + (1.0 - scores))