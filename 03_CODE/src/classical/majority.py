"""Trivial baseline: always predict the most frequent training class."""
import numpy as np


def majority_probs(y_train: np.ndarray, n_eval: int, n_classes: int = 6) -> np.ndarray:
    """Class-prior probabilities repeated for every evaluation sample."""
    prior = np.bincount(y_train, minlength=n_classes) / len(y_train)
    return np.tile(prior, (n_eval, 1))
