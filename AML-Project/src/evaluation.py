from math import comb

import numpy as np
import torch
from torch import nn

from src.utils import SEED, BATCH_SIZE


def predict_logits(model: nn.Module, images: torch.Tensor, corruption=None,
                   batch_size: int = BATCH_SIZE):
    """Return the logits of a model for a tensor of images, optionally corrupted batch by batch."""
    device = next(model.parameters()).device
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            x = images[start:start + batch_size].to(device)
            if corruption is not None:
                x = corruption(x)
            outputs.append(model(x).float().cpu())
    return torch.cat(outputs).numpy()


def softmax(logits: np.ndarray):
    """Ordinary softmax (temperature 1) over the class dimension."""
    z = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(z)
    return exp / exp.sum(axis=-1, keepdims=True)


### per-sample metrics, averaged by the caller:

def correct(probs: np.ndarray, labels: np.ndarray):
    """Whether the top-1 prediction matches the label."""
    return probs.argmax(axis=1) == labels


def nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12):
    """Negative log-likelihood of the true class."""
    return -np.log(np.clip(probs[np.arange(len(labels)), labels], eps, None))


def brier_score(probs: np.ndarray, targets: np.ndarray):
    """Sum of squared differences between predicted and target probabilities over all classes."""
    if targets.ndim == 1:
        targets = np.eye(probs.shape[1])[targets]
    return ((probs - targets) ** 2).sum(axis=1)


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12):
    """KL(p || q) between two categorical distributions."""
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return (p * (np.log(p) - np.log(q))).sum(axis=1)


### set-level metrics:

def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, num_bins: int = 15):
    """Gap between confidence and accuracy, weighted over equal-width confidence bins."""
    confidence = probs.max(axis=1)
    hits = (probs.argmax(axis=1) == labels).astype(float)
    bins = np.minimum((confidence * num_bins).astype(int), num_bins - 1)
    counts = np.bincount(bins, minlength=num_bins)
    conf_sums = np.bincount(bins, weights=confidence, minlength=num_bins)
    hit_sums = np.bincount(bins, weights=hits, minlength=num_bins)
    return np.abs(conf_sums - hit_sums).sum() / len(labels)


def same_mistake_rate(student_probs: np.ndarray, teacher_probs: np.ndarray, labels: np.ndarray):
    """Fraction of teacher errors where the student predicts the same wrong class."""
    teacher_pred = teacher_probs.argmax(axis=1)
    teacher_wrong = teacher_pred != labels
    if not teacher_wrong.any():
        return np.nan
    same = student_probs.argmax(axis=1) == teacher_pred
    return (same & teacher_wrong).sum() / teacher_wrong.sum()


def error_consistency(correct_a: np.ndarray, correct_b: np.ndarray):
    """Cohen's kappa between two error patterns, corrected for chance overlap (Geirhos et al., 2020)."""
    acc_a, acc_b = correct_a.mean(), correct_b.mean()
    observed = (correct_a == correct_b).mean()
    expected = acc_a * acc_b + (1 - acc_a) * (1 - acc_b)
    if expected == 1:
        return np.nan
    return (observed - expected) / (1 - expected)


### statistics:

def bootstrap_ci(statistic, num_samples: int, num_resamples: int = 2000,
                 seed: int = SEED, level: float = 0.95):
    """Estimate and percentile interval of statistic(indices) over bootstrap resamples."""
    rng = np.random.default_rng(seed)
    estimates = np.array([statistic(rng.integers(0, num_samples, num_samples))
                          for _ in range(num_resamples)])
    low, high = np.nanquantile(estimates, [(1 - level) / 2, (1 + level) / 2])
    return statistic(np.arange(num_samples)), low, high


def paired_bootstrap(statistic_a, statistic_b, num_samples: int, num_resamples: int = 2000,
                     seed: int = SEED, level: float = 0.95):
    """Difference statistic_b - statistic_a with both computed on the same resampled images."""
    return bootstrap_ci(lambda idx: statistic_b(idx) - statistic_a(idx),
                        num_samples, num_resamples, seed, level)


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray):
    """Exact two-sided McNemar test on the images where exactly one model is correct."""
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1))
    return only_a, only_b, min(1., 2 * tail / 2**n)
