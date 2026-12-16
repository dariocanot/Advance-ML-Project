from math import comb

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t, ttest_1samp, wilcoxon
from torch import nn

from src.corruptions import mixup_targets
from src.utils import SEED, BATCH_SIZE


def predict_logits(model: nn.Module, images: torch.Tensor, corruption=None,
                   batch_size: int = BATCH_SIZE, noise=None):
    """Return logits, optionally using a fixed noise tensor aligned with the images."""
    device = next(model.parameters()).device
    model.eval()
    outputs = []
    if noise is not None and (corruption is None or noise.shape != images.shape):
        raise ValueError('Noise must match images and requires a corruption function')
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            x = images[start:start + batch_size].to(device)
            if corruption is not None:
                if noise is None:
                    x = corruption(x)
                else:
                    x = corruption(x, noise[start:start + batch_size].to(device))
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


def soft_cross_entropy(probs: np.ndarray, targets: np.ndarray, eps: float = 1e-12):
    """Cross-entropy between soft targets and predicted probabilities."""
    return -(targets * np.log(np.clip(probs, eps, None))).sum(axis=1)


def pair_mass(probs: np.ndarray, labels_a: np.ndarray, labels_b: np.ndarray):
    """Probability assigned to the two classes present in a mixture."""
    rows = np.arange(len(labels_a))
    return probs[rows, labels_a] + probs[rows, labels_b]


def predicted_share(probs: np.ndarray, labels_a: np.ndarray, labels_b: np.ndarray):
    """Share of the first class within the probability of the two mixed classes."""
    rows = np.arange(len(labels_a))
    return probs[rows, labels_a] / pair_mass(probs, labels_a, labels_b)


def both_in_top2(probs: np.ndarray, labels_a: np.ndarray, labels_b: np.ndarray):
    """Whether the two mixed classes are the two most probable classes."""
    top2 = np.sort(np.argsort(probs, axis=1)[:, -2:], axis=1)
    pair = np.sort(np.stack([labels_a, labels_b], axis=1), axis=1)
    return (top2 == pair).all(axis=1)



def mixup_metric_values(probs: np.ndarray, labels_a: np.ndarray, labels_b: np.ndarray, lam: float,
                        teacher_probs: np.ndarray = None):
    """Per-mixture MixUp metrics of one model at one mixing weight."""
    targets = mixup_targets(labels_a, labels_b, lam, probs.shape[1])
    share = predicted_share(probs, labels_a, labels_b)
    values = {'brier': brier_score(probs, targets), 'soft_ce': soft_cross_entropy(probs, targets),
              'pair_mass': pair_mass(probs, labels_a, labels_b),
              'share': share, 'share_error': np.abs(share - lam),
              'both_top2': both_in_top2(probs, labels_a, labels_b).astype(float)}
    if lam > 0.5:
        values['dominant_acc'] = (probs.argmax(1) == labels_a).astype(float)
    if teacher_probs is not None:
        values['teacher_kl'] = kl_divergence(teacher_probs, probs)
    return values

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


### temperature scaling:

def fit_temperature(logits: np.ndarray, labels: np.ndarray, bounds: tuple = (0.05, 20.)):
    """Single temperature minimizing the negative log-likelihood of the given logits."""
    def objective(log_t):
        return nll(softmax(logits / np.exp(log_t)), labels).mean()
    result = minimize_scalar(objective, bounds=np.log(bounds), method='bounded',
                             options={'xatol': 1e-6})
    return float(np.exp(result.x))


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


def wilcoxon_test(values_a: np.ndarray, values_b: np.ndarray):
    """Two-sided Wilcoxon signed-rank test on paired per-sample values."""
    result = wilcoxon(values_b, values_a, alternative='two-sided')
    return float(result.statistic), float(result.pvalue)


def mean_confidence(probs: np.ndarray):
    """Mean maximum predicted class probability."""
    return probs.max(axis=1).mean()


def holm(p_values):
    """Holm step-down adjusted p-values for a family of tests."""
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(1., running)
    return adjusted


def seed_summary(differences: np.ndarray, level: float = 0.95):
    """Mean, spread, t-interval and one-sample t-test of per-seed paired differences."""
    differences = np.asarray(differences, dtype=float)
    k = len(differences)
    mean, sd = differences.mean(), differences.std(ddof=1)
    half = student_t.ppf((1 + level) / 2, k - 1) * sd / np.sqrt(k)
    return {'mean': mean, 'sd': sd, 'ci_low': mean - half, 'ci_high': mean + half,
            't_p': float(ttest_1samp(differences, 0.).pvalue),
            'n_positive': int((differences > 0).sum()), 'n_seeds': k}
