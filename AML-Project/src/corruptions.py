import math

import numpy as np
import torch
from torchvision.transforms import functional as TF

from src.utils import MEAN, STD


# blur strengths in pixels, fixed before evaluation (0 is the clean image):
BLUR_SIGMAS = (0., 0.5, 1., 1.5, 2., 3.)
NOISE_SIGMAS = (0., 0.025, 0.05, 0.10, 0.15, 0.20)
CONTRAST_FACTORS = (1., 0.8, 0.6, 0.4, 0.2, 0.1)

CORRUPTION_LEVELS = {'gaussian_blur': BLUR_SIGMAS,
                     'gaussian_noise': NOISE_SIGMAS,
                     'contrast_reduction': CONTRAST_FACTORS}


def blur_kernel_size(sigma: float):
    """Odd kernel size covering three standard deviations on each side."""
    return 2 * math.ceil(3 * sigma) + 1


def gaussian_blur(x: torch.Tensor, sigma: float):
    """Blur each channel of a batch of images with a Gaussian kernel and reflect padding."""
    if sigma == 0:
        return x
    size = blur_kernel_size(sigma)
    return TF.gaussian_blur(x, kernel_size=[size, size], sigma=[sigma, sigma])


def gaussian_noise(x: torch.Tensor, sigma: float, noise: torch.Tensor):
    """Add scaled standard Gaussian noise to RGB pixels in [0, 1]."""
    if sigma == 0:
        return x
    if noise is None or noise.shape != x.shape:
        raise ValueError('Noise must have the same shape as the image batch')
    return torch.clamp(x + sigma * noise, 0., 1.)


def reduce_contrast(x: torch.Tensor, factor: float):
    """Reduce RGB contrast about the per-image grayscale mean."""
    if factor == 1:
        return x
    return TF.adjust_contrast(x, factor)


def corrupt_pixels(x: torch.Tensor, corruption: str, strength: float, noise=None):
    """Apply a corruption to RGB pixels in [0, 1]."""
    if corruption == 'clean':
        return x
    if corruption == 'gaussian_blur':
        return gaussian_blur(x, strength)
    if corruption == 'gaussian_noise':
        return gaussian_noise(x, strength, noise)
    if corruption == 'contrast_reduction':
        return reduce_contrast(x, strength)
    raise ValueError(f'Unknown corruption: {corruption}')


def corrupt_normalized(x: torch.Tensor, corruption: str, strength: float, noise=None):
    """Corrupt normalized inputs, using pixel space for noise and contrast."""
    if corruption == 'clean':
        return x
    if corruption == 'gaussian_blur':
        return gaussian_blur(x, strength)
    if (corruption == 'gaussian_noise' and strength == 0 or
            corruption == 'contrast_reduction' and strength == 1):
        return x
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    pixels = (x * std + mean).clamp(0., 1.)
    return (corrupt_pixels(pixels, corruption, strength, noise) - mean) / std


# mixing weights of the first image, fixed before evaluation (1 is the clean image):
MIXUP_LAMBDAS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.)


def mixup_pairs(labels: np.ndarray, rng: np.random.Generator):
    """Pair every image once as the first image with a random partner from a different class."""
    labels = np.asarray(labels)
    idx_a = np.arange(len(labels))
    idx_b = np.empty_like(idx_a)
    for c in np.unique(labels):
        members = idx_a[labels == c]
        others = idx_a[labels != c]
        idx_b[members] = rng.choice(others, size=len(members))
    return idx_a, idx_b


def mixup(x_a: torch.Tensor, x_b: torch.Tensor, lam: float):
    """Pixel-wise blend lam * x_a + (1 - lam) * x_b."""
    return lam * x_a + (1 - lam) * x_b


def mixup_targets(labels_a: np.ndarray, labels_b: np.ndarray, lam: float, num_classes: int):
    """Soft targets with weight lam on the first class and 1 - lam on the second."""
    targets = np.zeros((len(labels_a), num_classes))
    rows = np.arange(len(labels_a))
    targets[rows, labels_a] += lam
    targets[rows, labels_b] += 1 - lam
    return targets
