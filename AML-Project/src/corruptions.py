import math

import torch
from torchvision.transforms import functional as TF


# blur strengths in pixels, fixed before evaluation (0 is the clean image):
BLUR_SIGMAS = (0., 0.5, 1., 1.5, 2., 3.)


def blur_kernel_size(sigma: float):
    """Odd kernel size covering three standard deviations on each side."""
    return 2 * math.ceil(3 * sigma) + 1


def gaussian_blur(x: torch.Tensor, sigma: float):
    """Blur each channel of a batch of images with a Gaussian kernel and reflect padding."""
    if sigma == 0:
        return x
    size = blur_kernel_size(sigma)
    return TF.gaussian_blur(x, kernel_size=[size, size], sigma=[sigma, sigma])
