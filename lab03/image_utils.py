"""Reusable image feature extraction utilities for Lab 03."""

import numpy as np
from PIL import Image


def image_to_features(path, size=(64, 64)):
    """Load, resize, grayscale and flatten an image into a 1-D feature vector.

    Parameters
    ----------
    path : str
        Path to an image file.
    size : tuple[int, int]
        Target (width, height). Every image is forced to this size so that
        every returned vector has the SAME length -- which is what a model
        with a fixed input layer requires.

    Returns
    -------
    numpy.ndarray of shape (size[0] * size[1],), dtype uint8
    """
    img = Image.open(path).convert("RGB")
    img = img.resize(size)
    img = img.convert("L")
    return np.array(img).flatten()
