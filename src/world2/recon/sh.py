"""Rotate real 3DGS spherical harmonics when changing coordinates, once per splat set."""

from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import lpmv


def _band(directions: np.ndarray, degree: int) -> np.ndarray:
    """One real orthonormal band in gsplat order m=-l..l. lpmv includes the Condon-Shortley sign."""
    x, y, z = directions.T
    azimuth = np.arctan2(y, x)
    values = np.empty((len(z), 2 * degree + 1))
    for m in range(degree + 1):
        norm = (2 * degree + 1) * math.factorial(degree - m) / (4 * math.pi * math.factorial(degree + m))
        amplitude = math.sqrt(norm * (2 if m else 1)) * lpmv(m, degree, z.clip(-1, 1))
        values[:, degree + m] = amplitude * np.cos(m * azimuth)
        if m:
            values[:, degree - m] = amplitude * np.sin(m * azimuth)
    return values


def rotate_sh_bands(coefficients: torch.Tensor, rotation: np.ndarray) -> torch.Tensor:
    """Return coefficients for d_new = R d_old. Input omits DC and has shape (N, (L+1)^2-1, 3)."""
    count = coefficients.shape[1]
    degree = math.isqrt(count + 1) - 1
    if (degree + 1) ** 2 != count + 1:
        raise ValueError("SH coefficients must contain complete bands")
    if count == 0 or np.array_equal(rotation, np.eye(3)):
        return coefficients

    # Integrate Y(d) Y(R^T d)^T on the sphere. Products reach azimuth frequency 2L. After
    # azimuth integration they are polynomials in z of degree <= 2L, exact on L+1 Gauss nodes.
    z, w = np.polynomial.legendre.leggauss(degree + 1)
    n_phi = 2 * degree + 1
    phi = np.tile(np.arange(n_phi) * (2 * math.pi / n_phi), len(z))
    z = np.repeat(z, n_phi)
    radial = np.sqrt(1 - z * z)
    directions = np.column_stack((radial * np.cos(phi), radial * np.sin(phi), z))
    weights = np.repeat(w * (2 * math.pi / n_phi), n_phi)
    original = directions @ rotation  # row vectors
    matrix = np.zeros((count, count))
    for band in range(1, degree + 1):
        block = slice(band**2 - 1, (band + 1) ** 2 - 1)
        matrix[block, block] = (_band(directions, band).T * weights) @ _band(original, band)
    change = torch.as_tensor(matrix, device=coefficients.device, dtype=coefficients.dtype)
    return change @ coefficients
