"""Noyau gaussien et features de Fourier aléatoires."""

import numpy as np


def squared_distances(X, Z):
    sq = (X**2).sum(1)[:, None] + (Z**2).sum(1)[None, :] - 2 * X @ Z.T
    return np.maximum(sq, 0.0)


def gaussian_gram(X, Z, sigma):
    """k(x, z) = exp(-||x - z||^2 / (2 sigma^2)), pour toutes les paires."""
    return np.exp(-squared_distances(X, Z) / (2 * sigma**2))


def median_bandwidth(Z, sq=None):
    """Heuristique de la médiane : sigma = médiane des distances entre points."""
    sq = squared_distances(Z, Z) if sq is None else sq
    return float(np.sqrt(np.median(sq[np.triu_indices(len(sq), 1)])))


def sample_frequencies(M, d, sigma, rng):
    """M fréquences tirées selon la mesure spectrale du noyau gaussien."""
    return rng.normal(size=(M, d)) / sigma


def fourier_features(X, W):
    """phi(x) dans R^{2M}, avec E[phi(x).phi(z)] = k(x, z)."""
    P = X @ W.T
    return np.hstack([np.cos(P), np.sin(P)]) / np.sqrt(len(W))
