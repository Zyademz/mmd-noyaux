"""Tests à deux échantillons : H0 : P = Q contre H1 : P != Q.

Toutes les statistiques à noyau s'écrivent T = w' K w, où K est la matrice de
Gram de l'échantillon regroupé Z = (X, Y), et w vaut 1/n sur X et -1/m sur Y.
Permuter les données revient à permuter w : K n'est calculée qu'une fois.
"""

import numpy as np
from scipy import stats

from .kernels import (
    fourier_features,
    gaussian_gram,
    median_bandwidth,
    sample_frequencies,
    squared_distances,
)


def mmd2(X, Y, sigma):
    """MMD^2 entre les deux lois empiriques."""
    return float(gaussian_gram(X, X, sigma).mean() + gaussian_gram(Y, Y, sigma).mean()
                 - 2 * gaussian_gram(X, Y, sigma).mean())


def permutation_weights(n, m, B, rng):
    """Matrice (B + 1) x (n + m) : la ligne 0 est w, les autres des permutations de w."""
    w = np.concatenate([np.full(n, 1 / n), np.full(m, -1 / m)])
    return np.vstack([w, rng.permuted(np.tile(w, (B, 1)), axis=1)])


def permutation_pvalue(T):
    """T[0] est la statistique observée, T[1:] les statistiques permutées."""
    # Tolérance : deux permutations équivalentes peuvent différer d'un arrondi.
    return float(np.mean(T >= T[0] - 1e-12 * max(1.0, abs(T[0]))))


def _quadratic_forms(W, K):
    return np.einsum("ij,ij->i", W @ K, W)


def mmd_test(X, Y, sigma=None, B=200, rng=None):
    """p-valeur du test MMD par permutations (sigma : médiane par défaut)."""
    rng = np.random.default_rng(rng)
    Z = np.vstack([X, Y])
    sigma = median_bandwidth(Z) if sigma is None else sigma
    W = permutation_weights(len(X), len(Y), B, rng)
    return permutation_pvalue(_quadratic_forms(W, gaussian_gram(Z, Z, sigma)))


def combined_test(X, Y, multipliers=2.0 ** np.arange(-5, 3), B=200, rng=None):
    """Test combiné : maximum, sur plusieurs largeurs, des statistiques normalisées.

    Largeurs et normalisations ne dépendent que de l'échantillon regroupé, donc
    pas de l'étiquetage X / Y : le niveau reste exact.
    """
    rng = np.random.default_rng(rng)
    n, m = len(X), len(Y)
    N = n + m
    Z = np.vstack([X, Y])
    sq = squared_distances(Z, Z)
    median = median_bandwidth(Z, sq)
    W = permutation_weights(n, m, B, rng)
    best = np.full(B + 1, -np.inf)
    for c in multipliers:
        K = np.exp(-sq / (2 * (c * median) ** 2))
        K = K - K.mean(0) - K.mean(1)[:, None] + K.mean()
        scale = (1 / n + 1 / m) / (N - 1)
        # Moyenne exacte sous permutation, et ordre de grandeur de l'écart-type.
        z = (_quadratic_forms(W, K) - scale * np.trace(K)) / (scale * np.linalg.norm(K))
        best = np.maximum(best, z)
    return permutation_pvalue(best)


def rff_test(X, Y, M, sigma=None, B=200, rng=None):
    """Test MMD approché par M fréquences aléatoires, en O((n + m) M (d + B))."""
    rng = np.random.default_rng(rng)
    Z = np.vstack([X, Y])
    if sigma is None:
        # Médiane sur 500 points au plus, tirés dans l'échantillon regroupé.
        sub = Z if len(Z) <= 500 else Z[rng.choice(len(Z), 500, replace=False)]
        sigma = median_bandwidth(sub)
    Phi = fourier_features(Z, sample_frequencies(M, Z.shape[1], sigma, rng))
    W = permutation_weights(len(X), len(Y), B, rng)
    return permutation_pvalue(((W @ Phi) ** 2).sum(1))


def hotelling_test(X, Y):
    """T^2 de Hotelling : compare les moyennes (exact pour des lois gaussiennes)."""
    n, m, d = len(X), len(Y), X.shape[1]
    diff = X.mean(0) - Y.mean(0)
    S = ((n - 1) * np.cov(X.T) + (m - 1) * np.cov(Y.T)) / (n + m - 2)
    t2 = n * m / (n + m) * diff @ np.linalg.solve(np.atleast_2d(S), diff)
    return float(stats.f.sf(t2 * (n + m - d - 1) / (d * (n + m - 2)), d, n + m - d - 1))


def ks_test(X, Y):
    """Kolmogorov-Smirnov sur chaque coordonnée, avec correction de Bonferroni."""
    p = min(stats.ks_2samp(X[:, j], Y[:, j], method="asymp").pvalue for j in range(X.shape[1]))
    return float(min(1.0, p * X.shape[1]))
