"""Estimation robuste d'une moyenne en minimisant la MMD.

Modèle : P_theta = N(theta, I_d). Avec le noyau gaussien,
    MMD^2(P_theta, P_n) = cste - 2 c/n sum_i exp(-||X_i - theta||^2 / (2 h^2)),
où h^2 = sigma^2 + 1 et c = (sigma^2 / h^2)^{d/2}.
"""

import numpy as np


def gaussian_location_mmd(delta, d, sigma):
    """MMD entre N(0, I_d) et N(theta, I_d), avec ||theta|| = delta."""
    c = (sigma**2 / (sigma**2 + 2)) ** (d / 2)
    return np.sqrt(2 * c * -np.expm1(-np.asarray(delta) ** 2 / (2 * (sigma**2 + 2))))


def coordinate_median(X):
    return np.median(X, axis=0)


def _score(X, theta, h2):
    return np.exp(-((X - theta) ** 2).sum(1) / (2 * h2)).mean()


def mmd_location(X, sigma=None, n_starts=10, max_iter=500, tol=1e-9, rng=None):
    """Minimise la MMD en theta par point fixe (moyennes repondérées).

    Le problème n'est pas convexe : on part de la médiane et de quelques points
    de l'échantillon, et on garde le meilleur résultat.
    """
    n, d = X.shape
    h2 = (d if sigma is None else sigma**2) + 1.0
    rng = np.random.default_rng(rng)
    starts = [coordinate_median(X), *X[rng.choice(n, min(n_starts, n), replace=False)]]
    best, best_score = None, -np.inf
    for theta in starts:
        for _ in range(max_iter):
            logw = -((X - theta) ** 2).sum(1) / (2 * h2)
            w = np.exp(logw - logw.max())
            new = w @ X / w.sum()
            done = np.linalg.norm(new - theta) < tol
            theta = new
            if done:
                break
        score = _score(X, theta, h2)
        if score > best_score:
            best, best_score = theta, score
    return best
