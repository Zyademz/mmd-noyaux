"""Vérifications numériques des énoncés du rapport."""

from itertools import permutations

import numpy as np
import pytest
from scipy.integrate import quad

from mmd import (
    combined_test,
    coordinate_median,
    fourier_features,
    gaussian_gram,
    gaussian_location_mmd,
    hotelling_test,
    ks_test,
    mmd2,
    mmd_location,
    mmd_test,
    permutation_pvalue,
    permutation_weights,
    rff_test,
    sample_frequencies,
)


def rng(seed=0):
    return np.random.default_rng(seed)


def test_quadratic_form_equals_mmd():
    r = rng()
    X, Y = r.normal(size=(30, 3)), r.normal(size=(20, 3)) + 0.5
    Z = np.vstack([X, Y])
    w = permutation_weights(30, 20, 0, r)[0]
    assert np.isclose(w @ gaussian_gram(Z, Z, 1.3) @ w, mmd2(X, Y, 1.3))


def test_spectral_formula():
    """Proposition 2 : MMD^2 = intégrale de |phi_P - phi_Q|^2 contre la mesure spectrale."""
    r = rng(1)
    X, Y, sigma = r.normal(size=(6, 1)), r.normal(size=(5, 1)) + 1, 0.8

    def integrand(w):
        gap = np.exp(1j * w * X).mean() - np.exp(1j * w * Y).mean()
        return abs(gap) ** 2 * sigma * np.exp(-(sigma * w) ** 2 / 2) / np.sqrt(2 * np.pi)

    assert np.isclose(quad(integrand, -15, 15, limit=500)[0], mmd2(X, Y, sigma))


def test_expected_error_of_empirical_embedding():
    """Proposition 3 : E ||mu_Pn - mu_P||^2 = (1 - E k(X, X')) / n <= 1/n, pour tout d."""
    n = 40
    for d in (1, 10, 100):
        sigma2 = float(d)
        r, values = rng(2), []
        for _ in range(1500):
            X = r.normal(size=(n, d))
            cross = (sigma2 / (sigma2 + 1)) ** (d / 2) * np.exp(
                -(X**2).sum(1) / (2 * (sigma2 + 1)))
            both = (sigma2 / (sigma2 + 2)) ** (d / 2)
            values.append(gaussian_gram(X, X, np.sqrt(sigma2)).mean() - 2 * cross.mean() + both)
        exact = (1 - (sigma2 / (sigma2 + 2)) ** (d / 2)) / n
        assert np.isclose(np.mean(values), exact, rtol=0.06) and exact <= 1 / n


def test_permutation_mean_formula():
    """Lemme 1 : moyenne sur TOUTES les permutations = (1/n + 1/m) tr(HKH) / (N - 1)."""
    r = rng(3)
    n, m = 3, 4
    N = n + m
    Z = r.normal(size=(N, 2))
    K = gaussian_gram(Z, Z, 1.0)
    w = permutation_weights(n, m, 0, r)[0]
    mean = np.mean([w[list(s)] @ K @ w[list(s)] for s in permutations(range(N))])
    H = np.eye(N) - 1 / N
    formula = (1 / n + 1 / m) * np.trace(H @ K @ H) / (N - 1)
    assert np.isclose(mean, formula) and formula <= 2 * (1 / n + 1 / m)


def test_pvalue_counts_ties():
    assert permutation_pvalue(np.array([1.0, 1.0, 0.0, 2.0])) == 0.75
    assert permutation_pvalue(np.array([3.0, 1.0, 0.0, 2.0])) == 0.25


@pytest.mark.parametrize("test", [
    lambda X, Y, s: mmd_test(X, Y, B=39, rng=s),
    lambda X, Y, s: combined_test(X, Y, B=39, rng=s),
    lambda X, Y, s: rff_test(X, Y, M=5, B=39, rng=s),
])
def test_level_is_exact(test):
    """Proposition 4, avec des lois à queues lourdes et des tailles différentes."""
    r, reps = rng(4), 1500
    rejects = np.mean([test(r.standard_cauchy((15, 2)), r.standard_cauchy((10, 2)), s) <= 0.05
                       for s in range(reps)])
    assert abs(rejects - 0.05) < 4 * np.sqrt(0.05 * 0.95 / reps)


def test_all_tests_detect_a_large_shift():
    r = rng(5)
    X, Y = r.normal(size=(100, 3)), r.normal(size=(100, 3)) + 1
    for p in (mmd_test(X, Y, rng=0), combined_test(X, Y, rng=0), rff_test(X, Y, 50, rng=0),
              hotelling_test(X, Y), ks_test(X, Y)):
        assert p < 0.01


def test_fourier_features_approximate_mmd():
    r = rng(6)
    X, Y = r.normal(size=(50, 4)), r.normal(size=(60, 4)) + 0.7
    W = sample_frequencies(100_000, 4, 1.5, r)
    gap = fourier_features(X, W).mean(0) - fourier_features(Y, W).mean(0)
    assert abs(gap @ gap - mmd2(X, Y, 1.5)) < 0.01


def test_closed_form_gaussian_mmd():
    r = rng(7)
    d, sigma, delta = 3, 1.7, 1.2
    X, Y = r.normal(size=(6000, d)), r.normal(size=(6000, d))
    Y[:, 0] += delta
    assert abs(np.sqrt(mmd2(X, Y, sigma)) - gaussian_location_mmd(delta, d, sigma)) < 0.02


def test_inversion_bound():
    """Corollaire 1 : ||theta|| <= sqrt(2 e log 2 (d + 2)) MMD si MMD <= e^{-1/2}, sigma^2 = d."""
    for d in (1, 2, 10, 100):
        delta = np.linspace(1e-3, 60, 40_000)
        D = gaussian_location_mmd(delta, d, np.sqrt(d))
        ok = D <= np.exp(-0.5)
        assert ok.any()
        assert np.all(delta[ok] <= np.sqrt(2 * np.e * np.log(2) * (d + 2)) * D[ok] * (1 + 1e-9))


def test_fixed_point_is_a_minimiser():
    r = rng(8)
    X = r.normal(size=(200, 2))
    X[:40] += 8
    theta = mmd_location(X, rng=0)

    def score(t):
        return np.exp(-((X - t) ** 2).sum(1) / (2 * 3.0)).mean()

    grid = np.stack(np.meshgrid(np.linspace(-2, 10, 121), np.linspace(-2, 10, 121)), -1)
    assert score(theta) >= max(score(t) for t in grid.reshape(-1, 2)) - 1e-12


def test_robustness_to_outliers():
    r = rng(9)
    X = r.normal(size=(500, 10))
    X[:100] += 50
    assert np.linalg.norm(X.mean(0)) > 20
    assert np.linalg.norm(mmd_location(X, rng=0)) < 0.5
    assert np.linalg.norm(coordinate_median(X)) < 2
