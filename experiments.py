"""Reproduit toutes les figures et tous les chiffres du rapport.

    python experiments.py            # tout
    python experiments.py power rff  # seulement certaines expériences

Écrit les figures dans figures/ et les valeurs dans results.json.
"""

import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator
from sklearn.datasets import load_digits

from mmd import (
    combined_test,
    coordinate_median,
    gaussian_gram,
    hotelling_test,
    ks_test,
    mmd_location,
    mmd_test,
    permutation_weights,
    rff_test,
)

ALPHA = 0.05
BLUE, ORANGE, AQUA, PURPLE = "#257de0", "#f47230", "#00b894", "#9b5de5"
INK, MUTED = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": "#ececec", "axes.axisbelow": True, "lines.linewidth": 2,
    "axes.titlesize": 10.5, "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
STYLE = {"MMD combiné": (BLUE, "o"), "MMD médiane": (ORANGE, "s"),
         "Hotelling": (AQUA, "^"), "Kolmogorov-Smirnov": (PURPLE, "D")}


def monte_carlo(f, repeats, *args):
    """Applique f(rng, *args) avec les graines 0, ..., repeats - 1."""
    return np.array(Parallel(n_jobs=-1)(
        delayed(f)(np.random.default_rng(s), *args) for s in range(repeats)), dtype=float)


def save(fig, name):
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)


# --- Lois comparées ---------------------------------------------------------

def shifted_mean(rng, n):
    X, Y = rng.normal(size=(2, n, 5))
    Y[:, 0] += 0.4
    return X, Y


def larger_scale(rng, n):
    X, Y = rng.normal(size=(2, n, 5))
    return X, 1.25 * Y


def hidden_dependence(rng, n):
    """Mêmes marginales N(0, 1) et même covariance I_2, mais Y a ses coordonnées liées."""
    X, G = rng.normal(size=(2, n, 2))
    sign = rng.choice([-1.0, 1.0], size=n)
    return X, np.column_stack([G[:, 0], sign * (0.8 * G[:, 0] + 0.6 * G[:, 1])])


def wave(rng, n, frequency, amplitude=0.5):
    """Uniforme sur [0, 1] contre densité 1 + a sin(2 pi f x)."""
    X = rng.uniform(size=(n, 1))
    Y = np.empty(0)
    while len(Y) < n:
        U, V = rng.uniform(size=(2, 2 * n))
        Y = np.append(Y, U[V * (1 + amplitude) < 1 + amplitude * np.sin(2 * np.pi * frequency * U)])
    return X, Y[:n, None]


DIGITS, LABELS = load_digits(return_X_y=True)


def digits(rng, n, drift):
    """Deux échantillons disjoints d'images 8 x 8 ; le second subit une dérive."""
    order = rng.permutation(len(DIGITS))
    X, rest = DIGITS[order[:n]], order[n:]
    if drift == "classe":
        rest = rest[LABELS[rest] != 1]
    Y = DIGITS[rest[:n]].copy()
    if drift == "bruit":
        Y += rng.normal(scale=1.0, size=Y.shape)
    if drift == "contraste":
        Y *= 0.9
    return X, Y


# --- Expériences ------------------------------------------------------------

def exp_witness():
    """Figure 1 : fonction témoin entre deux lois de même moyenne et même variance."""
    x = np.linspace(-12, 12, 4801)
    dx = x[1] - x[0]
    p = np.exp(-x**2 / 2) / np.sqrt(2 * np.pi)
    q = np.exp(-np.sqrt(2) * np.abs(x)) / np.sqrt(2)
    sigma = 0.5
    f = gaussian_gram(x[:, None], x[:, None], sigma) @ (p - q) * dx
    value = np.sqrt((p - q) @ f * dx)
    show = np.abs(x) <= 4
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3))
    axes[0].plot(x[show], p[show], color=BLUE, label="P : loi normale")
    axes[0].plot(x[show], q[show], color=ORANGE, label="Q : loi de Laplace")
    axes[0].set_title("Densités (même moyenne, même variance)")
    axes[0].set_ylim(top=0.95)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[1].axhline(0, color=MUTED, lw=1)
    axes[1].plot(x[show], (f / value)[show], color=INK)
    axes[1].set_title("Fonction témoin")
    for ax in axes:
        ax.set_xlabel("x")
        ax.yaxis.set_major_formatter(COMMA)
    save(fig, "fig1_temoin")
    return {"sigma": sigma, "mmd": float(value)}


def _null_statistic(rng, n, delta):
    X, Y = rng.normal(size=(2, n, 2))
    Y[:, 0] += delta
    Z = np.vstack([X, Y])
    w = permutation_weights(n, n, 0, rng)[0]
    return n * w @ gaussian_gram(Z, Z, 1.0) @ w


def exp_null(n=100, repeats=4000):
    """Figure 2 : loi de n MMD^2 sous H0, sous H1, et loi obtenue par permutations."""
    h0 = monte_carlo(_null_statistic, repeats, n, 0.0)
    h1 = monte_carlo(_null_statistic, repeats, n, 0.5)
    rng = np.random.default_rng(12345)
    Z = rng.normal(size=(2 * n, 2))
    K = gaussian_gram(Z, Z, 1.0)
    W = permutation_weights(n, n, repeats, rng)
    perm = n * np.einsum("ij,ij->i", W @ K, W)[1:]
    bins = np.linspace(0, 12, 61)
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.hist(h0, bins, density=True, color=BLUE, alpha=0.4, label="Sous H0 (4000 jeux de données)")
    ax.hist(h1, bins, density=True, color=ORANGE, alpha=0.4, label="Sous H1 (moyenne décalée de 0,5)")
    ax.hist(perm, bins, density=True, histtype="step", color=INK, lw=1.5,
            label="Permutations d'un seul jeu sous H0")
    ax.set_xlabel(r"$n\,\mathrm{MMD}^2$")
    ax.set_ylabel("Densité")
    ax.yaxis.set_major_formatter(COMMA)
    ax.legend(fontsize=9)
    save(fig, "fig2_loi_nulle")
    q0, qp = np.quantile(h0, 0.95), np.quantile(perm, 0.95)
    return {"n": n, "q95_h0": float(q0), "q95_permutations": float(qp),
            "power_h1": float(np.mean(h1 > q0))}


def _level(rng, law):
    n = 30
    if law == "Gaussienne":
        X, Y = rng.normal(size=(2, n, 5))
    elif law == "Student (1,5 ddl)":
        X, Y = rng.standard_t(1.5, size=(2, n, 5))
    else:
        X, Y = digits(rng, n, None)
    return [mmd_test(X, Y, rng=rng) <= ALPHA, combined_test(X, Y, rng=rng) <= ALPHA,
            rff_test(X, Y, 10, rng=rng) <= ALPHA]


def exp_level(repeats=20000):
    """Tableau : probabilité de rejeter à tort, pour alpha = 0,05."""
    laws = ("Gaussienne", "Student (1,5 ddl)", "Chiffres manuscrits")
    return {"repeats": repeats, "tests": ["MMD médiane", "MMD combiné", "RFF, M = 10"],
            "rates": {law: monte_carlo(_level, repeats, law).mean(0).tolist() for law in laws}}


SCENARIOS = {"Moyenne décalée": shifted_mean, "Échelle plus grande": larger_scale,
             "Dépendance cachée": hidden_dependence}


def _power(rng, scenario, n):
    X, Y = SCENARIOS[scenario](rng, n)
    return [combined_test(X, Y, rng=rng) <= ALPHA, mmd_test(X, Y, rng=rng) <= ALPHA,
            hotelling_test(X, Y) <= ALPHA, ks_test(X, Y) <= ALPHA]


def exp_power(ns=(25, 50, 100, 200, 400), repeats=500):
    """Figure 3 : puissance selon n pour trois types de différences."""
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
    for ax, name in zip(axes, SCENARIOS):
        rates = np.array([monte_carlo(_power, repeats, name, n).mean(0) for n in ns])
        for j, (test, (color, marker)) in enumerate(STYLE.items()):
            ax.plot(ns, rates[:, j], marker=marker, color=color, ms=5, label=test)
        ax.axhline(ALPHA, color=MUTED, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(name)
        ax.set_xlabel("Taille n = m")
        out[name] = dict(zip(STYLE, rates.T.tolist()))
    axes[0].set_ylabel("Puissance")
    axes[0].yaxis.set_major_formatter(COMMA)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.1))
    save(fig, "fig3_puissance")
    return {"n": list(ns), "power": out}


def _bandwidth(rng, n, frequency, sigmas):
    X, Y = wave(rng, n, frequency)
    return ([mmd_test(X, Y, sigma=s, rng=rng) <= ALPHA for s in sigmas]
            + [combined_test(X, Y, rng=rng) <= ALPHA, mmd_test(X, Y, rng=rng) <= ALPHA])


def exp_bandwidth(n=300, frequencies=(1, 3, 6), repeats=500):
    """Figure 4 : la bonne largeur dépend de l'échelle de la différence."""
    sigmas = 2.0 ** np.arange(-8, 2)
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
    for ax, freq in zip(axes, frequencies):
        r = monte_carlo(_bandwidth, repeats, n, freq, sigmas).mean(0)
        ax.plot(sigmas, r[:-2], "-o", color=INK, ms=5, label="MMD, largeur fixée")
        ax.axhline(r[-2], color=BLUE, label="MMD combiné")
        ax.axhline(r[-1], color=ORANGE, ls="--", label="MMD médiane")
        ax.set_xscale("log", base=2)
        ax.set_xticks([2.0**-8, 2.0**-5, 2.0**-2, 2.0], ["1/256", "1/32", "1/4", "2"])
        ax.set_title(f"Fréquence f = {freq}")
        ax.set_xlabel(r"Largeur $\sigma$")
        ax.set_ylim(0, 1.03)
        out[str(freq)] = {"fixed": r[:-2].tolist(), "combined": r[-2], "median": r[-1]}
    axes[0].set_ylabel("Puissance")
    axes[0].yaxis.set_major_formatter(COMMA)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.1))
    save(fig, "fig4_largeur")
    return {"n": n, "sigma": sigmas.tolist(), "power": out}


def _location(rng, n, d, eps, distance):
    X = rng.normal(size=(n, d))
    X[rng.uniform(size=n) < eps] += distance / np.sqrt(d)
    return [np.linalg.norm(t) for t in (mmd_location(X, rng=rng), coordinate_median(X), X.mean(0))]


def exp_robust(n=500, d=10, repeats=200):
    """Figure 5 : estimer une moyenne malgré des données aberrantes."""
    names = ("Minimum de MMD", "Médiane par coordonnée", "Moyenne empirique")
    eps_grid = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)
    dist_grid = (1, 2, 3, 4, 6, 8, 12, 20, 40)
    by_eps = np.array([monte_carlo(_location, repeats, n, d, e, 10.0).mean(0) for e in eps_grid])
    by_dist = np.array([monte_carlo(_location, repeats, n, d, 0.2, x).mean(0) for x in dist_grid])
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    for ax, x, y in ((axes[0], eps_grid, by_eps), (axes[1], dist_grid, by_dist)):
        for j, (name, color, marker) in enumerate(zip(names, (BLUE, AQUA, ORANGE), "o^s")):
            ax.semilogy(x, y[:, j], marker=marker, color=color, ms=5, label=name)
    axes[0].set_title("Aberrations à distance 10")
    axes[0].set_xlabel(r"Proportion d'aberrations $\varepsilon$")
    axes[0].xaxis.set_major_formatter(COMMA)
    axes[0].set_ylabel("Erreur moyenne")
    axes[0].set_yticks([0.1, 0.2, 0.5, 1, 2, 5], ["0,1", "0,2", "0,5", "1", "2", "5"])
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[1].set_xscale("log")
    axes[1].set_xticks([1, 2, 4, 10, 20, 40], ["1", "2", "4", "10", "20", "40"])
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[1].set_title(r"$\varepsilon$ = 0,2")
    axes[1].set_xlabel("Distance des aberrations")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig5_robustesse")
    return {"n": n, "d": d, "names": names, "eps": eps_grid, "by_eps": by_eps.tolist(),
            "distance": dist_grid, "by_distance": by_dist.tolist()}


def _rff_power(rng, n, sigma, Ms):
    X, Y = hidden_dependence(rng, n)
    return ([rff_test(X, Y, M, sigma=sigma, rng=rng) <= ALPHA for M in Ms]
            + [mmd_test(X, Y, sigma=sigma, rng=rng) <= ALPHA])


def _seconds(f, repeats=3):
    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        f()
        durations.append(time.perf_counter() - start)
    return float(np.median(durations))


def exp_rff(n=400, sigma=0.5, repeats=500, M_time=100):
    """Figure 6 : puissance selon M, et temps de calcul selon n."""
    Ms = (1, 2, 5, 10, 20, 50, 100, 200, 500)
    r = monte_carlo(_rff_power, repeats, n, sigma, Ms).mean(0)
    n_exact, n_rff = (250, 500, 1000, 2000, 4000), (250, 500, 1000, 2000, 4000, 8000, 16000, 32000)
    rng = np.random.default_rng(0)
    big = rng.normal(size=(2, n_rff[-1], 5))
    t_exact = [_seconds(lambda: mmd_test(big[0, :k], big[1, :k], sigma=2.0, rng=0)) for k in n_exact]
    t_rff = [_seconds(lambda: rff_test(big[0, :k], big[1, :k], M_time, sigma=2.0, rng=0))
             for k in n_rff]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2))
    axes[0].semilogx(Ms, r[:-1], "-o", color=BLUE, ms=5, label="M fréquences aléatoires")
    axes[0].axhline(r[-1], color=ORANGE, label="MMD exacte")
    axes[0].set_xticks([1, 10, 100, 500], ["1", "10", "100", "500"])
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[0].set_ylim(0, 1.03)
    axes[0].set_xlabel("Nombre de fréquences M")
    axes[0].set_title(f"Puissance (n = {n})")
    axes[0].yaxis.set_major_formatter(COMMA)
    axes[1].loglog(n_rff, t_rff, "-o", color=BLUE, ms=5, label=f"M = {M_time} fréquences")
    axes[1].loglog(n_exact, t_exact, "-s", color=ORANGE, ms=5, label="MMD exacte")
    axes[1].set_xlabel("Taille n = m")
    axes[1].set_title("Temps du test (secondes)")
    axes[1].yaxis.set_major_formatter(COMMA)
    for ax in axes:
        ax.legend(fontsize=9)
    save(fig, "fig6_random_features")
    return {"n": n, "sigma": sigma, "M": Ms, "power": r[:-1].tolist(), "power_exact": r[-1],
            "time_exact": dict(zip(map(str, n_exact), t_exact)),
            "time_rff": dict(zip(map(str, n_rff), t_rff))}


DRIFTS = {"bruit": "Bruit ajouté aux pixels", "contraste": "Contraste réduit de 10 %",
          "classe": "Chiffre 1 absent"}


def _digits_power(rng, n, drift):
    X, Y = digits(rng, n, drift)
    return [combined_test(X, Y, rng=rng) <= ALPHA, mmd_test(X, Y, rng=rng) <= ALPHA,
            ks_test(X, Y) <= ALPHA]


def exp_digits(ns=(25, 50, 100, 200, 400), repeats=500):
    """Figure 7 : détecter une dérive dans des images de chiffres."""
    tests = ("MMD combiné", "MMD médiane", "Kolmogorov-Smirnov")
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
    for ax, (drift, title) in zip(axes, DRIFTS.items()):
        rates = np.array([monte_carlo(_digits_power, repeats, n, drift).mean(0) for n in ns])
        for j, test in enumerate(tests):
            ax.plot(ns, rates[:, j], marker=STYLE[test][1], color=STYLE[test][0], ms=5, label=test)
        ax.axhline(ALPHA, color=MUTED, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title(title)
        ax.set_xlabel("Images par échantillon")
        out[drift] = dict(zip(tests, rates.T.tolist()))
    axes[0].set_ylabel("Puissance")
    axes[0].yaxis.set_major_formatter(COMMA)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.1))
    save(fig, "fig7_chiffres")
    return {"n": list(ns), "power": out}


EXPERIMENTS = {"witness": exp_witness, "null": exp_null, "level": exp_level, "power": exp_power,
               "bandwidth": exp_bandwidth, "robust": exp_robust, "rff": exp_rff,
               "digits": exp_digits}

if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    results = {}
    if os.path.exists("results.json"):
        with open("results.json") as f:
            results = json.load(f)
    for name in sys.argv[1:] or EXPERIMENTS:
        start = time.perf_counter()
        results[name] = EXPERIMENTS[name]()
        print(f"{name} : terminé en {time.perf_counter() - start:.0f} s", flush=True)
        with open("results.json", "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
