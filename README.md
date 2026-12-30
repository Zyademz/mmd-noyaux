# Comparer deux lois avec un noyau

Ces deux jeux de données viennent-ils de la même loi ? Un noyau transforme cette question en une distance dans un espace de Hilbert, la **MMD** (*Maximum Mean Discrepancy*). Ce projet en étudie la théorie, puis en tire un test statistique, un estimateur robuste et une version rapide.

📄 **[Lire le rapport (PDF)](rapport.pdf)** : preuves complètes, expériences et limites.

![Puissance des tests](figures/fig3_puissance.png)

*À droite : deux lois de mêmes marginales et de même covariance. Les tests classiques n'y voient rien, le test combiné les distingue.*

## Résultats

- **Un test de niveau exact**, sans hypothèse sur les données, avec une garantie de puissance démontrée à distance finie. Combiner plusieurs largeurs de noyau évite les échecs du réglage habituel (la médiane des distances).
- **Un estimateur robuste.** Avec 20 % de données aberrantes lointaines, l'erreur sur la moyenne passe de 2,0 à 0,16. La borne démontrée ne dépend pas de la position des aberrations.
- **Un test en temps linéaire** par random features, de niveau toujours exact.
- **Une limite nette.** Sur des images bruitées, un test classique pixel par pixel bat largement la MMD. Le rapport explique pourquoi.

![Robustesse aux données aberrantes](figures/fig5_robustesse.png)

## Utiliser le test

```python
import numpy as np
from mmd import combined_test

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5))
Y = 1.25 * rng.normal(size=(200, 5))
print(combined_test(X, Y, rng=0))  # p-valeur
```

## Reproduire

```bash
pip install -r requirements.txt
python experiments.py   # figures et chiffres du rapport, 10 à 15 minutes
pytest                  # vérifie numériquement les énoncés du rapport
```

| Fichier | Contenu |
|---|---|
| `mmd/kernels.py` | noyau gaussien, features de Fourier |
| `mmd/two_sample.py` | tests MMD (simple, combiné, rapide), Hotelling, Kolmogorov-Smirnov |
| `mmd/estimation.py` | estimation robuste d'une moyenne |
| `experiments.py` | toutes les expériences |
| `tests/` | tests |
| `results.json` | valeurs numériques obtenues |
| `rapport.tex`, `rapport.pdf` | rapport |

## Références principales

- A. Gretton et al., *A Kernel Two-Sample Test*, JMLR 2012.
- A. Schrab et al., *MMD Aggregated Two-Sample Test*, JMLR 2023, [arXiv:2110.15073](https://arxiv.org/abs/2110.15073).
- B.-E. Chérief-Abdellatif, P. Alquier, *Finite sample properties of parametric MMD estimation*, Bernoulli 2022, [arXiv:1912.05737](https://arxiv.org/abs/1912.05737).

---

**In English.** Kernel two-sample testing and robust estimation with the Maximum Mean Discrepancy: self-contained proofs (exact level, finite-sample power, robustness to contamination, random Fourier features) and experiments, including cases where classical tests win. The report is in French.

Zyade Mziouid, Télécom SudParis et M1 MFA (Université Paris Cité)
