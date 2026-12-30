"""Comparer deux lois avec un noyau : test, estimation robuste, passage à l'échelle."""

from .estimation import coordinate_median, gaussian_location_mmd, mmd_location
from .kernels import fourier_features, gaussian_gram, median_bandwidth, sample_frequencies
from .two_sample import (
    combined_test,
    hotelling_test,
    ks_test,
    mmd2,
    mmd_test,
    permutation_pvalue,
    permutation_weights,
    rff_test,
)
