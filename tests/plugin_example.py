"""A project-side ATE estimator registered through `plugins:`; the README shows this file."""

import numpy as np

from causalkit.core.effects import Effect, contrast
from causalkit.core.registry import ATE


class TrimmedIpw:
    def estimate(self, nuisances) -> Effect:
        data, e = nuisances.data, nuisances.raw_propensity
        kept = np.flatnonzero((e > 0.1) & (e < 0.9))
        return contrast(data.y[kept], data.t[kept], nuisances.weights[kept])


@ATE.register("trimmed_ipw")
def trimmed_ipw(params):
    """IPW on rows with a propensity between 0.1 and 0.9 (Crump et al. 2009)."""
    return TrimmedIpw()
