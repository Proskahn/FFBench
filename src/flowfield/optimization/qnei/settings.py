"""Reproducible constrained qLogNEI model and acquisition settings."""

from ..constrained import _common_constrained_settings


def qnei_settings(initial_points=10, candidates=2048, batch_size=4, mc_samples=128):
    settings = _common_constrained_settings(
        initial_points, candidates, batch_size, mc_samples
    )
    settings.update(
        kernel="dimension-scaled RBF priors",
        acquisition="qLogNoisyExpectedImprovement",
        acquisition_search="multistart gradient optimization, sequentially conditioning the q-batch",
        duplicate_fallback="sequentially conditioned qLogNEI over a novel Sobol pool",
    )
    return settings
