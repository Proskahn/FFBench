"""Reproducible SCBO model, acquisition, and trust-region settings."""

from ..constrained import _common_constrained_settings, validate_scbo_options


def scbo_settings(
    initial_points=10,
    candidates=2048,
    batch_size=4,
    mc_samples=128,
    *,
    scbo_length_initial=None,
    scbo_length_min=None,
    scbo_length_max=None,
    scbo_failure_tolerance=None,
):
    settings = _common_constrained_settings(
        initial_points, candidates, batch_size, mc_samples
    )
    options = validate_scbo_options(
        "scbo",
        scbo_length_initial=scbo_length_initial,
        scbo_length_min=scbo_length_min,
        scbo_length_max=scbo_length_max,
        scbo_failure_tolerance=scbo_failure_tolerance,
    )
    settings.update(
        kernel="ARD Matern-5/2",
        lengthscale_bounds=[0.005, 4.0],
        noise_bounds=[1e-8, 1e-3],
        perturbation_probability="min(20 / dimension, 1)",
        acquisition="ConstrainedMaxPosteriorSampling",
        acquisition_search="joint posterior samples over sparse trust-region Sobol candidates, without replacement",
        length_initial=0.8,
        length_min=2.0**-7,
        length_max=1.6,
        success_tolerance=10,
        failure_tolerance="ceil(max(4 / batch_size, dimension / batch_size))",
        improvement_threshold=1e-3,
        restart="fresh Sobol initialization and local GP data; retain all attempted designs and journal",
    )
    for key, value in options.items():
        settings[key.removeprefix("scbo_")] = (
            value if key == "scbo_failure_tolerance" else float(value)
        )
    return settings
