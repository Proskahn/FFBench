"""Opt-in, counted P003 initial designs shared across constrained optimizers.

This proposal generator uses only the declared nodal grid, bounds and baseline.
It never decodes geometry, queries constraints, rejects infeasible designs or
repairs them. Native initialization remains unchanged when no policy is selected.
"""

import copy
import hashlib
import json
import math
from numbers import Real
import random

METHODS = ("scbo", "qnei", "furbo", "alcmaes", "sres")
MODES = ((1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2))
VERSION = "1-low-frequency-cosine-field"


def _finite(value):
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    )


def _digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _problem_details(problem, initial, margin):
    # Keep discovery and the native path free of P003/optional imports.
    from ..problems.level4_high_dimensional_topology.p003 import (
        P003Problem,
        TopologyConfig,
    )

    if (
        not isinstance(problem, P003Problem)
        or problem.name != "P003"
        or getattr(problem, "variable_type", "real") != "real"
    ):
        raise ValueError("p003-local initialization requires the P003 problem")
    config = getattr(problem, "config", None)
    if not isinstance(config, TopologyConfig):
        raise ValueError("p003-local initialization requires a P003 TopologyConfig")
    rows, columns = config.design_ny + 1, config.design_nx + 1
    if (
        problem.dimension != rows * columns
        or config.dimension != problem.dimension
        or len(problem.lower_bounds) != problem.dimension
        or len(problem.upper_bounds) != problem.dimension
        or any(not _finite(v) or v != 0.0 for v in problem.lower_bounds)
        or any(not _finite(v) or v != 1.0 for v in problem.upper_bounds)
    ):
        raise ValueError(
            "p003-local grid, dimension and unit bounds must match the P003 configuration"
        )
    baseline = problem.validate_design(
        problem.initial_design() if initial is None else initial
    )
    if any(
        value - margin < lo or value + margin > hi
        for value, lo, hi in zip(baseline, problem.lower_bounds, problem.upper_bounds)
    ):
        raise ValueError(
            "p003-local baseline needs radius + offset margin from every bound; no clipping is performed"
        )
    return config, baseline, [rows, columns]


def initialization_settings(
    problem,
    method,
    *,
    initialization="native",
    initialization_points=10,
    initialization_radius=0.003,
    initialization_offset=0.001,
    population=4,
    cbo_initial_points=10,
    initial=None,
):
    """Validate the opt-in recipe before evaluation and record reproducible choices.

    The returned local settings deliberately do not depend on the optimizer.
    Method-specific handoff information belongs in ``with_initialization_settings``.
    """
    if initialization == "native":
        if (
            type(initialization_points) is not int
            or initialization_points != 10
            or initialization_radius != 0.003
            or initialization_offset != 0.001
        ):
            raise ValueError(
                'Local initialization controls require initialization="p003-local"'
            )
        return None
    if initialization != "p003-local":
        raise ValueError("initialization must be native or p003-local")
    if method not in METHODS:
        raise ValueError("p003-local supports scbo, qnei, furbo, alcmaes and sres only")
    if type(initialization_points) is not int or initialization_points < 2:
        raise ValueError(
            "initialization_points must be an integer >= 2, including the baseline"
        )
    if not _finite(initialization_radius) or initialization_radius <= 0:
        raise ValueError("initialization_radius must be positive and finite")
    if not _finite(initialization_offset) or initialization_offset < 0:
        raise ValueError("initialization_offset must be finite and nonnegative")
    if type(population) is not int or population < 4:
        raise ValueError("population must be an integer >= 4")
    if method in ("scbo", "qnei", "furbo"):
        if (
            type(cbo_initial_points) is not int
            or cbo_initial_points != initialization_points
        ):
            raise ValueError(
                "p003-local initialization_points must equal cbo_initial_points"
            )
    if method == "sres" and initialization_points < max(1, 3 * population // 20):
        raise ValueError(
            "SRES shared initialization needs at least mu=max(1,floor(.15*population)) points"
        )
    radius, offset = float(initialization_radius), float(initialization_offset)
    config, baseline, shape = _problem_details(problem, initial, radius + offset)
    return dict(
        mode="p003-local",
        version=VERSION,
        points=initialization_points,
        radius=radius,
        offset=offset,
        offset_cycle=[-offset, 0.0, offset],
        grid_shape=shape,
        flattening="C order: iy*(design_nx+1)+ix; x varies fastest",
        config_sha256=config.fingerprint,
        baseline_sha256=_digest(baseline),
        recipe="unchanged baseline; then baseline + cyclic mean offset + radius * spatial field",
        modes=[list(mode) for mode in MODES],
        spatial_field="sum of cosine(pi*kx*x)*cosine(pi*ky*y) modes with independent standard-normal coefficients; subtract nodal arithmetic mean; divide by maximum absolute value",
        zero_field_fallback="first cosine mode, centered and normalized; no redraw",
        rng="private Python random.Random; SHA256 seed from recipe settings and user seed; separate from optimizer RNG",
        intended_categories=["baseline", "inward", "near-boundary", "outward"],
        category_rule="post-baseline categories cycle inward, near-boundary, outward; intentions only, not guaranteed feasibility",
        bounds="require baseline margin radius+offset; construct directly without clipping",
        constraints="not queried during generation; evaluate every design and retain infeasible observations",
        budget="every design, including the existing baseline and failed attempts, counts once",
    )


def initial_designs(problem, initial, *, seed, settings):
    """Return the complete shared design list, including its unchanged baseline."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Shared initialization seed must be an integer in [0, 2**32)")
    if not isinstance(settings, dict) or settings.get("mode") != "p003-local":
        raise ValueError("initial_designs requires validated p003-local settings")
    # Revalidate provenance and the whole versioned recipe, not just its hash.
    expected = initialization_settings(
        problem,
        "alcmaes",
        initialization="p003-local",
        initialization_points=settings.get("points"),
        initialization_radius=settings.get("radius"),
        initialization_offset=settings.get("offset"),
        initial=initial,
    )
    if settings != expected:
        raise ValueError(
            "Shared initialization settings do not match the problem, baseline or recipe version"
        )
    baseline = problem.validate_design(initial)
    rows, columns = settings["grid_shape"]
    basis = [
        [
            math.cos(math.pi * kx * ix / (columns - 1))
            * math.cos(math.pi * ky * iy / (rows - 1))
            for iy in range(rows)
            for ix in range(columns)
        ]
        for kx, ky in MODES
    ]
    rng = random.Random(int(_digest(dict(seed=seed, settings=settings)), 16))
    designs = [list(baseline)]
    for index in range(settings["points"] - 1):
        coefficients = [rng.gauss(0.0, 1.0) for _ in MODES]
        field = [
            math.fsum(
                coefficient * mode[axis]
                for coefficient, mode in zip(coefficients, basis)
            )
            for axis in range(len(baseline))
        ]
        mean = math.fsum(field) / len(field)
        field = [value - mean for value in field]
        scale = max(abs(value) for value in field)
        if scale == 0.0:
            mean = math.fsum(basis[0]) / len(baseline)
            field = [value - mean for value in basis[0]]
            scale = max(abs(value) for value in field)
        offset = settings["offset_cycle"][index % 3]
        design = [
            value + offset + settings["radius"] * (variation / scale)
            for value, variation in zip(baseline, field)
        ]
        designs.append(problem.validate_design(design))
    return designs


def with_initialization_settings(optimizer_settings, method, settings):
    """Augment only opt-in manifests, describing each native state handoff."""
    result = copy.deepcopy(optimizer_settings)
    if settings is None:
        return result
    if (
        method not in METHODS
        or not isinstance(settings, dict)
        or settings.get("mode") != "p003-local"
    ):
        raise ValueError(
            "Shared initialization metadata requires a supported method and local settings"
        )
    result["shared_initialization"] = copy.deepcopy(settings)
    if method in ("scbo", "qnei", "furbo"):
        result["initialization"] = (
            "shared p003-local observations, including the baseline once; "
            "native objective/constraint validity rules and model-readiness handling apply"
        )
        result["shared_initialization_handoff"] = (
            "actual shared observations train the native independent objective and constraint GPs"
        )
    elif method == "alcmaes":
        result["baseline"] = "included once in the shared p003-local observations"
        result["al_initialization"] = (
            "calibrate native AL coefficients from at least two valid shared observations "
            "before first ask, including the existing constant-objective fallback; otherwise retain calibration buffer; "
            "no AL update or CMA tell until the first regular generation"
        )
        result["shared_initialization_handoff"] = (
            "CMA mean is best feasible shared design, otherwise least total "
            "positive violation with objective tie break, otherwise original baseline; configured sigma/population unchanged"
        )
    else:
        result["initial_population"] = "shared p003-local pool, including baseline once"
        result["shared_initialization_handoff"] = (
            "native stochastic ranking selects mu parents from the complete shared pool; no ordinary generation is counted"
        )
    return result
