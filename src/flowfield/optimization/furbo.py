"""Feasibility-driven trust-region Bayesian optimization (FuRBO).

This implements the BoTorch community notebook / authors' code variant:
https://botorch.org/docs/notebooks_community/furbo
https://github.com/paoloascia/FuRBO
Paper: https://arxiv.org/abs/2506.14619

Inspector constraint normalization uses all inspectors, and radial distances
are uniform, matching that implementation rather than volume-uniform ball
sampling. Shared ``cbo_candidates`` controls the inspector and Thompson pools;
this replaces the reference's dimension-dependent 1000*d allocation. Bounded
rejection, a recorded corner fallback, minimum two elites, and an in-box sparse
anchor address numerical/boundary degeneracies without repairing evaluations.
"""

from dataclasses import dataclass
import math

from .constrained import (
    ConstrainedBayesianSampler,
    FEASIBILITY_TOLERANCE,
    _violation,
    best_index,
    constrained_settings,
)


def furbo_settings(initial_points=10, candidates=2048, batch_size=4, mc_samples=128):
    settings = constrained_settings(
        "scbo", initial_points, candidates, batch_size, mc_samples
    )
    for key in ("length_initial", "length_min", "length_max"):
        settings.pop(key)
    settings.update(
        reference_variant="BoTorch community notebook / authors code (BoTorch 0.16.1)",
        acquisition_search="constrained posterior samples without replacement in the inspector-defined hyperrectangle",
        inspector_count=candidates,
        inspector_fraction=0.1,
        inspector_min_elites=2,
        inspector_elite_count="max(2, floor(0.1 * accepted_count)), capped by accepted_count",
        inspector_distribution="isotropic Gaussian direction with Uniform(0, radius) radial distance; reject outside unit box",
        inspector_constraint_scaling="maximum absolute posterior mean per constraint over all inspectors; zero scale becomes one",
        inspector_ranking="feasible first by physical objective mean; infeasible by maximum normalized constraint mean",
        inspector_rejection_multiplier=8,
        inspector_chunk_size=256,
        inspector_boundary_fallback="fold directions at active box faces; Uniform(0, min(radius, first box exit)) radial distance",
        inspector_box="coordinate minima/maxima of elite inspectors",
        inspector_box_min_width=1e-9,
        sparse_anchor="incumbent clipped into inspector box; this does not repair evaluated designs",
        incumbent="best feasible objective, otherwise least sum of positive constraint violations",
        radius_initial=1.0,
        radius_min=2.0**-7,
        radius_max=1.0,
        success_tolerance=2,
        failure_tolerance=3,
        improvement_threshold=0.0,
        radius_update="double after two consecutive successes; halve after three consecutive failures",
        restart="radius below minimum: fresh Sobol initialization and local GP data; retain all attempted designs and journal",
    )
    return settings


def rank_inspectors(objectives, constraints):
    """Return stable best-first indices for minimized means and raw g <= 0.

    Unlike incumbent selection, infeasible inspector ranking uses the maximum
    normalized residual, not the sum of positive violations. The denominator is
    computed over *all* inspectors, as in the community implementation.
    """
    import numpy as np

    values, residuals = np.asarray(objectives, dtype=float), np.asarray(
        constraints, dtype=float
    )
    if (
        values.ndim != 1
        or residuals.ndim != 2
        or len(values) != len(residuals)
        or not len(values)
        or not residuals.shape[1]
        or not np.all(np.isfinite(values))
        or not np.all(np.isfinite(residuals))
    ):
        raise ValueError(
            "Inspector means must be finite matching objective and constraint arrays"
        )
    feasible = np.all(residuals <= FEASIBILITY_TOLERANCE, axis=1)
    scale = np.max(np.abs(residuals), axis=0)
    scale[scale == 0.0] = 1.0
    violation = np.max(residuals / scale, axis=1)
    good, bad = np.flatnonzero(feasible), np.flatnonzero(~feasible)
    return np.concatenate(
        (
            good[np.argsort(values[good], kind="stable")],
            bad[np.argsort(violation[bad], kind="stable")],
        )
    )


@dataclass
class FuRBOState:
    dimension: int
    batch_size: int
    radius: float = 1.0
    radius_min: float = 2.0**-7
    radius_max: float = 1.0
    successes: int = 0
    failures: int = 0
    success_tolerance: int = 2
    failure_tolerance: int = 3
    best_value: float | None = None
    best_constraints: tuple | None = None
    restart_required: bool = False

    def observe(self, values, constraints, *, adapt=True):
        """Update the feasible-first incumbent and adapt once per model batch."""
        success = False
        if values:
            index = best_index(values, constraints)
            value, residuals = float(values[index]), tuple(constraints[index])
            violation = _violation(residuals)
            previous = (
                math.inf
                if self.best_constraints is None
                else _violation(self.best_constraints)
            )
            if self.best_value is None:
                success = True
            elif violation == 0.0:
                success = previous > 0.0 or value < self.best_value
            else:
                success = violation < previous
            if (
                self.best_value is None
                or violation < previous
                or violation == previous
                and value < self.best_value
            ):
                self.best_value, self.best_constraints = value, residuals
        if not adapt:
            return
        if success:
            self.successes += 1
            self.failures = 0
        else:
            self.failures += 1
            self.successes = 0
        if self.successes >= self.success_tolerance:
            self.radius = min(self.radius_max, 2 * self.radius)
            self.successes = 0
        elif self.failures >= self.failure_tolerance:
            self.radius *= 0.5
            self.failures = 0
        self.restart_required = self.radius < self.radius_min


class FurBOSampler(ConstrainedBayesianSampler):
    """Independent constrained GPs, surrogate inspector boxes, and Thompson batches."""

    method = "furbo"

    def _make_state(self):
        self.inspector_points = self.inspector_order = None
        self.trust_region_lower = self.trust_region_upper = None
        self.inspector_fallback_points = self.inspector_draws = (
            self.inspector_elite_count
        ) = 0
        return FuRBOState(
            self.problem.dimension,
            self.settings["batch_size"],
            radius=self.settings["radius_initial"],
            radius_min=self.settings["radius_min"],
            radius_max=self.settings["radius_max"],
            success_tolerance=self.settings["success_tolerance"],
            failure_tolerance=self.settings["failure_tolerance"],
        )

    def _state_diagnostics(self):
        state = self.state
        return dict(
            furbo_state=dict(
                restarts=self.restarts,
                radius=state.radius,
                successes=state.successes,
                failures=state.failures,
                success_tolerance=state.success_tolerance,
                failure_tolerance=state.failure_tolerance,
                restart_required=state.restart_required,
                best_value=state.best_value,
                best_constraints=(
                    list(state.best_constraints)
                    if state.best_constraints is not None
                    else None
                ),
                inspector_count=(
                    0 if self.inspector_points is None else len(self.inspector_points)
                ),
                inspector_draws=self.inspector_draws,
                inspector_fallback_points=self.inspector_fallback_points,
                inspector_elite_count=self.inspector_elite_count,
                region_min_width=(
                    None
                    if self.trust_region_lower is None
                    else float(
                        self.np.min(self.trust_region_upper - self.trust_region_lower)
                    )
                ),
                region_max_width=(
                    None
                    if self.trust_region_lower is None
                    else float(
                        self.np.max(self.trust_region_upper - self.trust_region_lower)
                    )
                ),
            )
        )

    def _inspectors(self, center, count):
        """Draw bounded radial inspectors; keep a finite fallback at box corners."""
        np = self.np
        center = np.asarray(center, dtype=float)
        if (
            center.shape != (self.problem.dimension,)
            or not np.all(np.isfinite(center))
            or np.any(center < 0.0)
            or np.any(center > 1.0)
            or count < 1
        ):
            raise ValueError(
                "Inspector center must lie in the unit box and count must be positive"
            )
        radius, dimension = self.state.radius, self.problem.dimension
        selected = []
        remaining, drawn = count, 0
        limit = self.settings["inspector_rejection_multiplier"] * count
        chunk_size = self.settings["inspector_chunk_size"]
        # A corner with many active faces has exponentially small acceptance.
        # Go directly to the recorded bounded-ray fallback in that case.
        if np.count_nonzero((center == 0.0) | (center == 1.0)) >= 16:
            limit = 0
        while remaining and drawn < limit:
            size = min(chunk_size, max(2 * remaining, 1), limit - drawn)
            directions = self.rng.normal(size=(size, dimension))
            norms = np.linalg.norm(directions, axis=1)
            directions /= np.maximum(norms, np.finfo(float).tiny)[:, None]
            points = (
                center + directions * (self.rng.random_sample(size) * radius)[:, None]
            )
            accepted = points[np.all((points >= 0.0) & (points <= 1.0), axis=1)][
                :remaining
            ]
            if len(accepted):
                selected.append(accepted)
                remaining -= len(accepted)
            drawn += size
        self.inspector_draws, self.inspector_fallback_points = drawn, remaining
        while remaining:
            size = min(chunk_size, remaining)
            directions = self.rng.normal(size=(size, dimension))
            directions[:, center == 0.0] = np.abs(directions[:, center == 0.0])
            directions[:, center == 1.0] = -np.abs(directions[:, center == 1.0])
            directions /= np.maximum(
                np.linalg.norm(directions, axis=1), np.finfo(float).tiny
            )[:, None]
            distances = np.full_like(directions, np.inf)
            np.divide(1.0 - center, directions, out=distances, where=directions > 0.0)
            np.divide(-center, directions, out=distances, where=directions < 0.0)
            maximum_radius = np.minimum(radius, np.min(distances, axis=1))
            steps = self.rng.random_sample(size) * maximum_radius
            # The clip only removes floating-point roundoff from bounded rays.
            selected.append(np.clip(center + directions * steps[:, None], 0.0, 1.0))
            remaining -= size
        return np.concatenate(selected, axis=0)

    def _inspector_bounds(self, center):
        np, torch = self.np, self.torch
        points = self._inspectors(center, self.settings["inspector_count"])
        values, residuals = [], []
        chunk_size = self.settings["inspector_chunk_size"]
        with torch.no_grad():
            for start in range(0, len(points), chunk_size):
                inputs = torch.tensor(
                    points[start : start + chunk_size], dtype=torch.double
                )
                values.append(
                    -self.objective_model.posterior(inputs)
                    .mean.squeeze(-1)
                    .cpu()
                    .numpy()
                )
                # Constraint GPs fit g-tolerance. Restore raw residuals for the
                # public ranking helper; acquisition retains g-tolerance <= 0.
                residuals.append(
                    np.column_stack(
                        [
                            model.posterior(inputs).mean.squeeze(-1).cpu().numpy()
                            + FEASIBILITY_TOLERANCE
                            for model in self.constraint_models
                        ]
                    )
                )
        order = rank_inspectors(np.concatenate(values), np.concatenate(residuals))
        count = min(
            len(points),
            max(
                self.settings["inspector_min_elites"],
                int(self.settings["inspector_fraction"] * len(points)),
            ),
        )
        elite = points[order[:count]]
        low, high = elite.min(axis=0), elite.max(axis=0)
        minimum_width = self.settings["inspector_box_min_width"]
        narrow = high - low < minimum_width
        middle = (low + high) * 0.5
        low = np.where(narrow, np.maximum(0.0, middle - minimum_width * 0.5), low)
        high = np.where(narrow, np.minimum(1.0, low + minimum_width), high)
        low = np.where(narrow, np.maximum(0.0, high - minimum_width), low)
        self.inspector_points, self.inspector_order = points, order
        self.inspector_elite_count = count
        self.trust_region_lower, self.trust_region_upper = low, high
        return low, high

    def _model_batch(self):
        np, torch = self.np, self.torch
        center = np.asarray(self.x[best_index(self.y, self.constraints)])
        low, high = self._inspector_bounds(center)
        perturbations = low + (high - low) * self._sobol(self.settings["candidates"])
        mask = self.rng.random_sample(perturbations.shape) < min(
            20.0 / self.problem.dimension, 1.0
        )
        empty = np.flatnonzero(~mask.any(axis=1))
        mask[empty, self.rng.randint(self.problem.dimension, size=len(empty))] = True
        anchor = np.clip(center, low, high)
        points = np.where(mask, perturbations, anchor)
        points = points[self._novel(points)]
        if not len(points):
            return points
        _, indices = np.unique(points, axis=0, return_index=True)
        points = points[np.sort(indices)]
        self.acquisition = self.lib["ConstrainedMaxPosteriorSampling"](
            model=self.objective_model,
            constraint_model=self.lib["ModelListGP"](*self.constraint_models),
            replacement=False,
        )
        with torch.no_grad():
            selected = self.acquisition(
                torch.tensor(points, dtype=torch.double),
                num_samples=min(self.settings["batch_size"], len(points)),
            )
        return selected.detach().cpu().numpy()
