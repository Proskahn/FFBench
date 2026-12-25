"""SCBO constrained posterior sampling in an adaptive trust region.

Reference: https://botorch.org/docs/v0.16.1/tutorials/scalable_constrained_bo
"""

from ..constrained import ConstrainedBayesianSampler, best_index
from .state import SCBOState


class SCBOSampler(ConstrainedBayesianSampler):
    method = "scbo"

    def _make_state(self):
        tolerance = self.settings["failure_tolerance"]
        return SCBOState(
            self.problem.dimension,
            self.settings["batch_size"],
            length=self.settings["length_initial"],
            length_min=self.settings["length_min"],
            length_max=self.settings["length_max"],
            success_tolerance=self.settings["success_tolerance"],
            failure_tolerance_override=(
                tolerance if isinstance(tolerance, int) else None
            ),
        )

    def _state_diagnostics(self):
        if self.state is None:
            return {}
        state = self.state
        return dict(
            scbo_state=dict(
                restarts=self.restarts,
                length=state.length,
                successes=state.successes,
                failures=state.failures,
                failure_tolerance=state.failure_tolerance,
                restart_required=state.restart_required,
                best_value=state.best_value,
                best_constraints=(
                    list(state.best_constraints)
                    if state.best_constraints is not None
                    else None
                ),
            )
        )

    def _model_batch(self):
        np, torch = self.np, self.torch
        center = np.asarray(self.x[best_index(self.y, self.constraints)])
        low = np.maximum(0.0, center - self.state.length / 2)
        high = np.minimum(1.0, center + self.state.length / 2)
        perturbations = low + (high - low) * self._sobol(self.settings["candidates"])
        mask = self.rng.random_sample(perturbations.shape) < min(
            20.0 / self.problem.dimension, 1.0
        )
        empty = np.flatnonzero(~mask.any(axis=1))
        mask[empty, self.rng.randint(self.problem.dimension, size=len(empty))] = True
        points = np.where(mask, perturbations, center)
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
