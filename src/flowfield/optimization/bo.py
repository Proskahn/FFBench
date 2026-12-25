"""Sequential BoTorch optimization of the problem's scalar objective.

The surrogate is an exact GP with a fitted isotropic Matérn-5/2 kernel.
Optional constraint repair is supplied by the problem before acquisition scoring.
"""

import math
from numbers import Real

from ._botorch import fit_gp_mll, gp_dependencies, seeded_torch
from .samplers import Sampler
from .repair import CandidateRepair


def bo_settings(initial_points=5, candidates=2048, *, dimension=1):
    if type(initial_points) is not int or initial_points < 2:
        raise ValueError(
            "bo_initial_points must be an integer of at least 2 (including baseline)"
        )
    if type(candidates) is not int or candidates < 16:
        raise ValueError("bo_candidates must be an integer of at least 16")
    return dict(
        initial_points=initial_points,
        candidates=candidates,
        batch_size=1,
        initialization="baseline plus Latin hypercube",
        backend="botorch",
        device="cpu",
        dtype="float64",
        torch_threads=1,
        model="SingleTaskGP",
        kernel="constant times isotropic Matern-5/2",
        lengthscale_initial=0.2 * math.sqrt(dimension),
        lengthscale_bounds=[1e-3, 1e3 * math.sqrt(dimension)],
        outputscale_bounds=[1e-3, 1e3],
        noise_variance=1e-8,
        fit_maxiter=100,
        fit_maxls=80,
        input_scaling="unit box",
        output_scaling="standardized scalar objective",
        objective_transform="negate standardized loss for maximization",
        acquisition="LogExpectedImprovement",
        xi=0.01,
        acquisition_chunk_size=64,
        acquisition_search="uniform pool and bounded optimize_acqf refinement, repair before scoring",
        acquisition_restarts=5,
        acquisition_maxiter=75,
        local_search_max_dimension=20,
        constraint_handling="problem scalar penalties; explicit CFD failure penalties included",
    )


def dependencies():
    try:
        from botorch.acquisition.analytic import LogExpectedImprovement
        from botorch.optim import optimize_acqf
        from gpytorch.means import ZeroMean

        return gp_dependencies() | locals()
    except ImportError as exc:
        raise RuntimeError(
            'Install Bayesian optimization with: python -m pip install -e ".[bo]"'
        ) from exc


class BayesianOptimizationSampler(Sampler):
    """One proposal at a time; all randomness is private and replayable.

    Population and sigma are accepted for the common factory interface and are
    unused. Finite failure penalties are observations of the configured scalar
    objective, just as for CMA-ES; this is not constrained Bayesian optimization.
    """

    def __init__(
        self,
        problem,
        *,
        seed,
        initial,
        population=4,
        sigma=0.1,
        bo_initial_points=5,
        bo_candidates=2048,
    ):
        self.settings = bo_settings(
            bo_initial_points, bo_candidates, dimension=problem.dimension
        )
        self.lib = dependencies()
        self.np, self.torch = self.lib["np"], self.lib["torch"]
        np = self.np
        self.problem = problem
        self.initial = list(problem.validate_design(initial))
        self.lower = np.asarray(problem.lower_bounds, dtype=float)
        self.span = np.asarray(problem.upper_bounds, dtype=float) - self.lower
        if not np.all(np.isfinite(self.span)) or np.any(self.span <= 0):
            raise ValueError("BO requires finite, nonzero real-variable bounds")
        self.repair = CandidateRepair(problem)
        self.repair.check_initial(self.initial)
        self.rng = np.random.RandomState(seed)
        count, dimension = bo_initial_points - 1, problem.dimension
        self.warmup = (
            np.column_stack([self.rng.permutation(count) for _ in range(dimension)])
            + self.rng.random_sample((count, dimension))
        ) / count
        self.x, self.y = [], []
        self.pending = None
        self.model = self.acquisition = None
        self.proposal_metadata = None

    def _observe(self, x, result):
        value = result["objective"]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError(
                "BO requires a finite scalar objective or explicit finite failure penalty"
            )
        normalized = (
            self.np.asarray(self.problem.validate_design(x)) - self.lower
        ) / self.span
        self.x.append(normalized.tolist())
        self.y.append(float(value))

    def initialize(self, x, result):
        if self.x or list(x) != self.initial:
            raise ValueError("BO must be initialized once with its baseline design")
        self._observe(x, result)

    def _novel(self, candidates):
        # Avoid an n_candidates x n_observations x dimension temporary array.
        np = self.np
        mask = np.ones(len(candidates), dtype=bool)
        for previous in self.x:
            mask &= np.max(np.abs(candidates - previous), axis=1) > 1e-9
        return mask

    def _fit(self):
        torch, lib = self.torch, self.lib
        train_x = torch.tensor(self.x, dtype=torch.double, device="cpu")
        # Scale before computing the spread so finite failure penalties cannot
        # overflow the variance. Keep the EI margin in standardized loss units.
        losses = self.np.asarray(self.y) / (max(map(abs, self.y)) or 1.0)
        targets = (losses.mean() - losses) / (losses.std() or 1.0)
        train_y = torch.from_numpy(targets).unsqueeze(-1)
        kernel = lib["ScaleKernel"](
            lib["MaternKernel"](
                nu=2.5,
                lengthscale_constraint=lib["Interval"](
                    *self.settings["lengthscale_bounds"],
                    initial_value=self.settings["lengthscale_initial"],
                ),
            ),
            outputscale_constraint=lib["Interval"](
                *self.settings["outputscale_bounds"], initial_value=1.0
            ),
        )
        variance = self.settings["noise_variance"]
        with lib["gpytorch"].settings.min_fixed_noise(double_value=variance):
            model = lib["SingleTaskGP"](
                train_x,
                train_y,
                train_Yvar=torch.full_like(train_y, variance),
                covar_module=kernel,
                mean_module=lib["ZeroMean"](),
                outcome_transform=None,
            )
        # Smooth objectives with very small observation noise can require a
        # longer line search to converge near the marginal likelihood optimum.
        self.model = fit_gp_mll(
            lib, self.settings, model, maxls=self.settings["fit_maxls"]
        )
        self.acquisition = lib["LogExpectedImprovement"](
            model=self.model, best_f=train_y.max() + self.settings["xi"]
        )

    def _score(self, points):
        torch = self.torch
        with torch.no_grad():
            batches = torch.from_numpy(points).split(
                self.settings["acquisition_chunk_size"]
            )
            scores = torch.cat(
                [self.acquisition(batch.unsqueeze(1)) for batch in batches]
            )
        if not torch.isfinite(scores).all():
            raise RuntimeError("BoTorch returned nonfinite log expected improvement")
        return scores.numpy()

    def _pool(self, proposals):
        """Keep original and evaluated coordinates paired after repair."""
        if not len(proposals):
            return proposals, proposals
        points = self.repair.apply(proposals)
        keep = self.np.flatnonzero(self._novel(points))
        if self.repair.info is not None:
            keep = keep[self.repair.distinct(points[keep])]
        return points[keep], proposals[keep]

    def _repaired_acquisition(self, x):
        # A problem's NumPy repair may be non-differentiable. Use finite
        # differences for local search and score only the repaired designs.
        points = self.repair.apply(
            x.detach().numpy().reshape(-1, self.problem.dimension)
        )
        return self.acquisition(self.torch.from_numpy(points).reshape_as(x))

    def _refine(self, starts):
        torch = self.torch
        options = dict(maxiter=self.settings["acquisition_maxiter"])
        acquisition = self.acquisition
        if self.repair.info is not None:
            acquisition = self._repaired_acquisition
            options.update(with_grad=False, batch_limit=1)
        bounds = torch.tensor([[0.0], [1.0]], dtype=torch.double, device="cpu").expand(
            2, self.problem.dimension
        )
        candidates, _ = self.lib["optimize_acqf"](
            acq_function=acquisition,
            bounds=bounds,
            q=1,
            num_restarts=len(starts),
            batch_initial_conditions=torch.from_numpy(starts).unsqueeze(1),
            return_best_only=False,
            options=options,
            retry_on_optimization_warning=False,
        )
        proposals = candidates.detach().squeeze(1).numpy()
        finite = self.np.isfinite(proposals).all(axis=1)
        return self._pool(self.np.clip(proposals[finite], 0.0, 1.0))

    def _model_proposal(self):
        np = self.np
        with (
            seeded_torch(self.torch, self.rng, self.settings["torch_threads"]),
            self.lib["gpytorch"].settings.max_cholesky_size(math.inf),
        ):
            self._fit()
            shape = (self.settings["candidates"], self.problem.dimension)
            pool, originals = self._pool(self.rng.random_sample(shape))
            if not len(pool):
                return None
            scores = self._score(pool)
            best = int(np.argmax(scores))
            if self.problem.dimension <= self.settings["local_search_max_dimension"]:
                order = np.argsort(-scores, kind="stable")[
                    : self.settings["acquisition_restarts"]
                ]
                refined, proposals = self._refine(pool[order])
                if len(refined):
                    local_scores = self._score(refined)
                    local = int(np.argmax(local_scores))
                    if local_scores[local] > scores[best]:
                        return refined[local], proposals[local]
            return pool[best], originals[best]

    def ask(self):
        if not self.x:
            raise RuntimeError("Initialize BO with the baseline before ask")
        if self.pending is not None:
            raise RuntimeError(
                "tell must complete the previous BO evaluation before ask"
            )
        np = self.np
        if len(self.x) < self.settings["initial_points"]:
            proposed = self.warmup[len(self.x) - 1]
            for _ in range(1000):
                point = self.repair.apply(np.asarray([proposed]))[0]
                if self._novel(np.asarray([point]))[0]:
                    break
                proposed = self.rng.random_sample(self.problem.dimension)
            else:
                self.stop_reason = "no_new_design_found"
                return []
        else:
            candidate = self._model_proposal()
            if candidate is None:
                self.stop_reason = "no_new_design_found"
                return []
            point, proposed = candidate
        design = np.clip(
            self.lower + self.span * point, self.lower, self.lower + self.span
        ).tolist()
        self.pending = [design]
        self.proposal_metadata = self.repair.metadata(proposed, point)
        return [list(design)]

    def tell(self, designs, results):
        if self.pending is None or designs != self.pending or len(results) != 1:
            raise ValueError("BO feedback must match the pending design")
        self._observe(designs[0], results[0])
        self.pending = None
