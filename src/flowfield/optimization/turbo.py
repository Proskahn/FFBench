"""Sequential TuRBO-1 with a local BoTorch GP and joint Thompson sampling.

Algorithm: Eriksson et al., Scalable Global Optimization via Local Bayesian
Optimization (NeurIPS 2019). One region and one evaluation per ask.
State update reference: https://botorch.org/docs/v0.17.1/tutorials/turbo_1
"""

from dataclasses import dataclass, field
import math
from numbers import Real
from ._botorch import fit_single_task_gp, gp_dependencies, seeded_torch
from .samplers import Sampler
from .repair import CandidateRepair


def turbo_settings(dimension, initial_points=5, candidates=512):
    if type(initial_points) is not int or initial_points < 2:
        raise ValueError(
            "turbo_initial_points must be an integer of at least 2 (including baseline)"
        )
    if type(candidates) is not int or candidates < 16:
        raise ValueError("turbo_candidates must be an integer of at least 16")
    return dict(
        initial_points=initial_points,
        candidates=candidates,
        batch_size=1,
        initialization="baseline plus Latin hypercube; fresh Latin hypercube on restart",
        backend="botorch",
        device="cpu",
        dtype="float64",
        torch_threads=1,
        model="SingleTaskGP",
        kernel="ARD Matern-5/2",
        lengthscale_bounds=[0.005, 4.0],
        noise_bounds=[1e-8, 1e-3],
        fit_maxiter=100,
        input_scaling="unit box",
        objective_transform="negate and scale local scalar objective for maximization",
        outcome_transform="Standardize",
        acquisition="MaxPosteriorSampling",
        acquisition_search="one joint Thompson draw over the candidate pool using Cholesky",
        candidates_method="scrambled Sobol with sparse coordinate perturbations",
        perturb_probability=min(20.0 / dimension, 1.0),
        length_initial=0.8,
        length_min=2.0**-7,
        length_max=1.6,
        success_tolerance=3,
        failure_tolerance=max(4, dimension),
        improvement_threshold=1e-3,
        restart="discard local GP data; retain global journal and best result",
        constraint_handling="problem scalar penalties; explicit CFD failure penalties included",
    )


@dataclass
class TrustRegionState:
    dimension: int
    length: float | None = None
    successes: int = 0
    failures: int = 0
    best: float | None = None
    restart_required: bool = False
    settings: dict | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self):
        if self.settings is None:
            self.settings = turbo_settings(self.dimension)
        if self.length is None:
            self.length = self.settings["length_initial"]

    def update_state(self, value: float, *, adapt: bool) -> None:
        """Track the best loss and adapt the trust region only after warmup."""
        if adapt and self.best is not None:
            threshold = self.settings["improvement_threshold"] * abs(self.best)
            if value < self.best - threshold:
                self.successes += 1
                self.failures = 0
            else:
                self.failures += 1
                self.successes = 0
            if self.successes == self.settings["success_tolerance"]:
                self.length = min(self.settings["length_max"], 2 * self.length)
                self.successes = 0
            elif self.failures == self.settings["failure_tolerance"]:
                self.length *= 0.5
                self.failures = 0
            self.restart_required = self.length < self.settings["length_min"]
        self.best = value if self.best is None else min(self.best, value)


class TuRBOSampler(Sampler):
    """Seeded TuRBO-1; population and sigma are unused common factory options."""

    def __init__(
        self,
        problem,
        *,
        seed,
        initial,
        population=4,
        sigma=0.1,
        turbo_initial_points=5,
        turbo_candidates=512,
    ):
        self.settings = turbo_settings(
            problem.dimension, turbo_initial_points, turbo_candidates
        )
        try:
            from scipy.stats.qmc import Sobol
            from botorch.generation import MaxPosteriorSampling

            self.lib = gp_dependencies()
        except ImportError as exc:
            raise RuntimeError(
                'Install TuRBO with: python -m pip install -e ".[turbo]"'
            ) from exc

        self.lib["MaxPosteriorSampling"] = MaxPosteriorSampling
        self.np = self.lib["np"]
        self.torch = self.lib["torch"]
        self.Sobol = Sobol
        if problem.dimension > self.Sobol.MAXDIM:
            raise ValueError(
                f"TuRBO Sobol candidates support at most {self.Sobol.MAXDIM} variables"
            )
        np = self.np
        self.problem = problem
        self.initial = list(problem.validate_design(initial))
        self.lower = np.asarray(problem.lower_bounds, dtype=float)
        self.span = np.asarray(problem.upper_bounds, dtype=float) - self.lower
        if not np.all(np.isfinite(self.span)) or np.any(self.span <= 0):
            raise ValueError("TuRBO requires finite, nonzero real-variable bounds")
        self.repair = CandidateRepair(problem)
        self.repair.check_initial(self.initial)
        self.rng = np.random.RandomState(seed)
        self.restarts = 0
        self.seen = []
        self.initialized = False
        self.pending = None
        self.proposal_metadata = None
        self._start_region()

    def _start_region(self):
        self.state = TrustRegionState(self.problem.dimension, settings=self.settings)
        self.x, self.y = [], []
        self.model = self.acquisition = None
        count = self.settings["initial_points"]
        if self.restarts == 0:
            count -= 1  # The baseline counts toward the first region's warmup.
        self.warmup = self._latin(count)
        self.warmup_index = 0
        self._diagnostics()

    def _latin(self, count):
        return (
            self.np.column_stack(
                [self.rng.permutation(count) for _ in range(self.problem.dimension)]
            )
            + self.rng.random_sample((count, self.problem.dimension))
        ) / count

    def _diagnostics(self):
        self.diagnostics = dict(
            turbo_state=dict(
                restarts=self.restarts,
                length=self.state.length,
                successes=self.state.successes,
                failures=self.state.failures,
                restart_required=self.state.restart_required,
                local_evaluations=len(self.y),
                local_best=self.state.best,
            )
        )

    def _record_evaluation(self, x, result, *, adapt):
        value = result["objective"]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError(
                "TuRBO requires a finite scalar objective or explicit finite failure penalty"
            )
        point = (
            (self.np.asarray(self.problem.validate_design(x)) - self.lower) / self.span
        ).tolist()
        self.x.append(point)
        self.y.append(float(value))
        self.seen.append(point)
        self.state.update_state(float(value), adapt=adapt)
        self._diagnostics()

    def initialize(self, x, result):
        if self.initialized or list(x) != self.initial:
            raise ValueError("TuRBO must be initialized once with its baseline design")
        self._record_evaluation(x, result, adapt=False)
        self.initialized = True

    def _novel(self, candidates):
        mask = self.np.ones(len(candidates), dtype=bool)
        for point in self.seen:
            mask &= self.np.max(self.np.abs(candidates - point), axis=1) > 1e-9
        return mask

    def _restart(self):
        self.restarts += 1
        self._start_region()

    def _fit(self):
        # Bound the data before Standardize computes its variance, even with
        # very large finite CFD penalties. Region state keeps the raw losses.
        scale = max(map(abs, self.y)) or 1.0
        targets = [-value / scale for value in self.y]
        self.model = fit_single_task_gp(self.lib, self.settings, self.x, targets)

    def _candidates(self):
        np = self.np
        dimension, count = self.problem.dimension, self.settings["candidates"]
        center = np.asarray(self.x[int(np.argmin(self.y))])
        lengths = (
            self.model.covar_module.base_kernel.lengthscale.detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )
        weights = lengths / np.exp(np.mean(np.log(lengths)))
        lower = np.clip(center - 0.5 * self.state.length * weights, 0.0, 1.0)
        upper = np.clip(center + 0.5 * self.state.length * weights, 0.0, 1.0)
        engine = self.Sobol(
            d=dimension, scramble=True, seed=int(self.rng.randint(2**31))
        )
        perturbations = (
            lower
            + (upper - lower) * engine.random_base2((count - 1).bit_length())[:count]
        )
        mask = (
            self.rng.random_sample((count, dimension))
            < self.settings["perturb_probability"]
        )
        empty = np.flatnonzero(~mask.any(axis=1))
        mask[empty, self.rng.randint(dimension, size=len(empty))] = True
        originals = np.where(mask, perturbations, center)
        pool = self.repair.apply(originals, anchor=lower)
        novel = self._novel(pool)
        pool, originals = pool[novel], originals[novel]
        unique = self.repair.distinct(pool)
        self.candidate_originals = originals[unique]
        self.candidate_anchor = lower
        return pool[unique]

    def _model_proposal(self):
        torch = self.torch
        with (
            seeded_torch(torch, self.rng, self.settings["torch_threads"]),
            self.lib["gpytorch"].settings.max_cholesky_size(math.inf),
        ):
            self._fit()
            pool = self._candidates()
            if not len(pool):
                return None
            self.acquisition = self.lib["MaxPosteriorSampling"](
                model=self.model, replacement=False
            )
            with torch.no_grad():
                selected = self.acquisition(torch.from_numpy(pool), num_samples=1)
            # BoTorch gathers an exact row. Pair it with its pre-repair design
            # so journal replay verifies the proposal as well as the evaluation.
            point = selected[0].numpy()
            index = self.np.flatnonzero(self.np.all(pool == point, axis=1))[0]
            return point, self.candidate_originals[index]

    def ask(self):
        if not self.initialized:
            raise RuntimeError("Initialize TuRBO with the baseline before ask")
        if self.pending is not None:
            raise RuntimeError(
                "tell must complete the previous TuRBO evaluation before ask"
            )
        if self.state.restart_required:
            self._restart()
        self.pending_adapt = self.warmup_index >= len(self.warmup)
        anchor = None
        if not self.pending_adapt:
            proposed = self.warmup[self.warmup_index]
            for _ in range(1000):
                point = self.repair.apply(self.np.asarray([proposed]))[0]
                if self._novel(self.np.asarray([point]))[0]:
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
            anchor = self.candidate_anchor
        design = self.np.clip(
            self.lower + self.span * point, self.lower, self.lower + self.span
        ).tolist()
        self.pending = [design]
        self.proposal_metadata = self.repair.metadata(proposed, point, anchor=anchor)
        return [list(design)]

    def tell(self, designs, results):
        if self.pending is None or designs != self.pending or len(results) != 1:
            raise ValueError("TuRBO feedback must match the pending design")
        self._record_evaluation(designs[0], results[0], adapt=self.pending_adapt)
        if not self.pending_adapt:
            self.warmup_index += 1
        self.pending = None
