"""Shared constrained BO observations, models, and deterministic ask/tell.

Algorithm-specific acquisitions and state live in the scbo and qnei packages.
Legacy class imports are resolved lazily through this module.
"""

from contextlib import contextmanager
import math
from numbers import Real

from ._botorch import fit_single_task_gp, gp_dependencies, seeded_torch
from .samplers import Sampler

CONSTRAINED_METHODS = ("scbo", "qnei", "furbo")
FEASIBILITY_TOLERANCE = 1e-12

__all__ = [
    "CONSTRAINED_METHODS",
    "FEASIBILITY_TOLERANCE",
    "constrained_settings",
    "validate_scbo_options",
    "dependencies",
    "best_index",
    "ConstrainedBayesianSampler",
    "SCBOState",
    "SCBOSampler",
    "QNoisyConstrainedEISampler",
]


def constrained_settings(
    method,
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
    """Dispatch to algorithm-owned settings without importing optional libraries."""
    scbo_options = validate_scbo_options(
        method,
        scbo_length_initial=scbo_length_initial,
        scbo_length_min=scbo_length_min,
        scbo_length_max=scbo_length_max,
        scbo_failure_tolerance=scbo_failure_tolerance,
    )
    if method == "scbo":
        from .scbo.settings import scbo_settings as settings
    elif method == "qnei":
        from .qnei.settings import qnei_settings as settings
    elif method == "furbo":
        from .furbo import furbo_settings

        return furbo_settings(initial_points, candidates, batch_size, mc_samples)
    else:
        raise ValueError("Unknown constrained Bayesian optimizer")
    return settings(initial_points, candidates, batch_size, mc_samples, **scbo_options)


def validate_scbo_options(
    method,
    *,
    scbo_length_initial=None,
    scbo_length_min=None,
    scbo_length_max=None,
    scbo_failure_tolerance=None,
):
    """Validate opt-in SCBO controls without changing native option manifests."""
    options = dict(
        scbo_length_initial=scbo_length_initial,
        scbo_length_min=scbo_length_min,
        scbo_length_max=scbo_length_max,
        scbo_failure_tolerance=scbo_failure_tolerance,
    )
    supplied = {key: value for key, value in options.items() if value is not None}
    if method != "scbo":
        if supplied:
            raise ValueError('SCBO trust-region controls require optimizer="scbo"')
        return supplied
    defaults = dict(
        scbo_length_initial=0.8, scbo_length_min=2.0**-7, scbo_length_max=1.6
    )
    lengths = {key: supplied.get(key, value) for key, value in defaults.items()}
    if any(not _finite(value) or value <= 0 for value in lengths.values()):
        raise ValueError("SCBO trust-region lengths must be positive finite numbers")
    if (
        not lengths["scbo_length_min"]
        <= lengths["scbo_length_initial"]
        <= lengths["scbo_length_max"]
    ):
        raise ValueError(
            "SCBO lengths must satisfy length_min <= length_initial <= length_max"
        )
    if scbo_failure_tolerance is not None and (
        type(scbo_failure_tolerance) is not int or scbo_failure_tolerance < 1
    ):
        raise ValueError("scbo_failure_tolerance must be a positive integer or None")
    return supplied


def _common_constrained_settings(
    initial_points=10, candidates=2048, batch_size=4, mc_samples=128
):
    """Validate shared controls and retain the established manifest key schema."""
    if type(initial_points) is not int or initial_points < 2:
        raise ValueError(
            "cbo_initial_points must be an integer >= 2, including baseline"
        )
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("cbo_batch_size must be a positive integer")
    if type(candidates) is not int or candidates < max(16, batch_size):
        raise ValueError("cbo_candidates must be an integer >= max(16, cbo_batch_size)")
    if type(mc_samples) is not int or mc_samples < 16 or mc_samples & (mc_samples - 1):
        raise ValueError("cbo_mc_samples must be a power of two >= 16")
    return dict(
        initial_points=initial_points,
        candidates=candidates,
        batch_size=batch_size,
        mc_samples=mc_samples,
        device="cpu",
        dtype="float64",
        torch_threads=1,
        initialization="baseline plus scrambled Sobol; extra Sobol attempts until two objective/constraint observations",
        input_scaling="unit box",
        outcome_transform="Standardize independently per GP",
        objective_source="unpenalized physical result.objective, minimized",
        objective_transform="negate physical objective for BoTorch maximization",
        constraint_source="declared named constraints, each modeled independently",
        feasibility_tolerance=FEASIBILITY_TOLERANCE,
        candidate_repair=None,
        failed_observations="exclude objective; retain only supplied finite declared constraints; never impute missing outputs",
        duplicate_policy="exclude all attempted designs, including failures, and duplicates within a batch",
        model="independent SingleTaskGP objective and constraint models",
        kernel=None,
        lengthscale_bounds=None,
        noise_bounds=None,
        perturbation_probability=None,
        noise="learned Gaussian observation noise",
        fit_maxiter=100,
        acquisition=None,
        acquisition_search=None,
        acquisition_restarts=10,
        acquisition_maxiter=200,
        acquisition_batch_limit=5,
        acquisition_chunk_size=32,
        constraint_eta=0.001,
        duplicate_fallback=None,
        max_cholesky_size=512,
        max_root_decomposition_size=200,
        length_initial=None,
        length_min=None,
        length_max=None,
        success_tolerance=None,
        failure_tolerance=None,
        improvement_threshold=None,
        restart=None,
    )


def dependencies():
    """Keep package import, discovery, and planning free of optional imports."""
    try:
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.acquisition.objective import GenericMCObjective
        from botorch.generation.sampling import ConstrainedMaxPosteriorSampling
        from botorch.models import ModelListGP
        from botorch.optim import optimize_acqf, optimize_acqf_discrete
        from botorch.sampling.normal import SobolQMCNormalSampler

        return gp_dependencies() | locals()
    except ImportError as exc:
        raise RuntimeError(
            'Install constrained BO with: python -m pip install -e ".[cbo]"'
        ) from exc


def _finite(value):
    return (
        not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)
    )


def _violation(constraints):
    return sum(max(float(value) - FEASIBILITY_TOLERANCE, 0.0) for value in constraints)


def best_index(values, constraints):
    """Prefer the best feasible objective, otherwise least total violation."""
    if not values or len(values) != len(constraints):
        raise ValueError(
            "Provide nonempty matching objective and constraint observations"
        )
    return min(
        range(len(values)),
        key=lambda i: (
            _violation(constraints[i]) > 0,
            _violation(constraints[i]),
            values[i],
        ),
    )


class ConstrainedBayesianSampler(Sampler):
    """Common real-valued constrained observations and deterministic batches."""

    method = None

    def __init__(
        self,
        problem,
        *,
        seed,
        initial,
        population=4,
        sigma=0.1,
        cbo_initial_points=10,
        cbo_candidates=2048,
        cbo_batch_size=4,
        cbo_mc_samples=128,
        scbo_length_initial=None,
        scbo_length_min=None,
        scbo_length_max=None,
        scbo_failure_tolerance=None,
    ):
        self.settings = constrained_settings(
            self.method,
            cbo_initial_points,
            cbo_candidates,
            cbo_batch_size,
            cbo_mc_samples,
            scbo_length_initial=scbo_length_initial,
            scbo_length_min=scbo_length_min,
            scbo_length_max=scbo_length_max,
            scbo_failure_tolerance=scbo_failure_tolerance,
        )
        if getattr(problem, "variable_type", "real") != "real":
            raise ValueError("Constrained BO supports real variables only")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Constrained BO seed must be an integer in [0, 2**32)")
        names = getattr(problem, "constraint_names", None)
        if (
            not isinstance(names, (list, tuple))
            or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "Constrained BO requires declared nonempty problem.constraint_names"
            )
        self.constraint_names = tuple(names)
        self.objective_name = getattr(problem, "constrained_objective", "objective")
        self.lib = dependencies()
        self.np, self.torch = self.lib["np"], self.lib["torch"]
        np = self.np
        self.problem, self.initial = problem, list(problem.validate_design(initial))
        self.lower = np.asarray(problem.lower_bounds, dtype=float)
        self.span = np.asarray(problem.upper_bounds, dtype=float) - self.lower
        if not np.all(np.isfinite(self.span)) or np.any(self.span <= 0):
            raise ValueError("Constrained BO requires finite nonzero bounds")
        if problem.dimension > self.torch.quasirandom.SobolEngine.MAXDIM:
            raise ValueError(
                "Constrained BO dimension exceeds the Sobol generator limit"
            )
        self.rng = np.random.RandomState(seed)
        self.seen = []
        self.total_valid = 0
        self.restarts = self.generation = 0
        self.generation = 1
        self.pending = None
        self.initialized = False
        self._warm_started = self._has_asked = False
        self.model = self.objective_model = self.acquisition = None
        self.constraint_models = []
        self.acquisition_fallbacks = 0
        self._reset_local()

    def _make_state(self):
        return None

    def _reset_local(self):
        self.x, self.y, self.constraints = [], [], []
        self.constraint_x = {name: [] for name in self.constraint_names}
        self.constraint_y = {name: [] for name in self.constraint_names}
        self.local_attempts = 0
        self.state = self._make_state()
        self.model = self.objective_model = self.acquisition = None
        self.constraint_models = []

    def _parse(self, result):
        if not isinstance(result, dict):
            raise ValueError("Constrained BO feedback must be evaluation dictionaries")
        invalid = result.get("status") in ("failed", "penalized") or not result.get(
            "metadata", {}
        ).get("valid_cfd", True)
        constraints = result.get("constraints", {})
        if (
            not isinstance(constraints, dict)
            or set(constraints) - set(self.constraint_names)
            or any(not _finite(value) for value in constraints.values())
        ):
            raise ValueError(
                "Constrained BO requires finite declared named constraints"
            )
        if not invalid:
            if set(constraints) != set(self.constraint_names):
                raise ValueError(
                    "Successful constrained observations must contain every declared constraint"
                )
            if not _finite(result.get("objective")):
                raise ValueError(
                    "Constrained BO requires a finite physical scalar objective"
                )
            if (
                not result.get("feasible", True)
                and _violation(constraints.values()) == 0
            ):
                raise ValueError(
                    "Infeasibility must be represented by the declared constraints"
                )
        return (
            not invalid,
            None if invalid else float(result["objective"]),
            {k: float(v) for k, v in constraints.items()},
        )

    def _record(self, x, observation):
        valid, value, constraints = observation
        point = ((self.np.asarray(x) - self.lower) / self.span).tolist()
        self.seen.append(point)
        self.local_attempts += 1
        for name, residual in constraints.items():
            self.constraint_x[name].append(list(point))
            self.constraint_y[name].append(residual)
        if valid:
            self.x.append(point)
            self.y.append(value)
            self.constraints.append(
                [constraints[name] for name in self.constraint_names]
            )
            self.total_valid += 1

    def initialize(self, x, result):
        if self.initialized or list(x) != self.initial:
            raise ValueError(
                "Initialize constrained BO once with its declared baseline"
            )
        parsed = self._parse(result)
        self._record(self.initial, parsed)
        if self.state is not None and parsed[0]:
            self.state.observe(self.y, self.constraints, adapt=False)
        self.initialized = True

    def warm_start(self, designs, results):
        """Consume an evaluated shared prefix once, before proposing candidates."""
        if (
            not self.initialized
            or self._warm_started
            or self._has_asked
            or self.pending is not None
        ):
            raise RuntimeError(
                "Warm-start constrained BO once after its baseline and before ask"
            )
        if len(designs) != len(results):
            raise ValueError(
                "Warm-start designs and results must have matching lengths"
            )
        points = [list(self.problem.validate_design(x)) for x in designs]
        parsed = [self._parse(result) for result in results]
        for point, observation in zip(points, parsed):
            self._record(point, observation)
        if self.state is not None:
            valid = [item for item in parsed if item[0]]
            self.state.observe(
                [item[1] for item in valid],
                [[item[2][name] for name in self.constraint_names] for item in valid],
                adapt=False,
            )
        self._warm_started = True

    def _novel(self, candidates, extra=()):
        mask = self.np.ones(len(candidates), dtype=bool)
        for previous in [*self.seen, *extra]:
            mask &= self.np.max(self.np.abs(candidates - previous), axis=1) > 1e-9
        return mask

    def _sobol(self, count):
        engine = self.torch.quasirandom.SobolEngine(
            self.problem.dimension, scramble=True, seed=int(self.rng.randint(2**31))
        )
        return engine.draw(count, dtype=self.torch.double).cpu().numpy()

    def _initial_batch(self, count):
        selected = []
        for _ in range(100):
            pool = self._sobol(max(8, count * 2))
            for point in pool[self._novel(pool, selected)]:
                selected.append(point.tolist())
                if len(selected) == count:
                    return self.np.asarray(selected)
        return self.np.asarray(selected).reshape(-1, self.problem.dimension)

    def _ready(self):
        return (
            len(self.x) >= 2
            and all(len(self.constraint_x[name]) >= 2 for name in self.constraint_names)
            and self.local_attempts >= self.settings["initial_points"]
        )

    @contextmanager
    def _torch_context(self):
        gpytorch = self.lib["gpytorch"]
        with (
            seeded_torch(self.torch, self.rng, self.settings["torch_threads"]),
            gpytorch.settings.max_cholesky_size(self.settings["max_cholesky_size"]),
            gpytorch.settings.max_root_decomposition_size(
                self.settings["max_root_decomposition_size"]
            ),
        ):
            yield

    def _gp(self, x, y):
        return fit_single_task_gp(self.lib, self.settings, x, y)

    def _fit(self):
        self.objective_model = self._gp(self.x, [-value for value in self.y])
        self.constraint_models = [
            self._gp(
                self.constraint_x[name],
                [value - FEASIBILITY_TOLERANCE for value in self.constraint_y[name]],
            )
            for name in self.constraint_names
        ]
        self.model = self.lib["ModelListGP"](
            self.objective_model, *self.constraint_models
        )
        self.model.eval()

    def _model_batch(self):
        raise NotImplementedError

    def _state_diagnostics(self):
        return {}

    @property
    def diagnostics(self):
        result = dict(
            cbo_method=self.method,
            cbo_objective_name=self.objective_name,
            cbo_constraint_names=list(self.constraint_names),
            cbo_attempts=len(self.seen),
            cbo_valid_observations=self.total_valid,
            cbo_excluded_objectives=len(self.seen) - self.total_valid,
            cbo_local_observations=len(self.x),
            cbo_constraint_observations={
                name: len(self.constraint_x[name]) for name in self.constraint_names
            },
            cbo_acquisition_fallbacks=self.acquisition_fallbacks,
        )
        result.update(self._state_diagnostics())
        return result

    def ask(self):
        if not self.initialized or self.pending is not None:
            raise RuntimeError(
                "Initialize constrained BO and tell the complete pending batch before ask"
            )
        self._has_asked = True
        if self.state is not None and self.state.restart_required:
            self.restarts += 1
            self._reset_local()
        self._pending_adapt = self._ready()
        if self._pending_adapt:
            with self._torch_context():
                self._fit()
                points = self._model_batch()
        else:
            remaining = max(1, self.settings["initial_points"] - self.local_attempts)
            count = (
                min(self.settings["batch_size"], remaining)
                if self.local_attempts < self.settings["initial_points"]
                else self.settings["batch_size"]
            )
            points = self._initial_batch(count)
        if not len(points):
            self.stop_reason = "no_new_design_found"
            return []
        designs = self.np.clip(
            self.lower + self.span * points, self.lower, self.lower + self.span
        ).tolist()
        self.pending = [list(x) for x in designs]
        self.batch_proposal_metadata = [
            dict(
                constrained_bo=dict(
                    method=self.method,
                    phase="acquisition" if self._pending_adapt else "initialization",
                    batch_size=len(designs),
                    batch_index=index,
                    **self.diagnostics,
                )
            )
            for index in range(len(designs))
        ]
        return designs

    def tell(self, designs, results):
        if (
            self.pending is None
            or designs != self.pending
            or len(results) != len(designs)
        ):
            raise ValueError(
                "Constrained BO feedback must match the complete pending batch"
            )
        parsed = [self._parse(result) for result in results]
        for x, observation in zip(designs, parsed):
            self._record(x, observation)
        if self.state is not None:
            valid = [item for item in parsed if item[0]]
            self.state.observe(
                [item[1] for item in valid],
                [[item[2][name] for name in self.constraint_names] for item in valid],
                adapt=self._pending_adapt,
            )
        self.pending = None
        self.generation += 1


def __getattr__(name):
    """Keep legacy named imports identical to the canonical package classes."""
    if name == "SCBOSampler":
        from .scbo.sampler import SCBOSampler

        return SCBOSampler
    if name == "SCBOState":
        from .scbo.state import SCBOState

        return SCBOState
    if name == "QNoisyConstrainedEISampler":
        from .qnei.sampler import QNoisyConstrainedEISampler

        return QNoisyConstrainedEISampler
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
