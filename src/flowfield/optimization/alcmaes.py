"""Pycma augmented-Lagrangian constraint handling through evaluated ask/tell.

The 2016 single-linear-constraint paper by Atamna, Auger and Hansen motivates
this method. This adapter uses pycma's newer AugmentedLagrangian algorithm 0
(the implementation cites Atamna et al., FOGA 2017), with the evaluated-best
update used by ConstrainedFitnessAL(which='best'). It does not reproduce the
2016 paper's MSR step-size adaptation or its extra distribution-mean evaluations.
Multiple nonlinear inequalities are supported by the native pycma handler.
"""

import math
from numbers import Real

from .samplers import Sampler

FEASIBILITY_TOLERANCE = 1e-12


def alcmaes_settings(problem, population=4, sigma=0.1):
    if type(population) is not int or population < 4:
        raise ValueError("AL-CMA-ES population must be an integer >= 4")
    if (
        isinstance(sigma, bool)
        or not isinstance(sigma, Real)
        or not math.isfinite(sigma)
        or not 0 < sigma <= 0.5
    ):
        raise ValueError("AL-CMA-ES sigma must be a finite number in (0, 0.5]")
    diagonal = problem.dimension > 100
    return dict(
        implementation="pycma CMAEvolutionStrategy + AugmentedLagrangian",
        algorithm_label="Sep-AL-CMA-ES" if diagonal else "AL-CMA-ES",
        population=population,
        sigma_normalized=float(sigma),
        diagonal=diagonal,
        coordinate_system="normalized bounds [0,1]",
        boundary_handling="pycma BoundTransform",
        al_algorithm=0,
        al_reference="native pycma variant of Atamna et al. FOGA 2017; motivated by PPSN 2016",
        al_initialization="native set_coefficients on valid observations; baseline included once; require at least two observations",
        al_constant_objective_initialization="if calibration objectives are exactly equal, initialize only violated constraints with zero mu (native effective uninitialized condition): lambda=0, mu=max(float64 tiny, (1/max(maxabs(g),1e-12))**2); mark initialized and retain native adaptation",
        al_update="after ranking with frozen coefficients, initialize coefficients and update for the next generation",
        al_representative="evaluated valid generation member minimizing its frozen augmented objective; stable first tie",
        al_fitness="raw objective + sum(native inequality augmented Lagrangian terms)",
        cma_fitness="dense ranks of augmented objectives; failed evaluations tie strictly after every valid point",
        failure_policy="failed objectives and all their constraints excluded from AL; no imputed constraint values",
        baseline="observed once outside the CMA population; feasible incumbent and first coefficient initialization data",
        feasibility_tolerance=FEASIBILITY_TOLERANCE,
        constraint_transform="none; raw declared g(x) <= 0 residuals",
        reporting="raw feasible incumbent, separate from changing augmented fitness",
        cma_step_size_adaptation="native pycma cumulative step-size adaptation",
        cma_mirrors=0,
        cma_function_stopping=False,
        rng="private numpy.random.RandomState; pycma seed=NaN",
        candidate_repair=None,
        additional_objective_evaluations=0,
        duplicate_policy="allow repeated evaluation designs",
        logging=False,
    )


def _finite(value):
    return (
        not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)
    )


class AugmentedLagrangianCMAESSampler(Sampler):
    """Full-generation AL-CMA-ES without hidden evaluations or candidate repair."""

    def __init__(self, problem, *, seed, initial, population=4, sigma=0.1):
        self.settings = alcmaes_settings(problem, population, sigma)
        if getattr(problem, "variable_type", "real") != "real":
            raise ValueError("AL-CMA-ES supports real variables only")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("AL-CMA-ES seed must be an integer in [0, 2**32)")
        names = getattr(problem, "constraint_names", None)
        if (
            not isinstance(names, (list, tuple))
            or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "AL-CMA-ES requires nonempty declared problem.constraint_names"
            )
        try:
            import cma
            import numpy as np
            from cma.constraints_handler import AugmentedLagrangian
        except ImportError as exc:
            raise RuntimeError(
                'Install AL-CMA-ES with: python -m pip install -e ".[optim]"'
            ) from exc

        class QuietAugmentedLagrangian(AugmentedLagrangian):
            def _init_(self):
                # The native constructor creates logger directories before a
                # caller can set logging=0. Disable logging at its setup hook.
                self.logging = 0
                super()._init_()

        self.np, self.problem = np, problem
        self.constraint_names = tuple(names)
        self.initial = list(problem.validate_design(initial))
        self.lower = np.asarray(problem.lower_bounds, dtype=float)
        self.span = np.asarray(problem.upper_bounds, dtype=float) - self.lower
        if not np.all(np.isfinite(self.span)) or np.any(self.span <= 0):
            raise ValueError("AL-CMA-ES requires finite nonzero bounds")
        self.rng = np.random.RandomState(seed)
        self._cma_class = cma.CMAEvolutionStrategy
        self.es = self._new_cma(self.initial)
        self.al = QuietAugmentedLagrangian(problem.dimension)
        self.al.set_algorithm(self.settings["al_algorithm"])
        self.pending = self.designs = None
        self.initialized = False
        self._warm_started = self._has_asked = False
        self.generation = 1
        self.attempts = self.valid_observations = self.al_updates = 0
        self.constant_objective_initializations = 0
        self.best_feasible = None
        self.last_augmented_values = []
        self.last_cma_fitness = []
        self.last_representative = None
        self._initialization_data = []
        self._coefficient_initialization_started = False
        self._cma_stop = {}

    def _new_cma(self, center):
        normalized = (self.np.asarray(center) - self.lower) / self.span
        return self._cma_class(
            normalized.tolist(),
            self.settings["sigma_normalized"],
            dict(
                bounds=[0, 1],
                popsize=self.settings["population"],
                CMA_diagonal=self.settings["diagonal"],
                CMA_mirrors=0,
                randn=self.rng.randn,
                seed=float("nan"),
                # The AL fitness changes between generations. Absolute fitness and
                # flat-fitness stopping are inappropriate, including failed batches.
                tolfun=0,
                tolfunhist=0,
                tolfunrel=0,
                tolstagnation=0,
                tolflatfitness=float("inf"),
                verbose=-9,
                verb_log=0,
                verb_disp=0,
            ),
        )

    def _parse(self, result):
        if not isinstance(result, dict):
            raise ValueError("AL-CMA-ES feedback must be evaluation dictionaries")
        metadata = result.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("AL-CMA-ES metadata must be a dictionary")
        invalid = result.get("status") in ("failed", "penalized") or not metadata.get(
            "valid_cfd", True
        )
        constraints = result.get("constraints", {})
        if (
            not isinstance(constraints, dict)
            or set(constraints) - set(self.constraint_names)
            or any(not _finite(value) for value in constraints.values())
        ):
            raise ValueError("AL-CMA-ES requires finite declared named constraints")
        if invalid:
            return None
        if set(constraints) != set(self.constraint_names) or not _finite(
            result.get("objective")
        ):
            raise ValueError(
                "Successful AL-CMA-ES feedback requires a finite objective and every declared constraint"
            )
        residuals = [float(constraints[name]) for name in self.constraint_names]
        if not result.get("feasible", True) and all(
            g <= FEASIBILITY_TOLERANCE for g in residuals
        ):
            raise ValueError(
                "Infeasibility must be represented by declared constraints"
            )
        return float(result["objective"]), residuals

    def _record(self, x, observation):
        self.attempts += 1
        if observation is None:
            return
        self.valid_observations += 1
        value, residuals = observation
        if all(g <= FEASIBILITY_TOLERANCE for g in residuals) and (
            self.best_feasible is None or value < self.best_feasible["objective"]
        ):
            self.best_feasible = dict(
                x=list(x),
                objective=value,
                constraints=dict(zip(self.constraint_names, residuals)),
            )

    def initialize(self, x, result):
        if self.initialized or list(x) != self.initial:
            raise ValueError("Initialize AL-CMA-ES once with its declared baseline")
        observation = self._parse(result)
        self._baseline_observation = observation
        self._record(self.initial, observation)
        if observation is not None:
            self._initialization_data.append(observation)
        self.initialized = True

    def warm_start(self, designs, results):
        """Calibrate AL and center CMA using only the evaluated shared prefix."""
        if (
            not self.initialized
            or self._warm_started
            or self._has_asked
            or self.pending is not None
        ):
            raise RuntimeError(
                "Warm-start AL-CMA-ES once after its baseline and before ask"
            )
        if len(designs) != len(results):
            raise ValueError(
                "Warm-start designs and results must have matching lengths"
            )
        points = [list(self.problem.validate_design(x)) for x in designs]
        parsed = [self._parse(result) for result in results]
        observations = [
            (self.initial, self._baseline_observation),
            *zip(points, parsed),
        ]
        valid = [
            (point, observation)
            for point, observation in observations
            if observation is not None
        ]

        def rank(item):
            value, residuals = item[1]
            violation = sum(max(g - FEASIBILITY_TOLERANCE, 0.0) for g in residuals)
            return violation > 0.0, violation, value

        center = min(valid, key=rank)[0] if valid else self.initial
        # Rebuilding at the selected center performs no CMA update. Preserve
        # the private stream even if a future native constructor consumes RNG.
        rng_state = self.rng.get_state()
        try:
            strategy = self._new_cma(center)
        finally:
            self.rng.set_state(rng_state)
        initialization = self._initialization_data + [
            item for item in parsed if item is not None
        ]
        if len(initialization) >= 2:
            self.al.set_coefficients(
                [item[0] for item in initialization],
                [item[1] for item in initialization],
            )
            self._initialize_constant_objective(initialization)
            self._coefficient_initialization_started = True
            self._initialization_data = []
        else:
            self._initialization_data = initialization
        for point, observation in zip(points, parsed):
            self._record(point, observation)
        self.es = strategy
        self._warm_started = True

    @property
    def diagnostics(self):
        return dict(
            alcmaes_algorithm=self.settings["algorithm_label"],
            alcmaes_attempts=self.attempts,
            alcmaes_valid_observations=self.valid_observations,
            alcmaes_excluded_observations=self.attempts - self.valid_observations,
            alcmaes_updates=self.al_updates,
            alcmaes_constant_objective_initializations=self.constant_objective_initializations,
            alcmaes_lambda=None if self.al.lam is None else self.al.lam.tolist(),
            alcmaes_mu=None if self.al.mu is None else self.al.mu.tolist(),
            alcmaes_coefficients_initialized=bool(self.al.is_initialized),
            alcmaes_last_representative=self.last_representative,
            alcmaes_best_feasible_objective=(
                None if self.best_feasible is None else self.best_feasible["objective"]
            ),
            cma_stop=self._cma_stop,
        )

    def ask(self):
        if not self.initialized or self.pending is not None:
            raise RuntimeError(
                "Initialize AL-CMA-ES and tell the complete pending batch before ask"
            )
        self._has_asked = True
        stopped = self.es.stop()
        if stopped:
            self.stop_reason = "cma_termination"
            self._cma_stop = {str(key): str(value) for key, value in stopped.items()}
            return []
        self.pending = self.es.ask()
        self.generation = int(self.es.countiter) + 1
        self.designs = [
            np_row.tolist()
            for np_row in self.np.clip(
                self.lower + self.span * self.np.asarray(self.pending),
                self.lower,
                self.lower + self.span,
            )
        ]
        self.batch_proposal_metadata = [
            dict(
                augmented_lagrangian=dict(
                    algorithm=self.settings["algorithm_label"],
                    batch_index=index,
                    population_size=len(self.designs),
                    **self.diagnostics,
                )
            )
            for index in range(len(self.designs))
        ]
        return [list(row) for row in self.designs]

    def _initialize_constant_objective(self, observations):
        """Handle native zero-IQR coefficient initialization without altering data.

        Pycma's calibration gives lambda=mu=0 for an exactly constant objective.
        Only violated constraints with a zero coefficient need a positive
        initial quadratic coefficient. Subsequent adaptation remains native.
        """
        values = [item[0] for item in observations]
        if not values or min(values) != max(values) or self.al.mu is None:
            return
        residuals = self.np.asarray([item[1] for item in observations])
        for index in range(len(self.constraint_names)):
            # Native calibration can mark a zero coefficient initialized when
            # feasibility is mixed. Its own set_coefficients/count_initialized
            # nevertheless treat mu==0 as not effectively initialized.
            if self.al.mu[index] != 0.0 or not self.np.any(
                residuals[:, index] > FEASIBILITY_TOLERANCE
            ):
                continue
            scale = max(float(self.np.max(self.np.abs(residuals[:, index]))), 1e-12)
            # Divide before squaring to avoid overflow for very large scales;
            # the lower bound keeps underflow from disabling the coefficient.
            self.al.mu[index] = max(self.np.finfo(float).tiny, (1.0 / scale) ** 2)
            self.al.lam[index] = 0.0
            self.al._initialized[index] = True
            self.constant_objective_initializations += 1

    def tell(self, designs, results):
        if (
            self.pending is None
            or designs != self.designs
            or len(results) != len(designs)
        ):
            raise ValueError("AL-CMA-ES feedback must match the complete pending batch")
        # A malformed later result must not alter CMA, coefficient history, or
        # incumbents. Parse every result before calling the stateful AL object.
        parsed = [self._parse(result) for result in results]
        valid = [index for index, result in enumerate(parsed) if result is not None]
        augmented = [None] * len(parsed)
        for index in valid:
            value, residuals = parsed[index]
            augmented[index] = float(value + sum(self.al(residuals)))
            if not math.isfinite(augmented[index]):
                raise ValueError(
                    "Nonfinite augmented fitness from finite physical observations"
                )
        # CMA is rank-based. Dense ranks retain exact AL ordering and ties and
        # guarantee finite failure fitness, even near floating-point limits.
        levels = sorted({augmented[index] for index in valid})
        ranks = {value: float(index) for index, value in enumerate(levels)}
        fitness = [
            float(len(levels)) if value is None else ranks[value] for value in augmented
        ]
        representative = (
            min(valid, key=lambda index: augmented[index]) if valid else None
        )
        self.es.tell(self.pending, fitness)
        if valid:
            observations = [parsed[index] for index in valid]
            if not self._coefficient_initialization_started:
                self._initialization_data.extend(observations)
                initialization = self._initialization_data
            else:
                initialization = observations
            if len(initialization) >= 2:
                self.al.set_coefficients(
                    [item[0] for item in initialization],
                    [item[1] for item in initialization],
                )
                self._initialize_constant_objective(initialization)
                self._coefficient_initialization_started = True
                self._initialization_data = []
            if self.al.lam is not None:
                value, residuals = parsed[representative]
                self.al.update(value, residuals)
                self.al_updates += 1
        for x, observation in zip(designs, parsed):
            self._record(x, observation)
        self.last_augmented_values, self.last_cma_fitness = augmented, fitness
        self.last_representative = representative
        self.pending = self.designs = None
        self.generation = int(self.es.countiter) + 1


ALCMAESSampler = AugmentedLagrangianCMAESSampler
