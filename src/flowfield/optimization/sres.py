"""Runarsson and Yao's original (2000) stochastic-ranking evolution strategy.

Reference: https://faculty.csu.edu.cn/_tsf/00/65/AriuAjbIFJzy.pdf, Fig. 1 and
equations 13--15. Strategy parameters alone undergo intermediate recombination;
there is no ISRES differential variation or exponential smoothing. Population
and initial step size are FlowField budget controls, not the paper's protocol.
"""

from dataclasses import dataclass
import math
from numbers import Real
import random

from .samplers import Sampler


def _finite(value):
    return (
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    )


def sres_settings(problem, population=4, sigma=0.1):
    """All choices affecting proposals, selection and deterministic replay."""
    if getattr(problem, "variable_type", "real") != "real":
        raise ValueError("SRES supports real variables only")
    if type(population) is not int or population < 4:
        raise ValueError("SRES population must be an integer of at least 4")
    if not _finite(sigma) or not 0 < sigma <= 0.5:
        raise ValueError(
            "SRES sigma must be finite and in (0, 0.5] normalized coordinates"
        )
    dimension = problem.dimension
    names = getattr(problem, "constraint_names", ())
    if (
        not isinstance(names, (list, tuple))
        or any(not isinstance(n, str) or not n for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("SRES constraint_names must contain distinct nonempty names")
    if getattr(problem, "requires_constraint_handling", False) and not names:
        raise ValueError("Constrained SRES problems must declare constraint_names")
    return dict(
        strategy="original Runarsson-Yao 2000 SRES",
        offspring=population,
        parents=max(1, 3 * population // 20),
        parent_fraction=0.15,
        parent_count_rule="max(1, floor(0.15 * population))",
        pf=0.45,
        selection="stochastic-ranking (mu, lambda), offspring only; no parent elitism",
        ranking="random initial permutation; at most lambda complete bubble sweeps; stop if no swaps",
        violation="sum(max(g, 0)**2) over declared constraints; g <= 0 feasible",
        constraint_names=list(names),
        objective_source="raw result.objective, minimized",
        failed_observations="always rank after valid observations; do not impute constraints or objective",
        input_scaling="unit box",
        initial_population="baseline once plus lambda-1 uniform designs",
        parent_assignment="cyclic over selected parents",
        recombination="strategy parameters only: average with independently selected parent per coordinate",
        mutation="lognormal step sizes then independent Gaussian coordinate mutation",
        tau_global=1 / math.sqrt(2 * dimension),
        tau_coordinate=1 / math.sqrt(2 * math.sqrt(dimension)),
        sigma_initial=float(sigma),
        sigma_max=float(sigma),
        sigma_min=min(1e-12, float(sigma)),
        boundary_handling="retry offending coordinate mutation ten times, then retain parent coordinate",
        boundary_retries=10,
        differential_variation=False,
        exponential_smoothing=False,
        duplicate_policy="allow repeated evaluation designs",
        candidate_repair=None,
        rng="private Python random.Random",
        update="synchronous complete batches",
    )


def stochastic_ranking(objectives, violations, rng, pf=0.45, *, valid=None):
    """Return indices after the original randomized bubble ranking.

    Failed observations are an explicit outer class ranked last. Within valid
    observations, neither feasibility-first sorting nor an objective penalty
    replaces stochastic comparisons. Equal keys retain their randomized order.
    """
    size = len(objectives)
    valid = [True] * size if valid is None else list(valid)
    if (
        len(violations) != size
        or len(valid) != size
        or not _finite(pf)
        or not 0 <= pf <= 1
    ):
        raise ValueError("Stochastic ranking requires matching arrays and Pf in [0, 1]")
    for objective, violation, usable in zip(objectives, violations, valid):
        if usable and (
            not _finite(objective)
            or not isinstance(violation, Real)
            or isinstance(violation, bool)
            or math.isnan(violation)
            or violation < 0
        ):
            raise ValueError(
                "Valid ranking entries require finite objective and nonnegative violation"
            )
    order = list(range(size))
    rng.shuffle(order)
    for _ in range(size):
        swapped = False
        for position in range(size - 1):
            a, b = order[position : position + 2]
            draw = rng.random()
            if valid[a] != valid[b]:
                swap = valid[b]
            elif not valid[a]:
                swap = False
            elif (violations[a] == violations[b] == 0) or draw < pf:
                swap = objectives[a] > objectives[b]
            else:
                swap = violations[a] > violations[b]
            if swap:
                order[position], order[position + 1] = b, a
                swapped = True
        if not swapped:
            break
    return order


@dataclass
class _Individual:
    x: list
    sigmas: list
    objective: float | None
    constraints: dict
    valid: bool
    violation: float | None


class StochasticRankingESSampler(Sampler):
    """Original SRES with native named constraints and complete-batch selection."""

    def __init__(self, problem, *, seed, initial, population=4, sigma=0.1):
        self.settings = sres_settings(problem, population, sigma)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("SRES seed must be an integer in [0, 2**32)")
        self.problem, self.initial = problem, list(problem.validate_design(initial))
        self.lower, self.upper = list(problem.lower_bounds), list(problem.upper_bounds)
        self.span = [hi - lo for lo, hi in zip(self.lower, self.upper)]
        if any(
            not _finite(lo) or not _finite(hi) or not _finite(width) or width <= 0
            for lo, hi, width in zip(self.lower, self.upper, self.span)
        ):
            raise ValueError("SRES requires finite nonzero coordinate bounds")
        self.constraint_names = tuple(self.settings["constraint_names"])
        self.size, self.mu = population, self.settings["parents"]
        self.rng = random.Random(seed)
        self.population, self.parents = [], []
        self.pending = self.pending_sigmas = None
        self.initialized = False
        self._warm_started = self._has_asked = False
        self.initializing = True
        self.generation = 1
        self.attempts = self.failed_attempts = 0

    def _individual(self, x, sigmas, result):
        if not isinstance(result, dict):
            raise ValueError("SRES feedback must contain evaluation dictionaries")
        valid = not (
            result.get("status") in ("failed", "penalized")
            or not result.get("metadata", {}).get("valid_cfd", True)
        )
        constraints = result.get("constraints", {})
        if (
            not isinstance(constraints, dict)
            or set(constraints) - set(self.constraint_names)
            or any(not _finite(value) for value in constraints.values())
        ):
            raise ValueError("SRES requires finite declared named constraints")
        objective, violation = None, None
        if valid:
            if set(constraints) != set(self.constraint_names) or not _finite(
                result.get("objective")
            ):
                raise ValueError(
                    "Successful SRES feedback needs a finite objective and every declared constraint"
                )
            objective = float(result["objective"])
            # Multiplication permits an infinite aggregate for huge finite
            # residuals without overflowing Python's exponentiation operator.
            violation = sum(
                max(float(g), 0.0) * max(float(g), 0.0) for g in constraints.values()
            )
            if not result.get("feasible", True) and violation == 0:
                raise ValueError(
                    "SRES infeasibility must be represented by declared constraints"
                )
        return _Individual(
            list(x), list(sigmas), objective, dict(constraints), valid, violation
        )

    def initialize(self, x, result):
        if self.initialized or list(x) != self.initial:
            raise ValueError("Initialize SRES once with its declared baseline")
        item = self._individual(
            self.initial, [self.settings["sigma_initial"]] * len(self.initial), result
        )
        self.population = [item]
        self.attempts, self.failed_attempts = 1, int(not item.valid)
        self.initialized = True

    def warm_start(self, designs, results):
        """Select parents from the actual shared pool without a new generation."""
        if (
            not self.initialized
            or self._warm_started
            or self._has_asked
            or self.pending is not None
        ):
            raise RuntimeError("Warm-start SRES once after its baseline and before ask")
        if len(designs) != len(results):
            raise ValueError(
                "Warm-start designs and results must have matching lengths"
            )
        points = [list(self.problem.validate_design(x)) for x in designs]
        steps = [self.settings["sigma_initial"]] * len(self.initial)
        observed = [
            self._individual(x, steps, result) for x, result in zip(points, results)
        ]
        population = self.population + observed
        if len(population) < self.mu:
            raise ValueError(
                "SRES shared initialization needs at least mu observed designs"
            )
        order = stochastic_ranking(
            [p.objective for p in population],
            [p.violation for p in population],
            self.rng,
            self.settings["pf"],
            valid=[p.valid for p in population],
        )
        self.population = population
        self.parents = [population[i] for i in order[: self.mu]]
        self.attempts += len(observed)
        self.failed_attempts += sum(not p.valid for p in observed)
        self.initializing = False
        self._warm_started = True

    def _offspring(self, parent):
        # A fresh partner for each coordinate, before applying lognormal noise.
        recombined = [
            (step + self.parents[self.rng.randrange(self.mu)].sigmas[axis]) * 0.5
            for axis, step in enumerate(parent.sigmas)
        ]
        global_noise = self.settings["tau_global"] * self.rng.gauss(0.0, 1.0)
        low, high = math.log(self.settings["sigma_min"]), math.log(
            self.settings["sigma_max"]
        )
        sigmas = [
            min(
                self.settings["sigma_max"],
                max(
                    self.settings["sigma_min"],
                    math.exp(
                        min(
                            high,
                            max(
                                low,
                                math.log(step)
                                + global_noise
                                + self.settings["tau_coordinate"]
                                * self.rng.gauss(0.0, 1.0),
                            ),
                        )
                    ),
                ),
            )
            for step in recombined
        ]
        normalized = [
            (value - lo) / width
            for value, lo, width in zip(parent.x, self.lower, self.span)
        ]
        child = []
        for value, step in zip(normalized, sigmas):
            candidate = value
            for _ in range(1 + self.settings["boundary_retries"]):
                trial = value + step * self.rng.gauss(0.0, 1.0)
                if 0 <= trial <= 1:
                    candidate = trial
                    break
            child.append(candidate)
        return child, sigmas

    @property
    def diagnostics(self):
        return dict(
            sres_mu=self.mu,
            sres_lambda=self.size,
            sres_attempts=self.attempts,
            sres_failed_attempts=self.failed_attempts,
            sres_valid_parents=sum(item.valid for item in self.parents),
        )

    def ask(self):
        if not self.initialized or self.pending is not None:
            raise RuntimeError(
                "Initialize SRES and tell its complete pending batch before ask"
            )
        self._has_asked = True
        if self.initializing:
            rows = [
                (
                    [self.rng.random() for _ in self.initial],
                    [self.settings["sigma_initial"]] * len(self.initial),
                )
                for _ in range(self.size - 1)
            ]
        else:
            rows = [
                self._offspring(self.parents[i % self.mu]) for i in range(self.size)
            ]
        # The clamp removes only physical conversion roundoff; mutation itself
        # uses retry/retain, never projection onto a native constraint.
        designs = [
            [
                max(lo, min(hi, lo + width * value))
                for lo, hi, width, value in zip(self.lower, self.upper, self.span, row)
            ]
            for row, _ in rows
        ]
        self.pending_sigmas = [steps for _, steps in rows]
        self.pending = [list(row) for row in designs]
        self.batch_proposal_metadata = [
            dict(
                sres=dict(
                    phase="initialization" if self.initializing else "offspring",
                    batch_index=i,
                    parent_index=None if self.initializing else i % self.mu,
                    sigma_min=min(steps),
                    sigma_max=max(steps),
                    **self.diagnostics,
                )
            )
            for i, steps in enumerate(self.pending_sigmas)
        ]
        return designs

    def tell(self, designs, results):
        if (
            self.pending is None
            or designs != self.pending
            or len(results) != len(designs)
        ):
            raise ValueError("SRES feedback must match the complete pending batch")
        observed = [
            self._individual(x, steps, result)
            for x, steps, result in zip(designs, self.pending_sigmas, results)
        ]
        population = self.population + observed if self.initializing else observed
        order = stochastic_ranking(
            [p.objective for p in population],
            [p.violation for p in population],
            self.rng,
            self.settings["pf"],
            valid=[p.valid for p in population],
        )
        self.population = population
        self.parents = [population[i] for i in order[: self.mu]]
        self.attempts += len(observed)
        self.failed_attempts += sum(not p.valid for p in observed)
        self.initializing = False
        self.pending = self.pending_sigmas = None
        self.generation += 1


SRESSampler = StochasticRankingESSampler
