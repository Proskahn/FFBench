"""Seeded synchronous DE/rand/1/bin for continuous scalar minimization.

Mutation and crossover use normalized coordinates. The problem's scalar
objective supplies constraint and failure penalties; optional problem-owned
repair acts before evaluation and its evaluated coordinates become parents.
"""

import math
from numbers import Real
import random

from .repair import evaluation_repair
from .samplers import Sampler


def de_settings(problem):
    """Record all fixed choices affecting the reproducible proposal stream."""
    repair = (
        getattr(problem, "candidate_repair", None)
        if getattr(problem, "repair_before_evaluation", False)
        else None
    )
    return dict(
        strategy="DE/rand/1/bin",
        mutation_factor=0.8,
        crossover_probability=0.9,
        update="synchronous complete batches",
        initial_population="baseline plus independent uniform samples",
        donor_selection="three distinct population members excluding target",
        crossover="binomial with one forced donor coordinate",
        boundary_handling="clip normalized trial coordinates to [0, 1]",
        selection="replace target on scalar objective <= target; includes explicit failure penalties",
        duplicate_policy="allow repeated evaluation designs",
        rng="private Python random.Random",
        candidate_repair=repair,
        repair_stage="before CFD" if repair is not None else None,
        repair_feedback=(
            "population uses repaired design coordinates"
            if repair is not None
            else None
        ),
    )


class DifferentialEvolutionSampler(Sampler):
    """DE/rand/1/bin with the observed baseline as population member zero.

    The first batch completes the initial population with uniform samples.
    Subsequent batches propose one trial per target from the same frozen
    parent population. After all results arrive, a trial replaces its target
    on an equal or smaller scalar objective. ``sigma`` is unused.
    """

    def __init__(self, problem, *, seed, initial, population=4, sigma=0.1):
        if getattr(problem, "variable_type", "real") != "real":
            raise ValueError(
                "Differential Evolution currently supports real variables only"
            )
        if type(population) is not int or population < 4:
            raise ValueError(
                "Differential Evolution population must be an integer of at least 4"
            )
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError(
                "Differential Evolution seed must be an integer in [0, 2**32)"
            )
        self.lower = list(problem.lower_bounds)
        self.upper = list(problem.upper_bounds)
        self.span = [hi - lo for lo, hi in zip(self.lower, self.upper)]
        self.initial = problem.validate_design(initial)
        self.evaluation_repair = evaluation_repair(problem, self.initial)
        self.settings = de_settings(problem)
        self.size = population
        self.rng = random.Random(seed)
        self.population = []
        self.pending = None
        self.generation = 1
        self.initialized = False

    def _normalize(self, x):
        return [
            (value - lo) / span for value, lo, span in zip(x, self.lower, self.span)
        ]

    @staticmethod
    def _objective(result):
        value = result["objective"]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError(
                "Differential Evolution objective must be a finite real number"
            )
        return float(value)

    def initialize(self, x, result):
        if self.initialized or list(x) != self.initial:
            raise ValueError(
                "Differential Evolution must initialize once with the declared baseline"
            )
        value = self._objective(result)
        self.population = [(list(self.initial), value)]
        self.initialized = True

    def ask(self):
        if not self.initialized or self.pending is not None:
            raise RuntimeError(
                "Initialize Differential Evolution and tell the complete pending batch before ask"
            )
        if len(self.population) < self.size:
            candidates = [
                [self.rng.random() for _ in self.lower]
                for _ in range(self.size - len(self.population))
            ]
        else:
            parents = [self._normalize(x) for x, _ in self.population]
            candidates = []
            for index, target in enumerate(parents):
                a, b, c = self.rng.sample(
                    [j for j in range(self.size) if j != index], 3
                )
                forced = self.rng.randrange(len(target))
                trial = []
                for axis, current in enumerate(target):
                    if (
                        self.rng.random() < self.settings["crossover_probability"]
                        or axis == forced
                    ):
                        value = parents[a][axis] + self.settings["mutation_factor"] * (
                            parents[b][axis] - parents[c][axis]
                        )
                        trial.append(max(0.0, min(1.0, value)))
                    else:
                        trial.append(current)
                candidates.append(trial)
        designs = [
            [
                max(lo, min(hi, lo + span * x))
                for x, lo, hi, span in zip(row, self.lower, self.upper, self.span)
            ]
            for row in candidates
        ]
        self.batch_proposal_metadata = None
        if self.evaluation_repair is not None:
            designs, self.batch_proposal_metadata = (
                self.evaluation_repair.prepare_batch(designs)
            )
        self.pending = [list(x) for x in designs]
        return designs

    def tell(self, designs, results):
        if (
            self.pending is None
            or designs != self.pending
            or len(results) != len(designs)
        ):
            raise ValueError(
                "Differential Evolution feedback must match the complete pending batch"
            )
        # A bad result must not partially replace an otherwise valid population.
        values = [self._objective(result) for result in results]
        evaluated = [(list(x), value) for x, value in zip(designs, values)]
        if len(self.population) < self.size:
            self.population.extend(evaluated)
        else:
            self.population = [
                trial if trial[1] <= parent[1] else parent
                for parent, trial in zip(self.population, evaluated)
            ]
        self.pending = None
        self.generation += 1


DESampler = DifferentialEvolutionSampler
