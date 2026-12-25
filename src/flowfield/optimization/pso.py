"""Seeded synchronous global-best particle swarm optimization.

Particles move in normalized coordinates, so velocity limits do not depend on
the physical units of the problem. The scalar problem objective supplies any
constraint or failure penalties; raw objective vectors do not affect selection.
Only optional problem-owned feasibility repair needs third-party dependencies.
"""

import math
from numbers import Real
import random

from .repair import evaluation_repair
from .samplers import Sampler


def pso_settings(problem):
    """Record all fixed choices affecting the reproducible proposal stream."""
    repair = (
        getattr(problem, "candidate_repair", None)
        if getattr(problem, "repair_before_evaluation", False)
        else None
    )
    return dict(
        topology="global best",
        update="synchronous complete batches",
        inertia=0.7298,
        cognitive=1.49618,
        social=1.49618,
        velocity_limit_normalized=0.2,
        initialization="independent uniform positions and velocities",
        baseline="global-best observation outside the swarm",
        boundary_handling="clip positions to bounds and zero crossing velocities",
        selection="minimize scalar objective including explicit failure penalties",
        duplicate_policy="allow repeated evaluation designs",
        rng="private Python random.Random",
        candidate_repair=repair,
        repair_stage="before CFD" if repair is not None else None,
        repair_feedback=(
            "population uses repaired design coordinates"
            if repair is not None
            else None
        ),
        repair_velocity_handling=(
            "zero velocity in repaired coordinates" if repair is not None else None
        ),
    )


class PSOSampler(Sampler):
    """Continuous global-best PSO with a separate observed baseline.

    Each ``ask`` proposes a full swarm, and ``tell`` updates its best memories
    only after the complete batch. This makes generation updates independent
    of evaluation order and supports journal replay across partial batches.
    Bounds clip an overshooting coordinate and zero its velocity. Problem
    repair similarly zeros velocities where it changes evaluated coordinates.
    Equal objective values retain the earlier best. ``sigma`` is unused.
    """

    def __init__(self, problem, *, seed, initial, population=4, sigma=0.1):
        if getattr(problem, "variable_type", "real") != "real":
            raise ValueError("PSO currently supports real variables only")
        if type(population) is not int or population < 4:
            raise ValueError("PSO population must be an integer of at least 4")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("PSO seed must be an integer in [0, 2**32)")
        self.lower = list(problem.lower_bounds)
        self.upper = list(problem.upper_bounds)
        self.span = [hi - lo for lo, hi in zip(self.lower, self.upper)]
        self.initial = problem.validate_design(initial)
        self.evaluation_repair = evaluation_repair(problem, self.initial)
        self.settings = pso_settings(problem)
        self.size = population
        self.rng = random.Random(seed)
        self.positions = []
        self.velocities = []
        self.personal_best_positions = []
        self.personal_best_values = []
        self.global_best_position = None
        self.global_best_value = math.inf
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
            raise ValueError("PSO objective must be a finite real number")
        return float(value)

    def initialize(self, x, result):
        if self.initialized or list(x) != self.initial:
            raise ValueError("PSO must initialize once with the declared baseline")
        value = self._objective(result)
        self.global_best_position = self._normalize(x)
        self.global_best_value = value
        self.initialized = True

    def ask(self):
        if not self.initialized or self.pending is not None:
            raise RuntimeError(
                "Initialize PSO and tell the complete pending batch before ask"
            )
        limit = self.settings["velocity_limit_normalized"]
        if not self.positions:
            positions = [
                [self.rng.random() for _ in self.lower] for _ in range(self.size)
            ]
            velocities = [
                [self.rng.uniform(-limit, limit) for _ in self.lower]
                for _ in range(self.size)
            ]
        else:
            positions, velocities = [], []
            for current, velocity, personal in zip(
                self.positions, self.velocities, self.personal_best_positions
            ):
                next_position, next_velocity = [], []
                for x, v, p, g in zip(
                    current, velocity, personal, self.global_best_position
                ):
                    v = (
                        self.settings["inertia"] * v
                        + self.settings["cognitive"] * self.rng.random() * (p - x)
                        + self.settings["social"] * self.rng.random() * (g - x)
                    )
                    v = max(-limit, min(limit, v))
                    proposed = x + v
                    bounded = max(0.0, min(1.0, proposed))
                    next_position.append(bounded)
                    next_velocity.append(0.0 if proposed != bounded else v)
                positions.append(next_position)
                velocities.append(next_velocity)
        designs = [
            [
                max(lo, min(hi, lo + span * x))
                for x, lo, hi, span in zip(row, self.lower, self.upper, self.span)
            ]
            for row in positions
        ]
        self.batch_proposal_metadata = None
        if self.evaluation_repair is not None:
            repaired, self.batch_proposal_metadata = (
                self.evaluation_repair.prepare_batch(designs)
            )
            velocities = [
                [
                    0.0 if raw != evaluated else v
                    for raw, evaluated, v in zip(proposed, actual, velocity)
                ]
                for proposed, actual, velocity in zip(designs, repaired, velocities)
            ]
            designs = repaired
        self.pending = [list(x) for x in designs]
        self._pending_positions = [self._normalize(x) for x in designs]
        self._pending_velocities = velocities
        return designs

    def tell(self, designs, results):
        if (
            self.pending is None
            or designs != self.pending
            or len(results) != len(designs)
        ):
            raise ValueError("PSO feedback must match the complete pending batch")
        # Validate all feedback before changing particle or best-memory state.
        values = [self._objective(result) for result in results]
        self.positions = self._pending_positions
        self.velocities = self._pending_velocities
        if not self.personal_best_positions:
            self.personal_best_positions = [list(x) for x in self.positions]
            self.personal_best_values = list(values)
        else:
            for index, (x, value) in enumerate(zip(self.positions, values)):
                if value < self.personal_best_values[index]:
                    self.personal_best_positions[index] = list(x)
                    self.personal_best_values[index] = value
        for x, value in zip(self.positions, values):
            if value < self.global_best_value:
                self.global_best_position = list(x)
                self.global_best_value = value
        self.pending = None
        self.generation += 1
