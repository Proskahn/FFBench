"""Feasibility-first SCBO trust-region adaptation."""

from dataclasses import dataclass
import math

from ..constrained import _violation, best_index, validate_scbo_options


@dataclass
class SCBOState:
    dimension: int
    batch_size: int
    length: float = 0.8
    length_min: float = 2.0**-7
    length_max: float = 1.6
    successes: int = 0
    failures: int = 0
    success_tolerance: int = 10
    best_value: float | None = None
    best_constraints: tuple | None = None
    restart_required: bool = False
    failure_tolerance_override: int | None = None

    def __post_init__(self):
        validate_scbo_options(
            "scbo",
            scbo_length_initial=self.length,
            scbo_length_min=self.length_min,
            scbo_length_max=self.length_max,
            scbo_failure_tolerance=self.failure_tolerance_override,
        )

    @property
    def failure_tolerance(self):
        if self.failure_tolerance_override is not None:
            return self.failure_tolerance_override
        return math.ceil(max(4.0 / self.batch_size, self.dimension / self.batch_size))

    def observe(self, values, constraints, *, adapt=True):
        """Adapt once per model batch; an entirely invalid batch is a failure."""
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
            elif violation == 0:
                success = previous > 0 or value < self.best_value - 1e-3 * abs(
                    self.best_value
                )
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
            self.length = min(self.length_max, 2 * self.length)
            self.successes = 0
        elif self.failures >= self.failure_tolerance:
            self.length *= 0.5
            self.failures = 0
        self.restart_required = self.length < self.length_min
