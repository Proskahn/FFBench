"""Optimizer registration independent of the problem catalog."""

from dataclasses import dataclass
import re

from .samplers import Sampler
from .random import RandomSampler
from .cmaes import CMAESSampler
from .pso import PSOSampler
from .de import DifferentialEvolutionSampler
from .nsga2 import NSGAIISampler
from .bo import BayesianOptimizationSampler
from .turbo import TuRBOSampler
from .cobyla import COBYLASampler
from .lqcmaes import LQCMAESSampler
from .repair import evaluation_repair_settings
from .mobo import QLogNEHVISampler, QLogNParEGOSampler
from .constrained import CONSTRAINED_METHODS
from .scbo import SCBOSampler
from .qnei import QNoisyConstrainedEISampler
from .furbo import FurBOSampler
from .alcmaes import AugmentedLagrangianCMAESSampler
from .sres import StochasticRankingESSampler
from .constrained_evolution import CONSTRAINED_EVOLUTION_METHODS


@dataclass(frozen=True)
class OptimizerDefinition:
    factory: object
    label: str
    variable_types: tuple[str, ...]
    revision: str
    multi_objective: bool = False
    constrained: bool = False


_OPTIMIZERS = {}


def register_optimizer(
    name,
    factory,
    *,
    label=None,
    variable_types=("real",),
    revision="1",
    multi_objective=False,
    constrained=False,
):
    """Factory receives (problem, seed, initial, population, sigma).

    Change revision when an implementation or its settings change, so resumed
    runs cannot silently mix algorithms. Install optional dependencies inside
    the factory, never when importing the FlowField package. Set constrained=True
    only when the method consumes explicit constraints in its search/selection.
    """
    if (
        not isinstance(name, str)
        or not re.fullmatch(r"[a-z][a-z0-9_-]*", name)
        or name == "auto"
    ):
        raise ValueError(
            "Optimizer name must be a lowercase identifier other than auto"
        )
    if name in _OPTIMIZERS:
        raise ValueError(f"Optimizer already registered: {name}")
    if (
        not callable(factory)
        or not variable_types
        or not set(variable_types) <= {"real", "integer"}
    ):
        raise ValueError("Provide a callable factory and supported variable types")
    if not isinstance(revision, str) or not revision:
        raise ValueError("Optimizer revision must be a nonempty string")
    _OPTIMIZERS[name] = OptimizerDefinition(
        factory,
        label or name,
        tuple(variable_types),
        revision,
        multi_objective,
        constrained,
    )


def list_optimizers():
    return tuple(sorted(_OPTIMIZERS))


def optimizer_definition(name):
    try:
        return _OPTIMIZERS[name]
    except KeyError as exc:
        raise ValueError(
            f'Unknown optimizer {name!r}; available: {", ".join(list_optimizers())}'
        ) from exc


def resolve_regime(name, regime=None):
    """Keep legacy inference; explicit regimes reject incompatible optimizers."""
    if regime not in (None, "single", "multi"):
        raise ValueError("regime must be single or multi")
    multi = optimizer_definition(name).multi_objective
    if regime == "single" and multi:
        raise ValueError(f"{name} requires --regime multi")
    if regime == "multi" and not multi and name != "random":
        raise ValueError(f"{name} is a single-objective optimizer; use --regime single")
    return regime or ("multi" if multi else "single")


def resolve_optimizer(problem, name="auto"):
    kind = getattr(problem, "variable_type", "real")
    if name == "auto":
        name = (
            "scbo"
            if getattr(problem, "requires_constraint_handling", False)
            else "random" if kind == "integer" else "cmaes"
        )
    spec = optimizer_definition(name)
    if kind not in spec.variable_types:
        raise ValueError(
            f"{spec.label} does not support {kind} variables; use a compatible optimizer"
        )
    if name in (*CONSTRAINED_METHODS, *CONSTRAINED_EVOLUTION_METHODS) and not getattr(
        problem, "constraint_names", ()
    ):
        raise ValueError(f"{spec.label} requires declared problem.constraint_names")
    if getattr(problem, "requires_constraint_handling", False):
        if not spec.constrained:
            raise ValueError(
                f"{problem.name} requires a constrained optimizer; {name} does not handle "
                "its explicit constraints. Use scbo, qnei, furbo, alcmaes or sres, "
                "or register a method with constrained=True."
            )
        if name == "cobyla" and not callable(
            getattr(problem, "geometric_constraints", None)
        ):
            raise ValueError(
                f"{problem.name}: this COBYLA adapter requires geometric_constraints"
            )
    if kind == "integer" and name == "random" and not hasattr(problem, "sample_design"):
        raise ValueError(
            "Discrete random search requires a feasible sample_design method"
        )
    return name


def optimizer_label(name, problem):
    if name == "cmaes" and problem.dimension > 100:
        return "Sep-CMA-ES"
    if name == "lqcmaes" and problem.dimension > 100:
        return "Sep-lq-CMA-ES"
    if name == "alcmaes" and problem.dimension > 100:
        return "Sep-AL-CMA-ES"
    if name == "random" and getattr(problem, "variable_type", "real") == "integer":
        return "FeasiblePathRandomSearch"
    return optimizer_definition(name).label


def optimizer_revision(name, problem):
    revision = optimizer_definition(name).revision
    if evaluation_repair_settings(problem, name):
        revision += "+candidate-repair-1"
    return revision


def create_sampler(name, problem, **options):
    name = resolve_optimizer(problem, name)
    sampler = optimizer_definition(name).factory(problem, **options)
    if not isinstance(sampler, Sampler):
        raise TypeError(f"Factory for {name} must return a Sampler")
    return sampler


register_optimizer(
    "random",
    RandomSampler,
    label="RandomSearch",
    variable_types=("real", "integer"),
    revision="2-volume-repair",
)
register_optimizer("cmaes", CMAESSampler, label="CMA-ES")
register_optimizer("pso", PSOSampler, label="PSO", revision="1-global-best")
register_optimizer(
    "de", DifferentialEvolutionSampler, label="DE", revision="1-rand-1-bin"
)
register_optimizer(
    "lqcmaes", LQCMAESSampler, label="lq-CMA-ES", revision="1-pycma-population-replay"
)
register_optimizer(
    "nsga2", NSGAIISampler, label="NSGA-II", multi_objective=True, constrained=True
)
register_optimizer(
    "qlognehvi",
    QLogNEHVISampler,
    label="BoTorch qLogNEHVI",
    revision="1-botorch-pool-q1",
    multi_objective=True,
    constrained=True,
)
register_optimizer(
    "qlognparego",
    QLogNParEGOSampler,
    label="BoTorch qLogNParEGO",
    revision="1-botorch-pool-q1",
    multi_objective=True,
    constrained=True,
)
register_optimizer(
    "bo", BayesianOptimizationSampler, label="Vanilla BO", revision="3-botorch-logei"
)
register_optimizer("turbo", TuRBOSampler, label="TuRBO-1", revision="3-botorch-ts")
register_optimizer(
    "cobyla",
    COBYLASampler,
    label="COBYLA",
    revision="1-scipy-replay-paper-stop",
    constrained=True,
)
register_optimizer(
    "scbo",
    SCBOSampler,
    label="SCBO",
    revision="1-botorch-constrained-ts",
    constrained=True,
)
register_optimizer(
    "qnei",
    QNoisyConstrainedEISampler,
    label="q-Noisy Constrained EI (qLogNEI)",
    revision="1-botorch-constrained-qlognei",
    constrained=True,
)
register_optimizer(
    "furbo",
    FurBOSampler,
    label="FuRBO",
    revision="1-botorch-community-furbo",
    constrained=True,
)
register_optimizer(
    "alcmaes",
    AugmentedLagrangianCMAESSampler,
    label="AL-CMA-ES",
    revision="1-pycma-augmented-lagrangian",
    constrained=True,
)
register_optimizer(
    "sres",
    StochasticRankingESSampler,
    label="SRES",
    revision="1-runarsson-yao-2000",
    constrained=True,
)
