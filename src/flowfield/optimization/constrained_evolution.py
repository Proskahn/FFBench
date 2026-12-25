"""Settings dispatch for explicit-constraint evolution strategies.

These methods use population/sigma controls, separate from the constrained BO
candidate pools and GP settings. Algorithm dependencies stay lazy.
"""

CONSTRAINED_EVOLUTION_METHODS = ("alcmaes", "sres")


def constrained_evolution_settings(method, problem, population=4, sigma=0.1):
    if method == "alcmaes":
        from .alcmaes import alcmaes_settings

        return alcmaes_settings(problem, population=population, sigma=sigma)
    if method == "sres":
        from .sres import sres_settings

        return sres_settings(problem, population=population, sigma=sigma)
    raise ValueError("Unknown constrained evolution strategy")
