"""Shared CPU Gaussian processes and deterministic BoTorch sampling."""

from contextlib import contextmanager


def gp_dependencies():
    """Keep optimizer discovery and planning independent of the optional stack."""
    import numpy as np
    import torch
    import gpytorch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.constraints import Interval
    from gpytorch.kernels import MaternKernel, ScaleKernel
    from gpytorch.likelihoods import GaussianLikelihood
    from gpytorch.mlls import ExactMarginalLogLikelihood

    return locals()


@contextmanager
def seeded_torch(torch, rng, threads):
    """Use one sampler seed per proposal and restore the caller's CPU state."""
    original_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(rng.randint(2**31)))
            yield
    finally:
        torch.set_num_threads(original_threads)


def fit_gp_mll(lib, settings, model, **options):
    """Fit an exact GP and prepare it for posterior evaluation."""
    mll = lib["ExactMarginalLogLikelihood"](model.likelihood, model)
    lib["fit_gpytorch_mll"](
        mll,
        optimizer_kwargs={"options": {"maxiter": settings["fit_maxiter"], **options}},
    )
    model.eval()
    return model


def fit_single_task_gp(lib, settings, x, y):
    """Fit a standardized scalar GP, using bounded ARD Matérn for trust regions."""
    torch = lib["torch"]
    train_x = torch.tensor(x, dtype=torch.double, device="cpu")
    train_y = torch.tensor(y, dtype=torch.double, device="cpu").reshape(-1, 1)
    extra = {}
    if settings["lengthscale_bounds"] is not None:
        extra = dict(
            covar_module=lib["ScaleKernel"](
                lib["MaternKernel"](
                    nu=2.5,
                    ard_num_dims=train_x.shape[-1],
                    lengthscale_constraint=lib["Interval"](
                        *settings["lengthscale_bounds"]
                    ),
                )
            ),
            likelihood=lib["GaussianLikelihood"](
                noise_constraint=lib["Interval"](*settings["noise_bounds"])
            ),
        )
    model = lib["SingleTaskGP"](
        train_x, train_y, outcome_transform=lib["Standardize"](m=1), **extra
    )
    return fit_gp_mll(lib, settings, model)
