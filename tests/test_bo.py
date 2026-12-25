"""Vanilla BO and TuRBO on a small analytic problem, without CFD."""

import json
import math
import sys
from types import SimpleNamespace

import pytest

from flowfield.optimization import cli, create_sampler, optimize, turbo
from flowfield.optimization.registry import optimizer_definition, resolve_optimizer
from flowfield.optimization.state import ResumeError
from flowfield.problem import FlowFieldProblem
from flowfield.runtime import SimulationError

INITIAL_POINTS = 4
BUDGET = 8
ALGORITHMS = {"bo": "Vanilla BO", "turbo": "TuRBO-1"}
TURBO_DEFAULTS_2D = dict(
    length_initial=0.8,
    length_min=2**-7,
    length_max=1.6,
    success_tolerance=3,
    failure_tolerance=4,
    improvement_threshold=0.001,
)


class Quadratic(FlowFieldProblem):
    """Minimum of -1 at (-2, 25) with unequal coordinate ranges."""

    def __init__(self, *, failures=(), interrupt=None):
        super().__init__("ShiftedQuadratic", 2, [-3, 10], [1, 30])
        self.calls = []
        self.failures, self.interrupt = failures, interrupt

    def decode(self, design):
        return self.validate_design(design)

    @staticmethod
    def loss(design):
        x, y = design
        return (x + 2) ** 2 + ((y - 25) / 5) ** 2 - 1

    def evaluate_raw(self, design):
        self.calls.append(tuple(self.decode(design)))
        if len(self.calls) == self.interrupt:
            raise KeyboardInterrupt
        if len(self.calls) in self.failures:
            raise SimulationError("deliberate test failure")
        return {"objective": self.loss(design), "status": "ok"}


def settings(method, initial_points=INITIAL_POINTS, candidates=64):
    return {f"{method}_initial_points": initial_points, f"{method}_candidates": candidates}


def sampler_for(method, problem, **options):
    return create_sampler(
        method, problem, seed=42, initial=problem.initial_design(), **settings(method, **options)
    )


def run(method, problem, output, **options):
    defaults = dict(seed=42, budget=BUDGET, with_ioh=False, **settings(method))
    return optimize(problem, optimizer=method, output=output, **(defaults | options))


@pytest.fixture(scope="module")
def botorch():
    return pytest.importorskip("botorch")


@pytest.fixture(scope="module", params=ALGORITHMS)
def method(request, botorch):
    return request.param


@pytest.fixture(scope="module")
def trajectory(method):
    """Drive ask/tell directly as the reference for runner and CLI replay."""
    problem = Quadratic()
    sampler = sampler_for(method, problem)
    initial = problem.initial_design()
    sampler.initialize(initial, problem.evaluate_raw(initial))
    for _ in range(BUDGET - 1):
        batch = sampler.ask()
        assert len(batch) == 1
        sampler.tell(batch, [problem.evaluate_raw(batch[0])])
    return tuple(problem.calls)


@pytest.fixture
def fits(method, monkeypatch):
    sizes = []
    cls = optimizer_definition(method).factory
    original = cls._fit

    def counted_fit(sampler):
        sizes.append(len(sampler.x))
        return original(sampler)

    monkeypatch.setattr(cls, "_fit", counted_fit)
    return sizes


def test_model_improves_on_initial_designs(trajectory):
    assert len(set(trajectory)) == BUDGET
    losses = list(map(Quadratic.loss, trajectory))
    optimum = -1.0
    initial_gap = min(losses[:INITIAL_POINTS]) - optimum
    model_gap = min(losses[INITIAL_POINTS:]) - optimum
    assert 0 <= model_gap < initial_gap / 2


def test_ask_tell_preserves_pending_design_after_invalid_feedback(method):
    problem = Quadratic()
    sampler = sampler_for(method, problem)
    initial = problem.initial_design()
    baseline = problem.evaluate_raw(initial)
    with pytest.raises(RuntimeError, match="Initialize"):
        sampler.ask()
    sampler.initialize(initial, baseline)
    with pytest.raises(ValueError, match="initialized once"):
        sampler.initialize(initial, baseline)
    batch = sampler.ask()
    for designs, results in (([initial], [baseline]), (batch, []), (batch, [{"objective": math.nan}])):
        with pytest.raises(ValueError):
            sampler.tell(designs, results)
    with pytest.raises(RuntimeError, match="tell"):
        sampler.ask()
    sampler.tell(batch, [problem.evaluate_raw(batch[0])])
    assert sampler.ask() != batch


@pytest.mark.parametrize("budget", [1, INITIAL_POINTS, BUDGET])
def test_budget_and_lazy_fitting(method, budget, fits, tmp_path):
    problem = Quadratic()
    summary = run(method, problem, tmp_path / "run", budget=budget)
    assert len(problem.calls) == summary["attempts"] == budget
    assert fits == list(range(INITIAL_POINTS, budget))
    assert summary["algorithm"] == ALGORITHMS[method]
    assert summary["stop_reason"] == "evaluation_budget"
    assert summary["complete_generations"] == 0
    assert not (tmp_path / "run/pareto.json").exists()


def test_seed_is_private_and_reproducible(method, trajectory, tmp_path):
    import numpy as np
    import torch

    first, other = Quadratic(), Quadratic()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        state, threads = torch.get_rng_state(), torch.get_num_threads()
        numpy_state = np.random.get_state()
        run(method, first, tmp_path / "first")
        assert torch.equal(torch.get_rng_state(), state)
        assert torch.get_num_threads() == threads
        np.testing.assert_equal(np.random.get_state(), numpy_state)
    run(method, other, tmp_path / "other", seed=7, budget=INITIAL_POINTS)
    assert tuple(first.calls) == trajectory
    assert tuple(other.calls) != trajectory[:INITIAL_POINTS]


@pytest.mark.parametrize("stop", [2, INITIAL_POINTS + 1], ids=["warmup", "model"])
def test_resume_between_proposals(method, trajectory, stop, tmp_path):
    def interrupt(name, index, budget, stage):
        if stage == "proposing" and index == stop + 1:
            raise KeyboardInterrupt

    folder = tmp_path / "run"
    before, after = Quadratic(), Quadratic()
    with pytest.raises(KeyboardInterrupt):
        run(method, before, folder, progress=interrupt)
    journal = folder / "evaluations.jsonl"
    prefix = journal.read_bytes()
    summary = run(method, after, folder, resume=True)
    assert tuple(before.calls) == trajectory[:stop]
    assert tuple(after.calls) == trajectory[stop:]
    assert journal.read_bytes().startswith(prefix)
    assert summary["replayed_evaluations"] == stop
    assert summary["new_attempts"] == BUDGET - stop
    assert summary["recovered_interruptions"] == 0
    best = min(trajectory, key=Quadratic.loss)
    assert summary["best_design"] == list(best)
    assert summary["best_objective"] == Quadratic.loss(best)


def test_extension_replays_each_fit_once(method, trajectory, fits, tmp_path):
    folder = tmp_path / "run"
    before, after = Quadratic(), Quadratic()
    run(method, before, folder, budget=6)
    fits.clear()
    stages = []

    def progress(name, index, total, stage):
        stages.append((index, stage))
        if stage == "verifying":
            assert fits == list(range(INITIAL_POINTS, index - 1))

    run(method, after, folder, resume=True, extend_budget=BUDGET, replay_progress=progress)
    assert stages[0] == (0, "verification_started")
    assert stages[-1] == (6, "verification_finished")
    assert fits == list(range(INITIAL_POINTS, BUDGET))
    assert tuple(before.calls + after.calls) == trajectory


def test_interrupted_evaluation_counts_as_a_penalty(method, tmp_path):
    reference = Quadratic(failures=(1, 5))
    before, after = Quadratic(failures=(1,), interrupt=5), Quadratic()
    options = dict(budget=6, failure_penalty=100.0)
    run(method, reference, tmp_path / "reference", **options)
    with pytest.raises(KeyboardInterrupt):
        run(method, before, tmp_path / "run", **options)
    summary = run(method, after, tmp_path / "run", resume=True, **options)
    assert before.calls + after.calls == reference.calls
    assert summary["recovered_interruptions"] == 1
    assert summary["failed_evaluations"] == 2
    assert summary["successful_evaluations"] == 4
    assert summary["best_objective"] < 100


def test_failure_policy(method, tmp_path):
    summary = run(
        method, Quadratic(failures=range(1, 6)), tmp_path / "penalized", budget=5, failure_penalty=1e300
    )
    assert summary["attempts"] == summary["failed_evaluations"] == 5
    assert summary["best_feasible_objective"] is None
    with pytest.raises(SimulationError):
        run(method, Quadratic(failures=(1,)), tmp_path / "raises")
    assert len((tmp_path / "raises/evaluations.jsonl").read_text().splitlines()) == 1


def test_resume_checks_settings_revision_and_dependencies(method, tmp_path):
    folder = tmp_path / "run"
    run(method, Quadratic(), folder, budget=2)
    problem = Quadratic()
    path = folder / "experiment.json"
    saved = json.loads(path.read_text())
    journal = folder / "evaluations.jsonl"
    prefix = journal.read_bytes()
    assert saved["population"] is saved["sigma_normalized"] is None
    for changes in (settings(method, initial_points=3), settings(method, candidates=32)):
        with pytest.raises(ResumeError, match="optimizer_settings"):
            run(method, problem, folder, resume=True, extend_budget=3, **changes)
    path.write_text(json.dumps(saved | {"optimizer_revision": "2"}))
    with pytest.raises(ResumeError, match="optimizer_revision"):
        run(method, problem, folder, resume=True, extend_budget=3)
    for dependency in ("python", "numpy", "scipy", "torch", "botorch", "gpytorch", "linear-operator"):
        assert saved["versions"][dependency]
        versions = saved["versions"] | {dependency: "different"}
        path.write_text(json.dumps(saved | {"versions": versions}))
        with pytest.raises(ResumeError, match=dependency):
            run(method, problem, folder, resume=True, extend_budget=3)
    saved["versions"]["scikit-learn"] = "unused"
    path.write_text(json.dumps(saved))
    run(method, problem, folder, resume=True, budget=2)
    assert not problem.calls
    assert journal.read_bytes() == prefix


@pytest.mark.parametrize(
    "name,missing,revision",
    [
        ("bo", "botorch.acquisition.analytic", "3-botorch-logei"),
        ("turbo", "botorch.generation", "3-botorch-ts"),
    ],
)
def test_planning_without_botorch(name, missing, revision, tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, missing, None)
    folder = tmp_path / "run"
    problem = Quadratic()
    args = ["--problem", "P000", "--optimizer", name, "--output", str(folder)]
    assert cli.main([*args, "--dry-run"]) == 0
    entry = json.loads(capsys.readouterr().out)["problems"][0]
    assert entry["algorithm"] == ALGORITHMS[name]
    assert entry["optimizer_settings"]["backend"] == "botorch"
    assert entry["optimizer_revision"] == revision
    assert not folder.exists()
    with pytest.raises(RuntimeError, match=rf"\.\[{name}\]"):
        run(name, problem, folder)
    assert not problem.calls


@pytest.mark.parametrize("name", ALGORITHMS)
def test_invalid_settings_and_integer_variables(name, tmp_path):
    problem = Quadratic()
    for changes in (
        settings(name, initial_points=1),
        settings(name, candidates=0),
        settings(name, candidates=True),
    ):
        with pytest.raises(ValueError):
            run(name, problem, tmp_path / "run", **changes)
    assert not (tmp_path / "run").exists()
    problem.variable_type = "integer"
    with pytest.raises(ValueError, match="does not support integer"):
        resolve_optimizer(problem, name)


@pytest.fixture
def cli_run(method, tmp_path, monkeypatch, capsys, fits):
    problem = Quadratic()
    problem.name = "P000"
    monkeypatch.setattr(cli, "_make_problem", lambda *args: problem)
    args = ["--output", str(tmp_path / "run")]
    flags = [f"--{key.replace('_', '-')}={value}" for key, value in settings(method).items()]
    assert cli.main([*args, "--problem", "P000", "--optimizer", method, "--budget", "6", *flags]) == 0
    capsys.readouterr()
    fits.clear()
    return problem, [*args, "--resume", "--extend-budget", str(BUDGET)]


def test_cli_extension_replays_each_fit_once(cli_run, trajectory, fits, capsys):
    problem, args = cli_run
    assert cli.main(args) == 0
    log = capsys.readouterr().err
    assert "rebuilding optimizer from 6 saved evaluations" in log
    assert log.count("verifying saved proposal") == 6
    assert "P000: 7/8 proposing" in log and "P000: 7/8 started" in log
    assert fits == list(range(INITIAL_POINTS, BUDGET))
    assert tuple(problem.calls) == trajectory


def test_cli_dry_run_and_completed_replay(cli_run, fits, tmp_path, capsys):
    problem, args = cli_run

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    assert cli.main([*args, "--dry-run"]) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["remaining_attempts"] == BUDGET - 6
    assert "verified saved proposal 6/6" in output.err
    assert fits == [4, 5]
    assert snapshot() == before
    fits.clear()
    assert cli.main(["--output", str(tmp_path / "run"), "--resume"]) == 0
    assert not fits
    assert len(problem.calls) == 6


def test_cli_rejects_journal_changed_after_validation(cli_run, tmp_path, monkeypatch):
    problem, args = cli_run
    execute = cli._execute_suite
    replays = []

    def change_journal(options, *rest):
        replays.extend(options._verified_replays.values())
        path = tmp_path / "run/P000/evaluations.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["objective"] += 0.01
        rows[0]["result"]["objective"] = rows[0]["objective"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return execute(options, *rest)

    monkeypatch.setattr(cli, "_execute_suite", change_journal)
    with pytest.raises(SystemExit):
        cli.main(args)
    assert len(problem.calls) == 6
    assert replays and all(replay.proposals.gi_frame is None for replay in replays)


def test_benchmark_matrix(botorch, tmp_path, monkeypatch):
    from flowfield.benchmarking import runner
    from flowfield.benchmarking.analysis import compare_runs

    monkeypatch.setattr(runner, "create_problem", lambda *a, **kw: Quadratic())
    folder = tmp_path / "benchmark"
    result = runner.run_benchmark(
        problems=["P000"],
        optimizers=list(ALGORITHMS),
        seeds=[0, 1],
        budget=5,
        output=folder,
        with_ioh=False,
        optimizer_options={m: settings(m) for m in ALGORITHMS},
    )
    assert result["status"] == "completed"
    report = compare_runs([folder / r["directory"] for r in result["runs"]])
    for algorithm in ALGORITHMS.values():
        assert len(report["algorithms"][algorithm]["runs"]) == 2


def test_ioh_logs_penalties_once(method, tmp_path):
    pytest.importorskip("ioh")
    problem = Quadratic(failures=(2,))
    run(method, problem, tmp_path / "run", budget=5, failure_penalty=100.0, with_ioh=True)
    path = next((tmp_path / "run/ioh").rglob("*.dat"))
    assert [int(line.split()[0]) for line in path.read_text().splitlines()[1:]] == list(range(1, 6))
    assert len(problem.calls) == 5


def warm_sampler(method, problem, losses, candidates=16):
    sampler = sampler_for(method, problem, initial_points=len(losses), candidates=candidates)
    sampler.initialize(problem.initial_design(), {"objective": losses[0]})
    for value in losses[1:]:
        sampler.tell(sampler.ask(), [{"objective": value}])
    assert sampler.model is None
    return sampler


def test_bo_logei_minimizes_extreme_losses_and_handles_zero_variance(botorch, monkeypatch):
    import torch
    from botorch.acquisition.analytic import LogExpectedImprovement
    from gpytorch.kernels import MaternKernel, ScaleKernel

    losses = [1e300, -5e299, 2e299]
    sampler = warm_sampler("bo", Quadratic(), losses)
    sampler.ask()
    model, acq = sampler.model, sampler.acquisition
    assert isinstance(model, botorch.models.SingleTaskGP)
    assert isinstance(model.covar_module, ScaleKernel)
    kernel = model.covar_module.base_kernel
    assert isinstance(kernel, MaternKernel) and kernel.nu == 2.5
    assert kernel.ard_num_dims is None
    assert isinstance(acq, LogExpectedImprovement) and acq.maximize
    assert acq.model is model and sampler.y == losses
    gains = torch.tensor([-1.0, 0.5, -0.2], dtype=torch.double)
    targets = (gains - gains.mean()) / gains.std(correction=0)
    torch.testing.assert_close(model.train_targets, targets)
    assert acq.best_f.item() == pytest.approx(targets.max().item() + 0.01)

    # Include deterministic outcomes and a tail where ordinary EI underflows.
    points = gains.new_zeros(4, 1, 2)
    posterior = SimpleNamespace(
        mean=acq.best_f + gains.new_tensor([0, 2, -2, -1e6]).view(4, 1, 1),
        variance=gains.new_tensor([1, 0, 0, 1]).view(4, 1, 1),
    )
    monkeypatch.setattr(model, "posterior", lambda *args, **kwargs: posterior)
    log_ei = acq(points)
    assert torch.isfinite(log_ei).all()
    torch.testing.assert_close(log_ei.exp(), gains.new_tensor([1 / math.sqrt(2 * math.pi), 2, 0, 0]))


def test_bo_repairs_before_pool_and_local_scoring(botorch, monkeypatch):
    import numpy as np
    from botorch.acquisition.analytic import LogExpectedImprovement

    class Capped(Quadratic):
        candidate_repair = {"method": "cap", "revision": "1"}

        def repair_candidates(self, rows, *, anchor):
            return np.minimum(rows, [0.0, 30.0])

    sampler = warm_sampler("bo", Capped(), [1.0, 2.0], candidates=32)
    scored = []

    def score(acquisition, x):
        assert x[..., 0].max().item() <= 0.75
        scored.append(len(x))
        return x[..., 0, 0] - 1

    monkeypatch.setattr(LogExpectedImprovement, "forward", score)
    batch = sampler.ask()
    assert scored[0] > 1 and 1 in scored  # Candidate pool and individual refinement steps.
    assert batch[0][0] == 0
    assert sampler.proposal_metadata["applied"]
    assert sampler.proposal_metadata["proposed_x"][0] > 0
    sampler.tell(batch, [{"objective": 0.1}])
    assert sampler.x[-1][0] == 0.75


def test_turbo_uses_one_joint_draw_of_negated_losses(botorch, monkeypatch):
    import torch
    from botorch.generation import MaxPosteriorSampling

    sampler = warm_sampler("turbo", Quadratic(), [1e300, -2.0])
    draw = torch.zeros(1, 16, 1, dtype=torch.double)
    draw[0, 7, 0] = 1.0
    pools = []

    def posterior(model, pool, **kwargs):
        def sample(sample_shape):
            assert sample_shape == (1,)
            pools.append(pool)
            return draw

        return SimpleNamespace(rsample=sample)

    monkeypatch.setattr(botorch.models.SingleTaskGP, "posterior", posterior)
    (design,) = sampler.ask()
    assert isinstance(sampler.acquisition, MaxPosteriorSampling)
    kernel = sampler.model.covar_module.base_kernel
    assert kernel.nu == 2.5 and kernel.ard_num_dims == 2
    assert sampler.y == [1e300, -2.0]
    targets = sampler.model.train_targets
    assert targets.dtype == torch.double and targets.device.type == "cpu"
    assert torch.isfinite(targets).all() and targets[1] > targets[0]
    (pool,) = pools
    assert pool.shape == (16, 2)
    assert design == pytest.approx(sampler.lower + sampler.span * pool[7].numpy())


@pytest.fixture
def high_dimensional_problem(botorch):
    problem = Quadratic()
    problem.dimension = 2145
    problem.lower_bounds, problem.upper_bounds = [0.0] * 2145, [1.0] * 2145
    return problem


def test_bo_high_dimension_skips_local_search(high_dimensional_problem, monkeypatch):
    sampler = warm_sampler("bo", high_dimensional_problem, [1.0, 2.0])
    monkeypatch.setitem(
        sampler.lib, "optimize_acqf", lambda **kw: pytest.fail("unexpected local search")
    )
    (design,) = sampler.ask()
    assert sampler.model.covar_module.base_kernel.lengthscale.numel() == 1
    high_dimensional_problem.validate_design(design)


def test_turbo_sparse_perturbations_follow_lengthscales(high_dimensional_problem):
    import numpy as np
    import torch
    from gpytorch.kernels import MaternKernel, ScaleKernel

    problem = high_dimensional_problem
    sampler = sampler_for("turbo", problem)
    sampler.initialize(problem.initial_design(), {"objective": 1.0})
    lengths = np.linspace(0.1, 1.0, problem.dimension)
    kernel = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=problem.dimension)).double()
    kernel.base_kernel.lengthscale = torch.from_numpy(lengths)
    sampler.model = SimpleNamespace(covar_module=kernel)
    # Keep both pools away from the box boundaries so clipping cannot hide a frozen width.
    sampler.state.length = 0.4
    rng_state = sampler.rng.get_state()
    pool = sampler._candidates()
    half_widths = 0.2 * lengths / np.exp(np.log(lengths).mean())
    assert pool.shape == (64, problem.dimension)
    np.testing.assert_allclose(sampler.candidate_anchor, 0.5 - half_widths, atol=1e-12, rtol=0)
    assert np.all(np.abs(pool - 0.5) <= half_widths + 1e-12)
    changed = np.count_nonzero(pool != 0.5, axis=1)
    assert changed.min() >= 1 and 10 < changed.mean() < 35
    sampler.rng.set_state(rng_state)
    sampler.state.length = 0.2
    smaller = sampler._candidates()
    np.testing.assert_allclose(smaller - 0.5, (pool - 0.5) / 2, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "setting, override, losses, expected",
    [
        ("length_initial", 0.25, [7, 6, 5], (0.5, 0, 0, False)),
        ("length_min", 0.5, [8] * 4, (0.4, 0, 0, True)),
        ("length_max", 1.25, [7, 6, 5], (1.25, 0, 0, False)),
        ("success_tolerance", 2, [7, 6], (1.6, 0, 0, False)),
        ("failure_tolerance", 2, [8, 8], (0.4, 0, 0, False)),
        ("improvement_threshold", 0.125, [7], (0.8, 0, 1, False)),
    ],
)
def test_turbo_single_setting_override(setting, override, losses, expected):
    config = turbo.turbo_settings(2)
    assert config[setting] == TURBO_DEFAULTS_2D[setting]
    state = turbo.TrustRegionState(2, settings=config | {setting: override})
    state.update_state(8, adapt=False)
    for loss in losses:
        state.update_state(loss, adapt=True)
    assert (state.length, state.successes, state.failures, state.restart_required) == expected


@pytest.mark.parametrize("best, boundary", [(8.0, 7.0), (-8.0, -9.0), (0.0, 0.0)])
def test_turbo_improvement_must_strictly_exceed_relative_threshold(best, boundary):
    config = turbo.turbo_settings(2) | {"improvement_threshold": 0.125}
    for loss, counts in [(boundary, (0, 1)), (math.nextafter(boundary, -math.inf), (1, 0))]:
        state = turbo.TrustRegionState(2, settings=config)
        state.update_state(best, adapt=False)
        state.update_state(loss, adapt=True)
        assert (state.successes, state.failures) == counts
        assert state.best == loss


@pytest.mark.parametrize("dimension", [2, 7])
def test_turbo_adaptation_thresholds(dimension):
    state = turbo.TrustRegionState(dimension)
    state.update_state(-10, adapt=False)
    state.update_state(-10.001, adapt=True)  # Below the minimum relative improvement.
    assert (state.successes, state.failures) == (0, 1)
    state.update_state(-11, adapt=True)
    assert (state.successes, state.failures) == (1, 0)
    state.update_state(-11, adapt=True)
    assert (state.successes, state.failures) == (0, 1)
    for value in (-12, -13, -14):
        state.update_state(value, adapt=True)
    assert (state.length, state.successes, state.failures) == (1.6, 0, 0)
    tolerance = max(4, dimension)
    for _ in range(tolerance - 1):
        state.update_state(-14, adapt=True)
    assert state.length == 1.6
    state.update_state(-14, adapt=True)
    assert (state.length, state.failures) == (0.8, 0)
    for _ in range(7 * tolerance):
        state.update_state(-14, adapt=True)
    assert state.restart_required and state.length < 2**-7


def test_turbo_uses_region_settings_and_refits_after_restart(botorch, monkeypatch):
    defaults = turbo.turbo_settings

    def tuned_settings(*args, **kwargs):
        config = defaults(*args, **kwargs)
        # A state that forgets the sampler's settings must get the ordinary defaults.
        if config["initial_points"] == 2 and config["candidates"] == 16:
            config.update(
                length_initial=0.5,
                length_min=0.375,
                length_max=0.75,
                success_tolerance=2,
                failure_tolerance=1,
                improvement_threshold=0.1,
            )
        return config

    monkeypatch.setattr(turbo, "turbo_settings", tuned_settings)
    sampler = warm_sampler("turbo", Quadratic(), [10.0, 9.0])

    def ask_and_tell(loss):
        sampler.tell(sampler.ask(), [{"objective": loss}])

    assert sampler.state.length == 0.5
    ask_and_tell(8.0)
    assert sampler.state.length == 0.5
    ask_and_tell(6.0)
    assert sampler.state.length == 0.75  # Expansion is capped.
    ask_and_tell(5.8)  # An absolute improvement of 0.2 is still below 10% of 6.
    assert sampler.state.length == 0.375 and not sampler.state.restart_required
    ask_and_tell(5.8)
    assert sampler.state.length == 0.1875
    assert sampler.state.restart_required

    for _ in range(2):
        ask_and_tell(10.0)
    assert sampler.restarts == 1 and sampler.state.length == 0.5
    assert sampler.y == [10.0, 10.0]
    assert len(sampler.seen) == 8 and sampler.state.best == 10.0
    ask_and_tell(8.0)
    assert len(sampler.model.train_inputs[0]) == 2
    ask_and_tell(6.0)
    assert sampler.state.length == 0.75


def test_turbo_resume_checks_each_region_setting_and_accepts_implicit_lengths(botorch, tmp_path):
    folder = tmp_path / "run"
    run("turbo", Quadratic(), folder, budget=2)
    path = folder / "experiment.json"
    saved = json.loads(path.read_text())
    config = saved["optimizer_settings"]
    problem = Quadratic()

    for key, value in TURBO_DEFAULTS_2D.items():
        assert config[key] == value
        changed = config | {key: value * 2}
        path.write_text(json.dumps(saved | {"optimizer_settings": changed}))
        with pytest.raises(ResumeError, match="optimizer_settings"):
            run("turbo", problem, folder, resume=True, extend_budget=3)
    del config["length_max"]
    path.write_text(json.dumps(saved))
    with pytest.raises(ResumeError, match="optimizer_settings"):
        run("turbo", problem, folder, resume=True, extend_budget=3)
    assert not problem.calls

    del config["length_min"], config["length_initial"]
    path.write_text(json.dumps(saved))
    result = run("turbo", problem, folder, resume=True, extend_budget=3)
    assert result["replayed_evaluations"] == 2 and len(problem.calls) == 1


def test_turbo_resume_across_natural_restart(botorch, tmp_path):
    class Cone(Quadratic):
        """The baseline is optimal, so the first region cannot improve."""

        @staticmethod
        def loss(design):
            x, y = design
            return math.hypot(x + 1, (y - 20) / 5)

    # Seven contractions after 28 non-improving proposals trigger a new region.
    options = settings("turbo", initial_points=2, candidates=16)
    reference, before, restart, after = Cone(), Cone(), Cone(), Cone()
    expected = run("turbo", reference, tmp_path / "reference", budget=34, **options)
    folder = tmp_path / "run"
    pending = run("turbo", before, folder, budget=30, **options)["turbo_state"]
    assert pending["restart_required"] and pending["restarts"] == 0
    assert pending["length"] == 0.8 / 2**7
    first = run("turbo", restart, folder, resume=True, extend_budget=31, **options)["turbo_state"]
    assert not first["restart_required"]
    assert (first["restarts"], first["local_evaluations"], first["length"]) == (1, 1, 0.8)
    assert restart.calls == reference.calls[30:31]
    result = run("turbo", after, folder, resume=True, extend_budget=34, **options)
    assert before.calls + restart.calls + after.calls == reference.calls
    assert result["new_attempts"] == 3 and result["best_objective"] == 0.0
    assert result["best_design"] == reference.initial_design()
    state = result["turbo_state"]
    assert state == expected["turbo_state"]
    assert (state["restarts"], state["local_evaluations"], state["length"]) == (1, 4, 0.8)
