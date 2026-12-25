"""Constrained qLogNEI batches selected with sequential conditioning.

Reference: https://botorch.org/docs/v0.16.1/tutorials/closed_loop_botorch_only
"""

from ..constrained import ConstrainedBayesianSampler


class QNoisyConstrainedEISampler(ConstrainedBayesianSampler):
    method = "qnei"

    def _model_batch(self):
        lib, torch, np = self.lib, self.torch, self.np
        sampler = lib["SobolQMCNormalSampler"](
            sample_shape=torch.Size([self.settings["mc_samples"]]),
            seed=int(self.rng.randint(2**31)),
        )
        self.acquisition = lib["qLogNoisyExpectedImprovement"](
            model=self.model,
            X_baseline=torch.tensor(self.x, dtype=torch.double),
            objective=lib["GenericMCObjective"](
                lambda samples, X=None: samples[..., 0]
            ),
            constraints=[
                lambda samples, index=index: samples[..., index]
                for index in range(1, len(self.constraint_names) + 1)
            ],
            sampler=sampler,
            prune_baseline=False,
            eta=self.settings["constraint_eta"],
        )
        bounds = torch.tensor(
            [[0.0] * self.problem.dimension, [1.0] * self.problem.dimension],
            dtype=torch.double,
        )
        selected, _ = lib["optimize_acqf"](
            acq_function=self.acquisition,
            bounds=bounds,
            q=self.settings["batch_size"],
            num_restarts=min(
                self.settings["acquisition_restarts"], self.settings["candidates"]
            ),
            raw_samples=self.settings["candidates"],
            sequential=True,
            options={
                "batch_limit": self.settings["acquisition_batch_limit"],
                "maxiter": self.settings["acquisition_maxiter"],
            },
        )
        points = selected.detach().cpu().numpy()
        if not np.all(np.isfinite(points)):
            raise RuntimeError(
                "BoTorch returned nonfinite constrained acquisition candidates"
            )
        novel = bool(self._novel(points).all())
        for index, point in enumerate(points):
            novel = novel and bool(self._novel(points[index + 1 :], [point]).all())
        if not novel:
            self.acquisition_fallbacks += 1
            pool = self._sobol(self.settings["candidates"])
            pool = pool[self._novel(pool)]
            if not len(pool):
                return pool
            selected, _ = lib["optimize_acqf_discrete"](
                self.acquisition,
                q=min(self.settings["batch_size"], len(pool)),
                choices=torch.tensor(pool, dtype=torch.double),
                unique=True,
                max_batch_size=self.settings["acquisition_chunk_size"],
            )
            points = selected.detach().cpu().numpy()
        return np.clip(points, 0.0, 1.0)
