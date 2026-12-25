# FlowField as a benchmark suite

FlowField exposes a problem as a callable with declared bounds, a baseline,
named physical objectives, constraints, status and provenance. An external
optimizer needs only this interface; it does not need to assemble OpenFOAM
cases, choose a solver command, or import the built-in optimization algorithms.

This structure follows the design principles in Olarte Rodríguez et al.,
*MECHBench: A Set of Black-Box Optimization Benchmarks originated from Structural
Mechanics*, arXiv:2511.10821v1, especially Sections 2.1–2.3 and Figure 1. The paper
is a design reference. Its crash models, physical units and solver installation
instructions are not requirements for FlowField.

## Start without CFD

Install from a checkout with Python 3.10 or later:

```bash
python -m pip install -e .
flowfield list
flowfield list --level 1 --kind cfd --details
flowfield describe P002
flowfield decode --problem P002 --x .5 .5 .5 .5 .5 .5 .5
```

`python -m flowfield` is equivalent to `flowfield`. Discovery loads only static
metadata. Inspection constructs only the selected problem and validates its
configuration; it does not check the runtime, create directories or execute
CFD. The catalog reports installation extras, required external inputs and
model limitations. `describe` reports actual configured dimensions, bounds,
baseline, configuration fingerprint and objective instance identity.

```python
from flowfield import create_problem, describe_problem, list_problems, problem_info

ids = list_problems(level=2)              # ('P001', 'P002')
print(problem_info('P002').objective)     # Static catalog description
print(describe_problem('P002')['dimension'])
problem = create_problem('P002', output_root='runs/my-cases')
x = problem.initial_design()
geometry = problem.decode(x)            # Pure, no files or solver
```

A configuration mapping or JSON file can be supplied to both `create_problem`
and `describe_problem`. For P003/P007/P012 it also controls the design-field dimension.
Each problem's `config.py` groups fields by geometry, physical parameters,
initial conditions, boundary conditions, mesh/discretization, solver controls,
objectives/constraints, and diagnostics/output. Topology problems also separate
filtering and projection settings. Comments identify conditions defined in case
generators or reference data. These are source sections; configuration JSON
remains flat. Construct configuration objects with keyword arguments, since
dataclass field order follows these sections.
Fixed-dimensional problems retain their physical parameterization. Continuous
built-ins retain their existing [0,1] bounds, and integer paths retain their
integrality and graph constraints. MECHBench's [-5,5] coordinates are a convention,
not a reason to change the meaning of existing FlowField experiments.

## Evaluate independently of an optimizer

Install the extra reported by `problem_info(...).extra`, if any, and provide
OpenCFD OpenFOAM v2312 through the existing native or Docker runtime. For example:

```bash
flowfield evaluate --problem P000 --x .5 .5 --output runs/designs --backend native
flowfield generate --problem P002 --case runs/p002-inspect
flowfield run runs/p002-inspect --backend native
flowfield extract runs/p002-inspect
```

Omit `--x` to use the declared baseline. Use `--design design.json` with a JSON
array for large fields. `--config config.json` selects a validated configuration.
`run` and `extract` read the problem ID and configuration from the case manifest;
`--problem` can assert the expected ID. A mismatched case is rejected by the
shared immutable-input checks. Runtime overrides are optional: omitting them
preserves the selected problem's timeout and backend defaults.

CLI results are JSON, so other programming languages can submit designs and
consume results without importing Python classes. `evaluate` makes one call to
the problem. The scalar, vector objectives and constraints all come from that
same evaluation. `extract` parses a saved case without executing the solver or
consuming another evaluation. Evaluation roots may contain multiple uniquely
named cases; standalone case destinations must be new.

```python
# Run only after the selected problem's simulation/data requirements are met.
value = problem(x)                       # One evaluation, scalar to minimize
raw = problem.last_result               # Same call: no extra simulation
print(raw['objectives'], raw['constraints'], raw['status'])
```

P004 requires `--dataset` or `--model`; it never substitutes hydraulic scores
for current density. P004-hydraulic is a separate CFD benchmark. P008 can run
baseline diagnostics without calibration, but optimization requires a frozen
qualified EWM calibration. Setup errors are rejected before starting an
experiment or creating its output directory.

## P012 biomimetic cooling-channel topology

P012 reconstructs the 2D water/aluminum flow and heat topology problem from
Liu et al., Applied Thermal Engineering 251 (2024) 123633. It provides SC,
DC and ODC port arrangements, 400 design controls, Helmholtz filtering,
tanh projection and a projected fluid-volume cap of 0.5. All three default
baselines passed actual OpenFOAM v2312 solves and saved-field verification.
The shared optimization interface was exercised with three real evaluations.

This is a provisional reconstruction: source temperature, filter radius,
Re reference length and objective normalization are declared assumptions.
It uses conservative heat conduction in place of the printed k*laplacian(T).
The original SNOPT layouts and separate 3D PEC study are not reproduced.
See [setup](../benchmarks/P012/README.md),
[model specification](../benchmarks/P012/specification.json), and
[verification](../benchmarks/P012/verification.json).

```bash
flowfield evaluate --problem P012 --config benchmarks/P012/default-config.json \
  --output runs/p012-baseline --backend docker
flowfield optimize --problem P012 --optimizer cmaes --population 8 \
  --budget 25 --seed 42 --output runs/p012-cmaes-42 --backend docker
bash scripts/p012_native.sh evaluate --output runs/p012-native-001
```

### P007/P012 constrained optimization campaigns

P007 and P012 support `alcmaes`, `furbo`, `qnei`, `scbo` and `sres` with
the unpenalized weighted objective and the explicit constraint
`fluid_volume = projected_volume_fraction - volume_limit <= 0`. The default
limits are 0.635 for P007 and 0.5 for P012. These methods can evaluate infeasible
designs during their search; their best feasible result is recorded separately.
The JSON journal preserves the legacy scalar as `penalized_objective`.

Install the numerical dependencies in the checkout's virtual environment:

```bash
.venv/bin/python -m pip install -e '.[p007,p012,optim,cbo,ioh]'
```

The Linux/native launcher below runs five optimizer workers in parallel, each
pinned to a distinct physical core allowed by the session's CPU affinity.
P007 completes first, then P012 starts; each worker evaluates seeds 42–46
sequentially. Results go to separate `runs/p007/` and `runs/p012/` folders. Every run
gets 200 evaluation attempts, including its baseline and failed attempts:
50 runs and at most 10,000 attempts overall. It uses the default coarse meshes,
P007 scheme 4 (128 controls) and P012 SC scheme 3 (400 controls). P012 remains
a provisional reconstruction; optimization on its default mesh is a screening
study. Each campaign uses a fresh directory and preserves earlier results.

To stop an older combined campaign before using separate folders, run the
Linux helper with its exact output path (without the `.pid` or `.log` suffix):

```bash
.venv/bin/python scripts/stop_p007_p012_campaign.py "$flowfield_campaign"
```

Here `flowfield_campaign` is the output path from the previous combined launch.
The helper verifies process identities, stops the launcher and its native
optimizer/CFD descendants, and retains existing result files. It does not
signal the terminal's process group or unrelated campaigns.

```bash
cd ~/FlowField
mkdir -p runs/p007 runs/p012
flowfield_tag="constrained-$(date +%Y%m%d-%H%M%S)-$$"
flowfield_launch="runs/separate-p007-p012-${flowfield_tag}"
nohup bash -c '
  tag=$1
  failed=0
  for problem in P007 P012; do
    lower=$(printf "%s" "$problem" | tr "[:upper:]" "[:lower:]")
    output="runs/$lower/$tag"
    echo "$(date -Is) START $problem output=$output"
    bash scripts/p007_p012_constrained.sh --parallel --problems "$problem" \
      --budget 200 --seeds 42 43 44 45 46 --backend native \
      --timeout 14400 --failure-penalty 1000000 --output "$output" \
      > "$output.log" 2>&1
    code=$?
    echo "$(date -Is) END $problem exit=$code"
    if [ "$code" -ne 0 ]; then failed=1; fi
  done
  exit "$failed"
' _ "$flowfield_tag" > "$flowfield_launch.log" 2>&1 < /dev/null &
echo $! > "$flowfield_launch.pid"
tail -n 30 -f "$flowfield_launch.log"
```

The launcher checks dependencies, constraints, OpenFOAM and CPU availability
before starting any CFD. Add `--check-only` to run only these checks.
Set `FLOWFIELD_OPENFOAM_BASHRC` if OpenCFD v2312 is installed outside
`$HOME/OpenFOAM/OpenFOAM-v2312/etc/bashrc`. Omit `--parallel` for sequential
execution, which also supports `--backend docker`. Use `--problems P012`
and `--config benchmarks/P012/dc-config.json` for a separate DC campaign.
Per-optimizer `campaign.log` and `campaign.pid` files sit under each problem's
campaign directory; each seed also gets its own log. Both problem campaigns
use the same five allowed physical cores at different times. A failed baseline stops
that optimization run before further proposals. The parallel worker continues
with the next seed and reports an overall failure status if any run failed.
The explicit failure penalty allows later failed CFD attempts to count toward
the budget without becoming valid objective observations or feasible winners.

## P011 tapered PEMFC channels

P011 reconstructs the coupled 3D two-phase tapered-channel model from Li et al.,
Renewable Energy 264 (2026) 125531. Four independent endpoint widths determine
the eight printed dimensions; reciprocal heights enforce 1 mm² inlet/outlet
sections. The scalar objective is `100000 * cathode_pumping_power / gross_power`.
Named raw objectives retain pumping power and negative gross electrical power.

Revision v10 is the current default. It uses effective transfer coefficients 1,
hydrogen/oxygen orders 0.5/1 and CL porosity 0.3 from the exact cited Xia2021
model, while retaining the target paper's explicit exchange currents and
concentration references. The default implements the printed constant-reference
current law (zero activation energies) and retains OCV 1.18 V. V9 evaluates PEM
conductivity at saturated-vapor hydration 14.003 while retaining conservative
water transport and local catalyst-layer hydration. This fixed wet-conductivity
approximation follows the paper's wetted-PEM assumption; it does not prescribe
the transported water state. Explicit all-ionomer and vapor-only water modes
test alternative interpretations. These are declared reconstruction choices, not a recovered
author model. [The frozen default](../benchmarks/P011/configs/v10/default.json)
is shared by direct evaluation and both benchmark regimes.

V8 also fixes a demonstrated Darcy convention error: gas and liquid transport
use superficial velocity, so porous mobility is `K/mu`, with the gas relative
permeability applied separately. The former extra `1/porosity^2` gave 6.25 times
too much GDL mobility at porosity 0.4. Five production OpenFOAM slab checks
and independent unit checks verify the correction; see
[Darcy verification](../benchmarks/P011/darcy-verification.json).
V8 additionally uses the physical momentum diagonal in pressure interpolation,
including inlet/wall pressure gradients, conservative face fluxes and channel
liquid mobility. Relaxation remains in the momentum predictor only. This removes
the measured dependence of converged pressure on a numerical solver setting.
The old discretization is selectable as `legacy_relaxed`; new cases use
`physical_diagonal`. Source/configuration identities distinguish the revisions.

The legacy inputs are pinned in an
[explicit compatibility configuration](../benchmarks/P011/configs/legacy-v6-default.json).

V10 also grades the anode catalyst layer toward the PEM and uses symmetric
3/5/7-cell membrane grading, resolving an independently demonstrated thin
reaction-layer error. Cells remain fixed across designs at 9,360/33,984/91,008.
All 103 P011 tests and 25 local CFD cases pass numerical audits. CFC/IGA
medium-to-fine changes stay below 1.49%, and their orderings are resolved.
Fine current is 1.079746/1.250173 A/cm² and cathode port pressure is
4.98960/6.36495 Pa. The IGA scalar is still 10.17% worse than CFC, opposite
to the paper. These results and the remaining physical assumptions are in
[the current validation report](../benchmarks/P011/reconstruction-validation.json).
Paper agreement fails; numerical convergence and the change of defaults do
not establish readiness to restart the benchmarks.
Use fresh case/output directories when changing revisions or configurations.

The historical v8 study passed independent field/history checks in all seven
reference cases. Fine CFC gives **0.914794 A/cm² and 4.96644 Pa**, versus paper
**1.2021 A/cm² and 14.23 Pa** (errors -23.90% and -65.10%). Fine IGA gives
**0.962013 A/cm² and 6.31079 Pa**, versus **1.4307 A/cm² and 16.05 Pa**.
The IGA scalar objective is **20.83% worse than CFC** on fine. Its ordering
persists on all three grids and the gap exceeds the combined medium-to-fine
changes; this is a numerically resolved disagreement with the published
improvement, not validation of that improvement. Absolute current changes by
2.012%/2.304% from medium to fine (CFC/IGA), exceeding the declared 2% screen;
pressure changes by 1.424%/1.522%. No mesh-independence claim is made.

All **89 P011 tests** pass. The full coupled relaxation 0.5/0.25 check changes
current by 2.13e-10 and pressure by 8.41e-8 relative. The saturated-conductivity
sensitivity still gives only 0.973036 A/cm² and 4.70269 Pa on coarse. Local
hydration is a supplementary model and does not enforce a permanently saturated
reading of the paper's membrane assumption. Missing material/boundary settings
and the pressure sampling convention remain unresolved. **Benchmark restart is
not recommended.** See [integration evidence](../benchmarks/P011/verification_logs/integration-v8/summary.json),
[coupled relaxation evidence](../benchmarks/P011/verification_logs/coupled-relaxation-v8/comparison.json),
and [pressure diagnostics](../benchmarks/P011/verification_logs/pressure-reference-v8/holdout-source-comparison.json).

The following v6 evidence is historical. Revision v6 made the oxidation/reduction transfer coefficients, concentration
references and reaction orders independent at each electrode. It records the
effective-coefficient convention explicitly. The retained legacy
0.5 assumptions predict an ideal isothermal power of only 3.48776 mW/cm²,
consistent with the old CFD baseline of 3.37403 mW/cm² versus the paper's
480.84 mW/cm². The target paper omits numerical coefficients and kinetic
reference temperature. The implementation and historical sensitivity checks are
recorded in [kinetics-verification.json](../benchmarks/P011/kinetics-verification.json);
they do not establish a validated replacement parameter set.

The user supplied the full text of the exact cited
[Xia et al. (2021) model](https://doi.org/10.1016/j.enconman.2021.114707).
Page 5, Table 2 and Eqs. 14–17 specify effective coefficients 1, hydrogen/oxygen
orders 0.5/1, OCV 1.1 V and CL porosity 0.3. The exponents use F without a
separate electron-count factor. Xia reports different exchange currents and
concentration references; those values do not replace the target's explicit
inputs. Its kinetic reference temperature and activation energies remain absent.

Two explicit full configurations borrow only those missing closures:
[constant j0](../benchmarks/P011/configs/li2026-xia2021-constant-j0.json) sets
both activation energies to zero, following the published constant-jref law;
[assumed Arrhenius](../benchmarks/P011/configs/li2026-xia2021-assumed-arrhenius.json)
retains the reconstruction's assumed 20/66 kJ/mol and 343.14 K reference.
Neither establishes the authors' actual Fluent inputs. Both 9,360-cell CFC
checks passed: constant j0 gives 275.59147 mW/cm² and 4.76300 Pa after 381
iterations; assumed Arrhenius gives 280.15290 mW/cm² and 4.76437 Pa after 379.
The power difference is 1.65514%, with the declared reference temperature fixed
at 343.14 K; this does not exclude other unreported temperature normalizations.
The 33,408-cell constant-j0 baseline also passed after 398 iterations, producing
287.95266 mW/cm² and 4.99926 Pa. Relative to coarse, power changes by 4.48533%,
pressure by 4.96034% and objective by 0.454618%. Power remains 40.11466% below
the paper. At that historical stage, 61 P011 tests passed. See
[the validation record](../benchmarks/P011/xia2021-validation.json) for saved-field
checks and hashes, and the
[saved-field loss diagnosis](../benchmarks/P011/verification_logs/xia2021-v6/independent-audit/xia-field-diagnosis.json)
for the coarse model's activation and resistance losses. At that stage defaults were
unchanged; those checks did not establish mesh independence, a validated
replacement default or readiness to restart the benchmark.

The separate [historical coefficient-only comparison](../benchmarks/P011/higher-current-mesh-verification.json)
is complete for CFC and the supplied CMA-ES design on coarse, medium and fine
grids. With only cathode reduction coefficient 1 and other legacy inputs,
the candidate lowers fine-grid objective by 14.2692% and pressure by 13.8882%.
Both orderings persist on all three grids and their fine gaps exceed the sums
of absolute medium-to-fine changes. The 0.4445% power gain remains unresolved:
its 1.6389 mW/cm² gap is below the combined 13.6428 mW/cm² refinement change.
This empirical pair comparison does not validate the later Xia configuration
or reproduce the paper. All local CFD runs for this investigation are complete.

The December 4 reference audit also checked the cited model lineage and the
authors' related patent, CN117669139A. The patent confirms the tabulated
exchange currents are volumetric; it supplies no missing kinetic coefficients.
Xia's Eq. 27 confirms the 4F oxygen-feed denominator, but still omits inlet
reference current. Its printed hydrogen/oxygen references appear transposed,
and its Springer hydration polynomial prints 17.18 instead of the original
17.81. These issues and the missing membrane conductivity closure are recorded
in [the investigation](../benchmarks/P011/kinetics-investigation.md) and
[source audit](../benchmarks/P011/reference-audit.json).
The [isolated hydraulic checks](../benchmarks/P011/hydraulics-verification.json)
verify convergence of the bulk channel resistance, while exposing additional
mesh sensitivity of pressure at the uniform inlet. Passing conservation checks
alone does not qualify that pressure objective as mesh independent.

```bash
python -m pip install -e '.[p011,optim,ioh]'
flowfield describe P011
flowfield p011 reference
flowfield p011 kinetics
flowfield p011 generate --design IGA --case runs/p011-iga
flowfield run runs/p011-iga --backend docker --timeout 14400
flowfield optimize --problem P011 --optimizer cmaes --population 8 \
  --budget 40 --seed 42 --backend docker --timeout 14400 \
  --output runs/p011-cmaes --ioh
```

Use native v2312 instead of Docker when loaded. Baseline and tapered cases pass
the numerical gates, and the framework/IOH smoke run completed two CFD evaluations.
This is a provisional reconstruction: missing source closures are declared in
[the paper specification](../benchmarks/P011/paper-spec.json). Its default power
prediction differs substantially from the paper, and coarse/medium pressure
changes do not establish mesh independence. See the separate numerical and
paper-comparison outcomes in [verification.json](../benchmarks/P011/verification.json).
The paper's GA/IGA is not implemented; existing framework optimizers operate on
this explicitly identified CFD reconstruction.

Model revision `tapered-pemfc-two-phase-v2` fixes a charge Newton line search
failure near the preferred `1e-10` residual target. A stalled solve retains its
current iterate only after recomputing its residual and passing the existing
strict `<1e-7` charge gate. Butler–Volmer assembly uses `sinh`/`cosh` to avoid
subtracting nearly equal exponentials. Final conservation and saved-field
checks are unchanged. The exact geometry that failed on Rivium now converges
locally in 552 iterations; the square baseline remains numerically unchanged.
See [charge solver verification](../benchmarks/P011/charge-newton-verification.json)
for the original failure, patched runs and regression evidence.

Generate new cases with this revision. An optimization journal containing an
unpenalized failed evaluation cannot be resumed by the current framework, and
changing the model revision also changes the experiment identity. Preserve
the old directory and start a fresh proof-of-concept run after updating the
source on the execution host:

```bash
cd ~/FlowField
.venv/bin/python -m flowfield optimize \
  --problem P011 --optimizer cmaes --budget 20 --population 4 --seed 42 \
  --mesh coarse --backend native --timeout 14400 --ioh \
  --failure-penalty 1000000 --output runs/p011-cmaes-poc-002
```

The explicit penalty allows subsequent candidate simulation failures to count
against the attempt budget without stopping the search. Failed candidates
remain recorded as failures; a qualified baseline is still required.

Model revision `tapered-pemfc-two-phase-v3` changes the mesh policy after a
controlled check found a 4.06% objective jump for a `1e-8 mm` width change in v2.
Transverse background points now stay at fixed physical coordinates; endpoint
knots add local refinement instead of repartitioning whole intervals with
`ceil`. Coarse/medium/fine transverse spacings are `0.125`, `1/12`, and
`0.0625 mm`. The square baseline has 10,880, 37,632, and 101,376 cells,
respectively. Geometry diagnostics record the policy, background spacing,
endpoint fitting, and remaining approximation errors.

The v3 coarse baseline and both `+/-1e-8 mm` outlet-width perturbations retain
10,880 cells and pass the full CFD qualification. Their relative objective
differences are below `2e-8`, compared with the previous 4.06% jump. The v3
baseline objective is approximately 140.5512; values from the old coarse mesh
must not be pooled with it. See
[mesh-policy verification](../benchmarks/P011/mesh-policy-verification.json).

This repair preserves the orthogonal staircase formulation and all acceptance
limits. Local knot merging, material classification, and a shared transverse
grid still introduce discretization effects; refinement checks are required
for close design rankings. The tested taper `[0.7, 1.3, 1.5, 0.8] mm` changes
objective by 0.77% under a `-1e-8 mm` cathode-outlet perturbation on the coarse
grid, and by 24.8% from coarse to medium. The baseline changes by 5.04% from
coarse to medium. Therefore v3 fixes the identified baseline repartitioning
bug but does not qualify the full model for physical design or algorithm
ranking; v3 campaigns remain historical evidence. The
repair does not establish global smoothness, mesh independence, or agreement
with the paper. Existing v1/v2 cases and
campaigns are historical evidence. These v3 observations are retained as the
diagnosis that motivated the replacement below.

Model revision `tapered-pemfc-two-phase-v5` replaces material-classified
staircases with a body-fitted mesh. Every axial plane follows the prescribed
channel widths and heights. Each resolution has fixed connectivity and
material labels across designs: 9,360 coarse cells, 33,408 medium cells, and
88,704 fine cells. Endpoint areas and tapered channel volumes are measured
from the actual mesh vertices. Tiny design perturbations move vertices
continuously without adding or removing cells.

The initial v4 body-fitted study exposed a separate through-plane error:
its catalyst layers had 1/1/2 cells across coarse/medium/fine. The qualified
fine baseline changed gross power by 0.354%, exceeding the approximately
0.198% power span among the tested medium designs. That incomplete study is
preserved as superseded evidence and does not qualify a benchmark restart.
Controlled tests held neighboring GDL/membrane spacing fixed and compared
1/2/3/4 catalyst cells for the baseline, GA and strong taper. The final 3-to-4
cell power changes were 0.0263–0.0285%; GA versus baseline and GA versus
strong taper resolved, while baseline versus taper remained unresolved.

The v5 schedule therefore refines catalyst layers as 2/3/4, GDLs as 4/6/8,
and the membrane as 3/4/5 cells. Refining adjacent layers preserves the
unchanged minimum interpolation weight of 0.1; refining only the catalyst
layer on the old coarse grid failed that quality gate. All 72 corner and
representative mesh preflights passed, and their mesh bytes match final v5.

The coupled solver now uses corrected face-normal diffusion and
coefficient-aware least-squares reconstruction across material interfaces.
Charge Newton includes the full corrected diffusion Jacobian. Liquid
transport uses bounded face reconstruction and an implicit receiving-cell
capillary derivative, preserving the same donor-cubed nonlinear flux while
avoiding dry-cell stalls and capillary two-cycles. Independent saved-field
audits reconstruct the polyhedral geometry and corrected fluxes, including
liquid constitutive fluxes. Physical constants, objective definitions, and
convergence/conservation thresholds remain unchanged. The non-orthogonality
quality limit changes from 10 to 65 degrees to accommodate the corrected
operators; other mesh limits are unchanged.

All four additional extreme-width CFD stress cases passed the unchanged
physical qualification. A paired strong-taper check displaced one endpoint
width by plus/minus `1e-8 mm`; connectivity and material labels remained
identical, and the largest relative objective change was `2.15e-9` (below
the declared `1e-6` limit). These continuity/stress checks are separate from
the ranking matrix. The isolated verification package also passed all 502
software tests.

The v5 verification compares the same eight fixed designs on all three levels,
including reference geometries and candidates from the supplied v3 campaigns.
Its predeclared criteria require medium-to-fine changes no greater than 2%
for objective and pressure drop, and 1% for gross power. Pairwise rankings
are called resolved only when the fine-mesh gap exceeds the sum of the two
absolute medium-to-fine shifts; smaller differences remain unresolved.
Multi-objective qualification also requires the representative GA/strong-taper
contrast to resolve jointly in pressure and gross power. An all-unresolved
power study cannot pass merely because no resolved reversal was detected.
These shifts are empirical sensitivity estimates, not rigorous error bounds or
proof over untested designs. The numerical check does not establish agreement
with the paper's power predictions or supply its missing physical closures.

The completed v5 study passed all 24 coupled cases, with no rejected results.
Maximum medium-to-fine changes were 1.7183% for the objective, 1.7547% for
pressure drop, and 0.03607% for gross power. All 28 observed pair orderings
matched across the three mesh levels for each metric. Of those comparisons,
21 objective, 21 pressure and 15 power pairs were resolved by the declared
criterion; none reversed. Fifteen pairs resolved jointly in pressure and power,
including the required GA/strong-taper contrast. Both selected-design benchmark
qualification checks passed. The six separate continuity/stress cases also
passed, bringing the final v5 coupled verification total to 30 cases.

| Fixed design | Coarse objective | Medium objective | Fine objective |
| --- | ---: | ---: | ---: |
| Baseline | 140.095209 | 147.045544 | 149.292888 |
| Strong taper | 133.588129 | 140.918248 | 143.339596 |
| Supplied LQCMAES candidate | 136.501044 | 143.718536 | 146.082892 |
| Supplied near-baseline candidate | 140.097566 | 147.048049 | 149.295437 |
| Supplied pressure-drop outlier | 144.220984 | 151.407751 | 153.742991 |
| Paper IGA geometry | 173.891917 | 182.537711 | 185.462070 |
| Paper GA geometry | 175.047914 | 183.839479 | 186.799977 |
| Supplied highest-output candidate | 186.816528 | 196.449547 | 199.707596 |

Strong taper improves the objective over baseline by 4.645%, 4.167%, and
3.988% on coarse, medium, and fine respectively; this comparison is resolved.
The supplied LQCMAES candidate also scores lower on all three grids, but its
fine objective gap of 3.2100 is below the combined refinement shifts of 4.6117.
That pair remains unresolved in objective, pressure, and power. Small differences
must retain this qualification when interpreting a new benchmark or its winners.

An independent audit integrated saved inlet velocity over actual mesh-face
area vectors for all 24 cases. The cathode inlet flow is constant to roundoff,
supporting pressure drop as a proxy for the implemented cathode pumping power.
This does not establish total anode-plus-cathode pumping. Full acceptance,
source identity, field-audit, and unresolved-pair records are in
[body-fitted-verification.json](../benchmarks/P011/body-fitted-verification.json).
This numerical study does not repair the large paper-power discrepancy.

These are historical v5 mesh results with the legacy kinetic assumptions.
They do not establish mesh independence for a different kinetic parameter set.
Keep model revisions and physical configurations in separate output directories;
do not resume or pool campaigns across them. Validation uses local OpenCFD
v2312 on ARM64; native Rivium execution is a separate environment. The current
P011 runtime and optimization entry point no longer import P006 helpers, and
the startup regression test checks them with P006 imports deliberately blocked.
The earlier isolated v5 package's dependency workaround is no longer required
for this checkout.

## P006 search resolution and reference rechecks

P006 supports explicitly cheaper search configurations. Its default remains
`mesh=coarse`, `field_tolerance=1e-5`; existing case and optimizer identities are
unchanged. These presets all use a 3500-iteration cap and two MPI ranks:

| Configuration in `benchmarks/P006/` | Mesh | Baseline cells | Field-change limit |
| --- | --- | ---: | ---: |
| `reference-config.json` | `coarse` | 13,104 | `1e-5` |
| `search-tolerance-config.json` | `coarse` | 13,104 | `1e-4` |
| `search-config.json` | `screening` | 9,072 | `1e-4` |
| `search-coarse-config.json` | `screening-coarse` | 7,056 | `1e-4` |

The recorded local OpenCFD v2312/ARM64 baseline checks with two MPI ranks passed full coupled
convergence and independent saved-field verification:

| Mesh / field limit | Solver iterations | Temperature spread | Difference from reference |
| --- | ---: | ---: | ---: |
| `coarse` / `1e-5` | 1,973 | 0.813470 K | reference |
| `screening` / `1e-4` | 2,734 | 0.798144 K | -1.88% |
| `screening-coarse` / `1e-4` | 2,053 | 0.803560 K | -1.22% |

See [recorded validation evidence](../benchmarks/P006/search-verification.json).
The difference is not monotonic with mesh size, and these baseline comparisons
do not establish accuracy across optimized designs or grid independence.
The tolerance-only preset also passed a continuation from the completed
reference state; that continuation is not a cold-start speed benchmark.
Validation jobs overlapped initially and one was paused, so their elapsed
times are not a controlled runtime comparison. Fewer cells can require more
iterations, as the `screening` baseline demonstrates.

A subsequent native run on Rivium stopped during momentum continuation with
`Gas-mass preconditioner failed: 0.00182144741417`. This is an inner linear
solve failure, not exhaustion of the outer 3500-iteration budget. The local
baseline checks therefore do not establish portable startup robustness.
The gas-mass correction now retries a failed GMRES(80), limited to 800 steps,
once with GMRES(320), limited to 3200 additional steps, using the same operator
and the previous approximation. The true linear residual is recomputed, the
`1e-4` failure limit is retained, and a failed retry still rejects the case.
Normal successful solves keep the original path. Retry messages appear in
the console and solver log. This bounded fallback needs a fresh pilot on the
target machine before a campaign; existing cases contain their own solver
sources and do not pick up the change. Keep the failed run for diagnosis and
use a new output directory rather than resuming its failed baseline.
The [retry verification record](../benchmarks/P006/gmres-retry-verification.json)
covers manufactured stagnation recovery, singular-system rejection, analytic
phase flow in serial/MPI including an empty fluid rank, and a qualified coupled
continuation. It does not reproduce the failed native cold-start matrix.

A later Rivium baseline reached the 3500-iteration cap with full momentum but
heat still off (`field_change=0.146`, local phase balances `0.113` and `0.0468`).
That state is not close to final acceptance, and BO had not started evaluating
new designs. Raising only the final field-change tolerance cannot bypass the
earlier momentum and heat activation checks.

Continuation now preserves a completed partial momentum/heat stage when the
final history and completion status agree at the target voltage. In particular,
a completed state at `momentum_fraction=1`, `thermal_active=false` keeps those
values instead of repeating the entire momentum ramp. At a budget boundary
where the solver announced a new stage after saving the history, continuation
conservatively restores the last stage actually solved. No convergence status
is inherited: all five final samples and saved-field checks must pass again.
Older states without stage evidence and explicit lower starting voltages keep
normal initialization. Use a new same-geometry case with `--initial-state`;
optimizer `--resume` does not retry a failed baseline or import this continuation.

A local experiment partitioned two ranks through the membrane to keep each
fluid network local. It reduced flow linear iterations and passed a full
coupled warm-start check, but its cold start lingered at an intermediate
momentum stage. It has not established faster cold-start qualification and is
not adopted as the default; generated cases retain Scotch decomposition.
The [continuation verification record](../benchmarks/P006/continuation-stage-verification.json)
separates the five-step partial-stage restart smoke test from the qualified
warm partition test and the deliberately interrupted cold experiment.

<<<<<<< HEAD
If a completed continuation still oscillates above the field-change limit,
use a short diagnostic continuation before raising the budget again. The solver
now prints `P006 changes:` with normalized updates for `T`, `sg`, `p`, `Ul`,
`Ug`, and `lambda`, identifies the largest component, and shows charge/energy
errors and heat activation. The same six numeric components are appended to
`history.csv` as `field_change_<field>`. Their maximum remains the existing
acceptance metric. They measure block-solve changes relative to the input after
Anderson acceleration, not differences between saved field directories.

After syncing the updated source, from the repository root:

```bash
.venv/bin/python scripts/diagnose_p006.py prepare \
  runs/p006/bo42-continuation-001/continuation \
  runs/p006/field-diagnostics-001 --iterations 200

.venv/bin/flowfield-p006 run --case runs/p006/field-diagnostics-001 \
  --backend native --timeout 3600

.venv/bin/python scripts/diagnose_p006.py report \
  runs/p006/field-diagnostics-001 --last 100
```

Preparation requires a completed source with reconstructed fields and a new
destination. It copies the exact geometry/configuration, changing only the
iteration budget unless `--processes` explicitly overrides the rank count,
and preserves verified momentum/heat activation without
inheriting qualification. It does not alter the source or run CFD. A 200-step
budget error is an expected possible diagnostic outcome; run `report` after
that error too. The report counts which components exceed the limit and dominate
the recent final-stage samples. It identifies a blocker, not its cause or a
convergence certificate. Old histories lack these columns and require a newly
generated case. The [diagnostic verification record](../benchmarks/P006/field-diagnostics-verification.json)
records a local two-rank coupled check.

The subsequent Rivium diagnostic identified liquid velocity as the largest
change in all 100 final samples (`3.50e-4` to `3.59e-4`), with pressure also above
the `1e-4` limit (`1.21e-4` to `1.36e-4`). Temperature, saturation, gas velocity,
hydration and the reported balance checks passed their limits. This identifies
the blocking fields, not the cause of their plateau. Do not infer that small
momentum residuals alone establish convergence of the coupled block iteration.

Use a serial comparison to test sensitivity to the MPI decomposition and flow
linear solve. Prepare it from the **same source as the parallel diagnostic**,
not from its newer final fields, so the starting state and budget match:

```bash
.venv/bin/python scripts/diagnose_p006.py prepare \
  runs/p006/bo42-continuation-001/continuation \
  runs/p006/field-diagnostics-serial-001 --iterations 200 --processes 1

.venv/bin/flowfield-p006 run --case runs/p006/field-diagnostics-serial-001 \
  --backend native --timeout 3600

.venv/bin/python scripts/diagnose_p006.py report \
  runs/p006/field-diagnostics-serial-001 --last 100
```

The serial flow projection factors the whole network directly; MPI uses local
factorizations in a distributed iterative solve. Changing rank count also
changes acceleration reductions, so a better serial result would demonstrate
numerical sensitivity, not by itself prove an MPI implementation bug. This
does not change the default two-rank optimization configuration or establish
serial cold-start robustness. `report` now includes Anderson norm, step-limit
and empty-history statistics in the same final-stage window. Rerun it on the
existing parallel case to obtain those statistics without another CFD solve.
The [serial comparison record](../benchmarks/P006/serial-diagnostic-verification.json)
documents a local pair with identical initial-field hashes and settings apart
from process count; both passed in 64 steps. The stalled native fields were not
available for that earlier test, so it verifies the workflow rather than a fix
for Rivium.

The subsequently supplied `p006-stalled-serial.tar.gz` reproduced the stalled
pressure/liquid-velocity iteration locally. Its immutable input hashes passed
verification, and its solver sources matched the code before this change.
A fresh 200-step serial continuation still failed; a longer unchanged control
remained unqualified through 476 steps and was deliberately stopped. Merely
increasing the Anderson history or restarting it again did not resolve the
tested stall.

The fully coupled stage now uses `1e-14` instead of `1e-10` for the relative
regularization of the Anderson least-squares system. The earlier momentum and
heat initialization retains `1e-10`. This changes the numerical acceleration,
not the equations, mesh, field-change calculation, coefficient/field bounds,
five-pass requirement or physical acceptance limits. From the uploaded final
fields, the production serial solver qualified in **106 additional steps** at
the unchanged `1e-4` field limit. Independent saved-field checks also passed.
A previously qualified coarse reference retained its stricter `1e-5` limit and
passed in 64 steps, with an objective difference of `1.18e-6 K`.
The two-process run from the same uploaded fields still exhausted its 400-step
budget without qualification. The demonstrated recovery is serial; this is
not a general MPI convergence fix and optimizer process defaults are unchanged.

After syncing the updated source to Rivium, use a fresh serial continuation:

```bash
p006_recovery="runs/p006/recovery-$(.venv/bin/python -c 'import uuid; print(uuid.uuid4().hex[:12])')"

.venv/bin/python scripts/diagnose_p006.py prepare \
  runs/p006/field-diagnostics-serial-97381184bb54 \
  "$p006_recovery" --iterations 400 --processes 1 &&
.venv/bin/flowfield-p006 run \
  --case "$p006_recovery" --backend native --timeout 3600
```

The archive's native serial solve took 228 seconds for 200 steps. That is a
measurement of this warm continuation, not a cold-start or optimizer-campaign
runtime estimate. The [stalled-state verification record](../benchmarks/P006/stalled-state-verification.json)
records the local reproduction and validation. These tests do not establish
convergence for every new design, native-hardware reproducibility, mesh
independence or agreement with the paper. Keep the acceptance limits unchanged
and verify the native continuation before restarting the optimization campaign.
=======
A subsequent fully coupled serial recovery on Rivium also exhausted 400 steps.
The user confirmed that its bundled solver used the proposed `1e-14` final-stage
Anderson regularization. Its final liquid-velocity and pressure changes were
`4.06e-4` and `1.44e-4`, respectively, against a `1e-4` field limit. A local
106-step pass with that setting therefore did not establish portable recovery.
Further direct-QR experiments passed independent least-squares checks in serial
and MPI, but full CFD remained sensitive: variants that qualified the original
saved state failed a `1e-8 Pa` starting-pressure perturbation with the identical
solver binary and otherwise identical inputs. These candidates are not adopted
as recovery fixes. The [sensitivity verification record](../benchmarks/P006/anderson-sensitivity-verification.json)
records completed failures separately from deliberately stopped experiments.
The nonlinear convergence problem remains unresolved; the observed objective
stability is insufficient to qualify the case or establish campaign readiness.
>>>>>>> p0011

Cell counts refer to the 1 mm manifold. Search meshes coarsen only the channel
length direction (nominal spacing 1.5 or 2 mm). They preserve the transverse
grid, all material layers, manifold interfaces, the branch sampling plane,
inlet flow and fixed topology across channel-width designs. Reduced grids
start at the existing `1e-6` momentum continuation stage, where numerical
pseudo-storage can regularize the initial pressure/saturation solve. This
avoids the zero-storage startup used by the reference grid; it does not
change the required final momentum fraction of 1.

The field-change limit measures change between nonlinear iterations, not
physical prediction error. `1e-4` is the maximum supported search limit.
Conservation and momentum limits remain at `1e-3` or tighter, charge acceptance
remains at `1e-6`, boundedness violations must be zero, and five consecutive
iterations must pass with full momentum and energy coupling at the requested
voltage. Independent saved-field checks still run. A 3500-iteration cap does
not guarantee convergence; failed or timed-out cases remain unqualified.

Cases, evaluation metadata and optimizer plans record `fidelity`, including
`purpose=search` and `reference_recheck_required=true` for reduced meshes or
relaxed field-change limits. A passing search case qualifies only under its
recorded settings. Mesh independence and preservation of design rankings
require comparison against reference results. Pilot the tolerance-only preset
first, then compare reduced meshes on the baseline and several varied feasible
designs before committing to a large optimization campaign.

Run a pilot on the machine with OpenCFD v2312 loaded:

```bash
.venv/bin/flowfield-check run --problem P006 \
  --config P006=benchmarks/P006/search-tolerance-config.json \
  --backend native --timeout 28800 \
  --output runs/p006/search-tolerance-check-001
```

Select `search-config.json` or `search-coarse-config.json` to test fewer cells.
Keep the same configuration for each optimizer and seed being compared. For
example, after qualifying the pilot:

```bash
.venv/bin/flowfield-optimize --problem P006 --optimizer bo --seed 42 \
  --budget 200 --config benchmarks/P006/search-tolerance-config.json \
  --backend native --timeout 28800 \
  --output runs/p006/search-tolerance/p006-bo-42
```

`random`, `turbo` and `cmaes` use the same options. The budget counts attempted
design evaluations, including the baseline and failures; each accepted
evaluation still requires a full coupled solve under the selected settings.
Use new output directories when changing mesh or tolerance. Resume verifies
the configuration fingerprint and refuses to mix different fidelities in one
optimizer history. `flowfield-p006 generate/evaluate` also accepts
`--mesh screening` and `--field-tolerance 1e-4` directly; existing cases cannot
be relabeled by overriding these flags on `run` or `extract`.

Re-evaluate the best feasible designs with reference settings. For example,
export the winning normalized design and run it as a new case:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
run = Path('runs/p006/search-tolerance/p006-bo-42/P006')
winner = json.loads((run/'best-feasible.json').read_text())
(run/'reference-design.json').write_text(json.dumps(winner['x']))
PY
.venv/bin/flowfield evaluate --problem P006 \
  --config benchmarks/P006/reference-config.json \
  --design runs/p006/search-tolerance/p006-bo-42/P006/reference-design.json \
  --backend native --timeout 28800 --output runs/p006/reference-recheck-001
```

Repeat this for several finalists to check ranking. For mesh sensitivity,
create a reference configuration with `mesh=medium` and retain `1e-5`, then
compare the physical observables. Reference here means the original numerical
settings, not a claim of grid independence. Same-geometry, same-mesh completed
fields may initialize a new stricter case through `--initial-state`, but never
transfer qualification. Changing mesh requires a fresh solve; cross-mesh
field copying is rejected.

## Plan experiments, then execute them

```bash
flowfield benchmark --problems P000 --optimizers random --seeds 1 2 3 \
  --budget 10 --output runs/comparison --no-ioh --dry-run

# Remove --dry-run when the plan and simulation environment are ready.
flowfield benchmark --problems P000 --optimizers random --seeds 1 2 3 \
  --budget 10 --output runs/comparison --no-ioh
```

The plan validates selection, configuration, required objective calibration,
optimizer compatibility and option values. It reports run count, maximum
attempts, bounds, baselines, configurations and instance identities. It creates
no files and does not resolve runtime availability. Baselines and failed
attempts consume the same budget. Each problem/optimizer/seed combination gets
a fresh instance and an independent trace.

```python
from flowfield.benchmarking import plan_benchmark, run_benchmark

experiment = dict(problems=['P000'], optimizers=['random'], seeds=[1, 2, 3],
                  budget=10, with_ioh=False)
plan = plan_benchmark(**experiment)
# run_benchmark(**experiment, output='runs/comparison')
```

`benchmark.json` schema 2 retains the configured plan and relative run paths.
Individual experiment manifests and journals retain their existing identity,
optimizer revision, dependency versions and recovery semantics. Analysis and
plotting consume saved traces; they do not call the problem again. Comparisons
remain restricted to matching objective identities and dimensions unless an
existing explicit analysis override is used.

### Vanilla Bayesian optimization (BO)

Use `bo` to minimize a scalar objective over continuous variables. The
[sampler](../src/flowfield/optimization/bo.py) fits a BoTorch `SingleTaskGP`
to all observations and ranks candidates by log expected improvement
(`LogExpectedImprovement`). Each `ask()` proposes one design. Pass its
evaluation to `tell()` before requesting another design.

```bash
python -m pip install -e '.[bo]'
flowfield optimize --problem P000 --optimizer bo --budget 20 --seed 42 \
  --bo-initial-points 5 --bo-candidates 2048 --output runs/p000-bo-42

# After an interruption, continue with the original budget.
flowfield optimize --resume --output runs/p000-bo-42
```

The example shows the default settings. Initialization counts the baseline
and four Latin hypercube points. Each subsequent step starts with 2,048
random candidates. In up to 20 dimensions, BoTorch refines the five best
starts with `optimize_acqf`. In higher dimensions the search uses the pool
alone. Problem-specific repair runs before scoring. The GP uses an isotropic
Matérn-5/2 kernel and a fixed noise variance of `1e-8`. The improvement
threshold is 0.01 in standardized objective units. Python callers can set
`bo_initial_points` and `bo_candidates` in `optimize(problem, optimizer='bo', ...)`.

With the same settings and dependency versions, `--resume` reproduces the
proposal sequence from the journal without repeating completed evaluations.
Add `--extend-budget 30` to raise the total budget to 30. New runs use
revision `3-botorch-logei`. To resume a scikit-learn revision `2` journal,
use the original optimizer revision and environment.

### Trust-region Bayesian optimization (TuRBO-1)

Use `turbo` to search within an adaptive trust region. Both `.[turbo]` and
`.[bo]` install BoTorch 0.16.1.

```bash
python -m pip install -e '.[turbo]'
flowfield optimize --problem P000 --optimizer turbo --budget 20 --seed 42 \
  --output runs/p000-turbo-42
flowfield optimize --resume --extend-budget 30 --output runs/p000-turbo-42
```

The [sampler](../src/flowfield/optimization/turbo.py) starts with five
evaluations by default (`--turbo-initial-points`), including the baseline.
It then fits a local BoTorch `SingleTaskGP` and uses `MaxPosteriorSampling` to
choose one design from a pool of 512 candidates (`--turbo-candidates`).
The runner calls `initialize(x, result)` once with the evaluated baseline.
Each `ask()` returns a batch of one design. Call `tell(designs, results)` with
the matching batch before asking again. When the trust region restarts, the
sampler draws fresh initial designs and clears the local training data.
The journal and global best span all regions.

After an interruption, `flowfield optimize --resume --output runs/p000-turbo-42`
replays the seeded proposals and saved observations without repeating completed
evaluations. The example above extends the total budget to 30. Replay requires
compatible settings and dependency versions. New runs use optimizer revision
`3-botorch-ts`. To continue a scikit-learn revision `2` journal with the same
proposal sequence, use the original optimizer revision and environment.

### Test BO and TuRBO without CFD

The [shared pytest suite](../tests/test_bo.py) exercises both optimizers
without running OpenFOAM. The main test minimizes a quadratic with a known
minimum of −1 at `(-2, 25)` using four initial designs and four model-guided
proposals. Resume tests compare the API and CLI runs with the same seeded
ask/tell sequence. Pytest keeps the journals in temporary directories.

```bash
python -m pip install -e '.[test,bo,turbo]'
python -m pytest -q tests/test_bo.py
```

### Particle Swarm Optimization (PSO)

Select `--optimizer pso` for continuous scalar minimization with a synchronous
global-best swarm. PSO uses the Python standard library; the problem's own
dependencies and optional IOH logging still apply.

```bash
flowfield optimize --problem P000 --optimizer pso --population 8 \
  --budget 41 --seed 42 --output runs/p000-pso-42 --backend native

flowfield optimize --resume --extend-budget 81 --output runs/p000-pso-42

flowfield benchmark --problems P000 --optimizers random pso \
  --population 8 --seeds 42 43 44 --budget 41 \
  --output runs/p000-random-pso --no-ioh --dry-run
```

Python callers can use `optimize(problem, optimizer='pso', ...)` or import
`PSOSampler` from `flowfield.optimization`. The swarm size uses `population`
(default 4, minimum 4). The baseline initializes the global best and consumes
one evaluation outside the swarm; the first generation evaluates uniformly
sampled particles. Budget 41 with population 8 therefore covers the baseline
and five complete generations. Partial generations, interruption recovery and
budget extension use the existing deterministic journals without repeating
saved evaluations. `sigma` has no effect on PSO.

Particle updates use normalized coordinates, inertia `0.7298`, cognitive and
social coefficients `1.49618`, and independent seeded random factors. Initial
velocities are uniform in `[-0.2, 0.2]`; that interval also limits subsequent
velocities. Positions are clipped to bounds and crossing velocities reset to
zero. Best memories update after each complete batch, retaining earlier values
on ties. Repeated positions are permitted and each evaluation counts against
the budget.

The scalar objective, including explicitly configured failure penalties,
guides the swarm; constraints are handled by the problem's scalarization or
repair. Invalid CFD results remain excluded from reported best and feasible-best
results. PSO is not eligible for P003, which now requires explicit constraint
handling and never repairs candidates. Other problems may opt into repair;
repaired coordinates feed back into particle positions and best memories,
zeroing changed velocity components. Manifests record the
fixed optimizer settings and repair policy, and resume checks the optimizer
revision, Python version and any repair dependency versions.

### Differential Evolution (DE)

Select `--optimizer de` for continuous scalar minimization with synchronous
`DE/rand/1/bin`. The optimizer uses a private seeded Python random generator
and needs no additional package; problem dependencies and optional IOH logging
still apply.

```bash
flowfield optimize --problem P002 --optimizer de --population 4 \
  --budget 100 --seed 42 --output runs/p002-de-42 --backend native

flowfield optimize --resume --extend-budget 200 --output runs/p002-de-42

flowfield benchmark --problem P002 --optimizers de --seeds 42 43 44 45 46 \
  --population 4 --budget 100 --output runs/p002-de-seeds42-46 \
  --backend native --no-ioh --dry-run
```

Python callers can use `optimize(problem, optimizer='de', ...)` or import
`DifferentialEvolutionSampler` from `flowfield.optimization`. `population`
is the actual number of population members (default 4, minimum 4). The baseline
is member zero; `population - 1` uniform samples complete initialization.
Each subsequent generation evaluates one trial per member. Budget 100 with
population 4 therefore covers four initialization evaluations and 24 evolution
generations. The runner counts the completed initialization batch as a generation,
so this run reports `complete_generations=25`. The shared budget includes failed
attempts and supports partial generations. `sigma` has no effect on DE.

For each target, mutation chooses three distinct donors, all different from
the target, and forms `a + 0.8 * (b - c)` in normalized coordinates. Binomial
crossover uses probability `0.9` and always selects at least one donor
coordinate. Proposals are clipped to the bounds. All trials use the same
parent population, and a trial replaces its target when its scalar objective
is less than or equal to the parent's. Repeated designs are permitted and each
evaluation consumes budget.

Constraints use the problem's scalarization or optional repair. DE is not
eligible for P003, which requires explicit constraint handling. Explicit finite failure penalties participate
in scalar selection, while invalid CFD results remain excluded from reported
best and feasible-best results. Resume and budget extension replay saved
observations without repeating CFD, checking optimizer settings, revision,
Python version and any repair dependency versions before continuing.

For existing campaign layouts, `scripts/run_pso_from_reference.py` also accepts
`--optimizer de`. Use fresh DE output paths; the launcher retains the reference
runs' configurations, budgets, baselines, failure policies and IOH settings.
Omitting `--optimizer` keeps its existing PSO behavior.

## P002 GCMMA with coupled discrete adjoints

`flowfield-p002 gcmma` minimizes the same scalar objective used by P002 CMA-ES,
BO and TuRBO. With the default current and flow rate it is
`1.21 * voltage_V + 2.5e-7 * pressure_sum_Pa` in watts. It uses the existing
GCMMA conservative subproblem solver and a separate, checked linearization of
the original OpenFOAM primal solver. No alternative physical model is used.

```sh
.venv/bin/python -m pip install -e '.[gcmma]'
flowfield-p002 gcmma --output runs/p002/gcmma/paper-start \
  --initial paper --iterations 30 --max-evaluations 100 --backend docker

# Plan without creating output or invoking Docker.
flowfield-p002 gcmma --output runs/p002/gcmma/paper-start --dry-run

# Increase an exhausted CFD budget, preserving sources/configuration/options.
flowfield-p002 gcmma --output runs/p002/gcmma/paper-start \
  --resume --max-evaluations 150 --backend docker

# Inspect both objective gradients at an existing, verified serial case.
flowfield-p002 adjoint runs/path/to/P002-case --output runs/adjoint.json
```

The state includes velocity, pressure, face mass flux, gas concentration,
temperature, electronic and ionic potentials, and catalyst current. Sparse
automatic differentiation forms the complete coupled residual Jacobian. Two
transpose solves give the individual objective gradients; their weighted sum
drives GCMMA. Only mesh-coordinate derivatives use finite differences, with no
perturbed CFD solves and with connectivity/material checks at two step sizes.
The discrete-adjoint identity is described in the
[pyadjoint gradient documentation](https://pyadjoint.readthedocs.io/en/latest/documentation/maths/3-gradients.html).

Eight independent CFD probes check both objective gradients at the first
iterate by default. They are validation calls, count against the CFD budget,
and are never substituted for the adjoint gradient. `--no-check-gradients`
explicitly skips these probes. Every initial evaluation, trial and failure
counts; adjoint time is recorded separately. Compare optimizers using wall
time as well as CFD counts. A completed iteration schedule or a small step is
not a global-optimum certificate.

The generated mesh is only piecewise differentiable. The 1 mm baseline is a
connectivity transition, so the default start is the paper Table 5 geometry;
`--x` accepts any smooth, in-bounds seven-variable initial design. Derivative
evaluation rejects topology changes. Trial points with invalid meshes or CFD
failures cause smaller GCMMA moves without fabricated penalty gradients.
Successful CFD probes and trials contribute to `best.json`; accepted GCMMA
iterates are recorded separately in `current.json`.

This implementation supports the pinned serial P002 discretization and checks
source/input hashes, saved-field conservation, the coupled primal residual,
and transpose-solve accuracy. It defaults to a 150,000-unknown resource guard
(coarse mesh); larger meshes require an explicit `--max-unknowns` override and
substantial memory. The tested 111,180-unknown coarse case used roughly 186
million LU entries, so several GB of free memory are needed. PyMETIS ordering
is included in the `gcmma` optional dependencies. The original P002 convergence
controls remain unchanged; a tighter outer tolerance alone can hit the linear
solvers' numerical noise floor.

`gcmma-run.json`, `evaluations.jsonl`, `attempts/`, `adjoints/`, and
`gradient-check.json` retain the experiment and validation evidence. Resume
replays completed evaluations and adjoints under identical sources, settings
and dependency versions. An interrupted CFD request without a saved result
stops replay for inspection; it is not silently re-executed. P002 remains a
provisional paper reconstruction: these gradient checks validate derivatives
of the implemented solver, not agreement of its physics with the paper.

## P003 constrained optimization

P003 now evaluates every submitted design unchanged and returns the volume
constraint separately: `channel_volume = volume_fraction - volume_limit <= 0`.
Its scalar objective is
`uniformity_weight * current_std / current_std_scale - power_weight * power / power_scale`.
No volume penalty is added and no optimizer proposal is projected toward a
feasible anchor. The physical filter and material projection inside the topology
model are unchanged. The deprecated `volume_penalty` configuration field still
loads archived configurations, but has no effect; result metadata records its
ignored value.

The new objective identity is `depth-averaged-cathode-v2-constrained`. Start fresh
runs; earlier repaired or penalized runs cannot be resumed or mixed into the same
objective comparison. P003 advertises `constraint_names=('channel_volume',)` and
`requires_constraint_handling=True`. SCBO, qnei, FuRBO, AL-CMA-ES and SRES
consume the explicit inequality. The registry rejects random, CMA-ES,
lq-CMA-ES, BO, TuRBO, PSO and DE for P003. `auto` selects SCBO. NSGA-II and the
BoTorch multi-objective methods remain available for explicit multi-objective
search. The current COBYLA adapter also rejects P003 because it requires a
`geometric_constraints` hook, which P003 does not expose. The separate GCMMA
runner retains its native volume inequality.

Install the constrained BO extra, pinned to BoTorch 0.16.1:

```bash
python -m pip install -e '.[cbo,p003,ioh]'
flowfield optimize --problem P003 --optimizer scbo --regime single \
  --budget 100 --seed 42 --backend native --timeout 14400 \
  --output runs/p003/constrained/scbo-42 --ioh

flowfield benchmark --problem P003 --optimizers scbo qnei --regime single \
  --seeds 42 43 44 45 46 --budget 100 --backend native --timeout 14400 \
  --output runs/p003/constrained/seeds42-46 --dry-run
```

Both methods learn independent objective and constraint GPs from raw
observations, without free constraint queries or repair. SCBO uses constrained
joint posterior sampling inside a trust region, preferring feasible improvement
and otherwise reducing violation. It adapts region size and restarts with fresh
Sobol initialization and local training data while retaining the complete attempt
journal. `qnei` uses BoTorch's numerically stable constrained
`qLogNoisyExpectedImprovement`, with multistart acquisition optimization that
conditions on pending members of the batch. Its full-dimensional acquisition
optimization can be expensive at thousands of variables.

SCBO follows [Eriksson and Poloczek (2021)](https://proceedings.mlr.press/v130/eriksson21a.html).
The adapters follow the BoTorch 0.16.1
[SCBO tutorial](https://botorch.org/docs/v0.16.1/tutorials/scalable_constrained_bo)
and [q-Noisy Constrained EI tutorial](https://botorch.org/docs/v0.16.1/tutorials/closed_loop_botorch_only).

The implementations have separate folders under `src/flowfield/optimization/`:

- `scbo/`: [public exports](../src/flowfield/optimization/scbo/__init__.py),
  [sampler](../src/flowfield/optimization/scbo/sampler.py),
  [settings](../src/flowfield/optimization/scbo/settings.py), and
  [trust-region state](../src/flowfield/optimization/scbo/state.py).
- `qnei/`: [public exports](../src/flowfield/optimization/qnei/__init__.py),
  [sampler](../src/flowfield/optimization/qnei/sampler.py), and
  [settings](../src/flowfield/optimization/qnei/settings.py).

Shared observation handling and GP logic remain in
[constrained.py](../src/flowfield/optimization/constrained.py). This source
organization preserves the CLI identifiers `scbo` and `qnei` and their algorithm
behavior, including qnei's modeled constraints and stable qLogNEI acquisition.

Use `--cbo-initial-points` (default 10, including baseline), `--cbo-candidates`
(default 2048), `--cbo-batch-size` (default 4), and `--cbo-mc-samples` (default 128,
power of two, at least 16). The last setting controls qnei Monte Carlo samples.
These are this implementation's settings, including SCBO's 2,048-candidate pool,
10 initialization attempts and batch size 4; they do not establish reproduction
of the paper's benchmark experiments.
The samplers propose real batches; the runner evaluates members sequentially and
counts every baseline, failed attempt and partial batch member against the budget.
Resume and budget extension reproduce saved proposals without rerunning CFD.
Failed CFD objectives never train the GP; only finite constraint observations
actually supplied by the problem may be retained, and missing values are not
invented. Infeasible successful evaluations remain useful constraint observations.

For constrained comparisons, use the JSON feasible-best records and feasible
convergence curves. Native IOH logs contain the raw scalar objective as a
diagnostic and may include infeasible values; their scalar incumbents are not
constrained optimizer results.

### Shared local initialization for P003

`--initialization p003-local` gives SCBO, qnei, FuRBO, AL-CMA-ES and SRES the
same initial design sequence for a given seed and P003 configuration. The
default remains `--initialization native`, which retains each method's existing
initialization and saved experiment settings. Local initialization is a
separate experiment choice, not a change to P003's objective, constraints or
design mapping.

The shared prefix contains `--initialization-points` evaluations (default 10),
including the unchanged baseline. The remaining designs add smooth random
fields built from eight fixed low-frequency cosine modes on the nodal grid.
Each field has zero nodal mean and maximum absolute magnitude one, multiplied
by `--initialization-radius` (default 0.003). A uniform shift cycles through
`-offset`, zero and `+offset`, with `--initialization-offset` defaulting to
0.001. The private seeded generator produces the prefix without inspecting
objective or constraint values.

Every generated design is submitted unchanged. There are no extra constraint
queries, rejection steps or feasibility repairs, and feasibility is not
guaranteed. The baseline must have at least `radius + offset` margin to every
coordinate bound; incompatible settings fail during planning instead of
clipping designs. With a budget of 100 and the defaults, the prefix consumes
10 of the 100 attempts, including the baseline and any failed evaluations.

After the prefix, SCBO, qnei and FuRBO train from its observations and continue
their existing acquisition strategies. AL-CMA-ES initializes its constraint
coefficients from valid shared observations and uses the best valid feasible
shared design as its mean when available. SRES selects its parent pool from
the shared observations, then generates offspring. For constrained BO,
`--cbo-initial-points` must equal `--initialization-points`; SRES needs at least
as many shared points as selected parents. These checks occur before CFD.

This changes only the initial prefix and its handoff. SCBO's trust-region
scales, native initialization fallbacks and subsequent restart behavior remain
unchanged. The recipe and controls are saved in `optimizer_settings`, and
resume reconstructs partial prefixes without repeating evaluations. Existing
native runs cannot be resumed with local initialization enabled.

```bash
flowfield benchmark --problem P003 --regime single \
  --optimizers scbo qnei furbo alcmaes sres --seeds 42 43 44 45 46 \
  --budget 100 --initialization p003-local --initialization-points 10 \
  --initialization-radius 0.003 --initialization-offset 0.001 \
  --cbo-initial-points 10 \
  --output runs/p003/constrained/shared-local-seeds42-46 --dry-run
```

This plan isolates the shared initialization choice while keeping native
optimizer controls. A smaller ES step size is a separate tuning choice:

```bash
flowfield benchmark --problem P003 --regime single \
  --optimizers alcmaes sres --seeds 42 43 44 45 46 --budget 100 \
  --initialization p003-local --initialization-points 10 \
  --initialization-radius 0.003 --initialization-offset 0.001 \
  --population 4 --sigma 0.003 \
  --output runs/p003/constrained/shared-local-es-sigma003 --dry-run

flowfield optimize --problem P003 --optimizer qnei --regime single \
  --budget 100 --seed 42 --initialization p003-local \
  --output runs/p003/constrained/shared-local-qnei-42 --dry-run
```

All three commands validate plans only. Remove `--dry-run` when ready to run
CFD, using fresh output directories. Local initialization does not change the
failure policy: without an explicit `--failure-penalty`, a failed solve stops
the run.

For the complete native Linux campaign on five separate physical cores, use
the repository launcher from a checkout containing the initialization code:

```bash
bash scripts/p003_constrained_local.sh --check-only || printf 'Setup failed; see the error above.\n'
bash scripts/p003_constrained_local.sh || printf 'Launcher stopped; see the error above.\n'
```

Run the file with `bash`; do not source it or paste its contents into an
interactive shell. Setup failures stop the child launcher. The `|| printf`
guards also keep the calling terminal open if earlier pasted commands enabled
`set -e` in that terminal. The launcher loads the Python environment, MPI when
available, and OpenCFD OpenFOAM v2312, then checks the executables and all five experiment
plans. `--check-only` stops there without creating result directories, running
CFD or launching jobs.

A normal launch first runs one baseline CFD smoke check outside the optimizer
budgets. If it passes, five `nohup` jobs start, pinned to five distinct physical
cores selected from the process's allowed CPUs. Each job runs seeds 42–46
sequentially with budget 100 per seed and the shared 10-point initialization.
The campaign uses the default 2,145-variable P003 mesh and mapping, without
`--dimension`; ES population 4 and sigma 0.1; BO batch size 4, candidate count
2048 and MC sample count 128; native timeout 1800 seconds; and IOH logging.
The explicit failure penalty of 1000000 permits subsequent individual CFD
failures to consume budget and continue. CPU affinity separates the five jobs
but does not reserve those CPUs from unrelated processes.

Each launch creates a new directory under `runs/p003/2145d`, containing the
baseline check, per-optimizer logs and PID files, and `cpu-map.tsv`. Optimizer
results retain the layout `<campaign>/<optimizer>/P003/<optimizer>/seed-42`.
The launcher prints the campaign path and a command for following its logs.

Optional environment overrides are `FLOWFIELD_VENV` (default project `.venv`),
`FLOWFIELD_OPENFOAM_BASHRC` (default
`$HOME/OpenFOAM/OpenFOAM-v2312/etc/bashrc`), `FLOWFIELD_MPI_MODULE` (default
`mpi/openmpi-x86_64`), and `FLOWFIELD_RUNS_DIR` (default project
`runs/p003/2145d`). For example:

```bash
FLOWFIELD_OPENFOAM_BASHRC=/usr/lib/openfoam/openfoam2312/etc/bashrc \
  bash scripts/p003_constrained_local.sh --check-only || printf 'Setup failed; see the error above.\n'
```

To rerun only SRES and SCBO with smaller search scales, select the explicit
`--tuned-sres-scbo` profile. The default five-optimizer campaign remains
unchanged. This profile retains the same shared initialization, seeds 42–46,
100-attempt budget, failure policy, CFD settings, and output layout, and sets:

| Optimizer | Tuned controls |
| --- | --- |
| SRES | `--population 4 --sigma 0.003` |
| SCBO | `--scbo-length-initial 0.02 --scbo-length-min 0.0001 --scbo-length-max 0.08 --scbo-failure-tolerance 3` |

The four `--scbo-*` switches are also available directly in `flowfield optimize`
and `flowfield benchmark`. They apply only to SCBO. Omitting them retains its
native trust-region controls; changing `--sigma` does not tune SCBO.

SCBO contracts after three unsuccessful complete batches instead of the native
dimension-dependent threshold of 537 batches at 2,145 variables and batch size
four. Its minimum length permits seven consecutive contractions within this
budget (`0.02 / 2**7 = 0.00015625`) without immediately triggering a restart.
The maximum length bounds any later expansion at 0.08. The success tolerance
and native restart behavior remain unchanged. These controls are experiment
settings saved in manifests and checked during resume; they do not repair
candidates or change P003's constraints. Use new output folders for tuned runs.

The tuned profile requires two allowed physical cores. Set `FLOWFIELD_CPUS`
to choose their CPU IDs explicitly, for example to avoid the cores used by an
earlier campaign. The launcher checks CPU affinity and rejects sibling threads
on the same physical core. It does not check whether unrelated jobs use those
cores. Without the override it selects the first two allowed physical cores.

```bash
FLOWFIELD_CPUS="5 6" bash scripts/p003_constrained_local.sh \
  --tuned-sres-scbo --check-only || printf 'Setup failed; see the error above.\n'
```

To keep the baseline check and both optimizer jobs alive after disconnecting,
run the launcher itself with `nohup`. The launcher starts a separate `nohup`
process for each optimizer after the baseline check passes:

```bash
if mkdir -p runs/p003/2145d/launch-logs; then
  launch_log="runs/p003/2145d/launch-logs/tuned-$(date +%Y%m%d-%H%M%S)-$$.log"
  nohup env FLOWFIELD_CPUS="5 6" bash scripts/p003_constrained_local.sh \
    --tuned-sres-scbo > "$launch_log" 2>&1 < /dev/null &
  printf 'Launcher PID: %s\nLauncher log: %s\n' "$!" "$launch_log"
fi
```

Change `5 6` to the two CPU IDs you intend to use. The launcher log prints the
fresh `constrained-local-tuned-...` result directory, which contains `sres.log`,
`scbo.log`, their PID files, `cpu-map.tsv`, and the baseline check. Seed results
are `<campaign>/sres/P003/sres/seed-42` and
`<campaign>/scbo/P003/scbo/seed-42`, with the same layout for seeds 43–46.

To rerun only AL-CMA-ES, use `--alcmaes-only`. This profile needs one allowed
physical core and defaults to `--sigma 0.003`. It retains population 4, the
same local initialization, seeds 42–46, budget 100 per seed, failure policy,
CFD settings and IOH logging. The default five-optimizer campaign and the
`--tuned-sres-scbo` profile are unchanged. The smaller sigma changes CMA-ES's
initial search scale; it does not change the augmented-Lagrangian multiplier
update rules.

```bash
FLOWFIELD_CPUS=0 bash scripts/p003_constrained_local.sh \
  --alcmaes-only --sigma 0.003 --check-only || printf 'Setup failed; see the error above.\n'

if mkdir -p runs/p003/2145d/launch-logs && \
   launch_log="$(mktemp "runs/p003/2145d/launch-logs/alcmaes-$(date +%Y%m%d-%H%M%S)-XXXXXX")"; then
  nohup env FLOWFIELD_CPUS=0 bash scripts/p003_constrained_local.sh \
    --alcmaes-only --sigma 0.003 > "$launch_log" 2>&1 < /dev/null &
  printf 'Launcher PID: %s\nLauncher log: %s\n' "$!" "$launch_log"
fi
```

Use a CPU ID allowed for your process and free of other jobs; change `0` in
both commands when needed. The launcher creates a fresh
`constrained-local-alcmaes-...` result directory containing `alcmaes.log`,
`alcmaes.pid`, `cpu-map.tsv`, the baseline check, and seed results at
`<campaign>/alcmaes/P003/alcmaes/seed-42` through `seed-46`. To try another
initial step size, edit `--sigma` and start a new run; do not resume an older
run with changed optimizer settings. This profile starts no other optimizers.

### FuRBO: feasibility-driven trust regions

Select `--optimizer furbo` to use FuRBO alongside SCBO and qnei. BoTorch provides
an authors-contributed [FuRBO community notebook](https://botorch.org/docs/notebooks_community/furbo),
marked for BoTorch 0.16.1. It is a community implementation assembled from
BoTorch GP and posterior-sampling primitives. FlowField's adapter follows that
notebook and the [authors' implementation](https://github.com/paoloascia/FuRBO),
with the same optional `cbo` dependencies as the other constrained methods.

FuRBO uses surrogate predictions at inspector points to construct an
axis-aligned search rectangle. Predicted-feasible inspectors rank by objective;
the others rank by their largest constraint residual after per-constraint
max-absolute normalization across all inspectors. The best 10% define the
rectangle, and constrained joint posterior sampling selects the next batch.
Inspector points only query the surrogate models; submitted CFD designs remain
unchanged and the P003 volume constraint stays explicit.

Inspectors use isotropic directions and uniformly sampled radii around the
incumbent, rejecting points outside the normalized domain. The radius starts at
1, doubles after two improvements (capped at 1), and halves after three failures.
Incumbents prioritize feasible objective improvement, then the sum of positive
observed constraint residuals. Below radius `2^-7`, the method restarts with
fresh Sobol initialization and local GP training data; the complete evaluation
journal and best feasible result remain available.

```bash
flowfield optimize --problem P003 --optimizer furbo --regime single \
  --budget 100 --seed 42 --output runs/p003/constrained/furbo-42 --dry-run

flowfield benchmark --problem P003 --optimizers scbo qnei furbo --regime single \
  --seeds 42 43 44 45 46 --budget 100 --cbo-initial-points 10 \
  --cbo-candidates 2048 --cbo-batch-size 4 \
  --output runs/p003/constrained/furbo-comparison-seeds42-46 --dry-run
```

Both examples only validate plans. Remove `--dry-run` when the CFD environment
is ready, using a fresh output directory. Shared defaults are 10 initialization
attempts including the baseline, 2,048 inspector/candidate points, and batches
of 4. Every actual evaluation, including failures and partial batches, consumes
the budget; replay and budget extension reuse saved observations.

FlowField replenishes rejected inspectors up to a bounded draw limit and uses
a recorded boundary-aware radial fallback when needed. This matters at box
corners in high dimensions. Zero normalization scales, small inspector sets and
degenerate rectangle widths have explicit safeguards. Sparse perturbations
anchor at the incumbent clipped into the search rectangle; this only changes
the internal proposal center, never a submitted design.

These are FlowField comparison settings. The community code draws `1000 * D`
inspectors and uses a 2,000-point posterior candidate pool. The
[FuRBO paper](https://arxiv.org/abs/2506.14619) reports experiments with
dimension-dependent initialization and batch sizes (`3D`), budget `30D`, and a
restart radius threshold of `5e-8`. This adapter follows the community variant's
effective threshold `2^-7` and normalization over all inspectors; the paper
describes normalization over infeasible inspectors. These choices and the
bounded-sampling safeguards mean this adapter does not reproduce the paper's
experimental protocol.

### AL-CMA-ES and SRES: constrained evolution strategies

Select `--optimizer alcmaes` or `--optimizer sres` for continuous,
single-objective optimization using the problem's declared inequalities. Both
use the raw scalar objective and constraint residuals from each evaluation.
They support P003 without projecting proposals or adding a volume penalty to
its reported objective. They do not fit surrogate models.

| Method | Search model | Constraint handling | Optimizer dependency |
| --- | --- | --- | --- |
| `alcmaes` | CMA Gaussian distribution; diagonal covariance above 100 variables | Adaptive augmented Lagrangian | `.[optim]` (`cma==4.5.0`) |
| `sres` | Self-adaptive Gaussian mutations of selected parents | Stochastic ranking of objective and squared violation | Python standard library |
| `scbo`, `furbo` | Objective and constraint GPs in local search regions | Constrained posterior sampling | `.[cbo]` |
| `qnei` | Objective and constraint GPs over the domain | Constrained log noisy expected improvement | `.[cbo]` |

AL-CMA-ES uses pycma's native
[augmented-Lagrangian handler](https://cma-es.github.io/apidocs-pycma/cma.constraints_handler.AugmentedLagrangian.html),
algorithm 0, with its native coefficient initialization and adaptation.
A generation is ranked with fixed coefficients; afterward, the handler uses
the already evaluated member with the lowest augmented objective to update
the next generation's coefficients. This follows the evaluated-best mode of
[`ConstrainedFitnessAL`](https://cma-es.github.io/apidocs-pycma/cma.constraints_handler.ConstrainedFitnessAL.html)
and requires no extra evaluation at the distribution mean. CMA receives ranks
preserving the augmented-objective ordering, while reporting retains a separate
incumbent based on the raw feasible objective.

Exactly constant calibration objectives can leave pycma's initial penalty
coefficients at zero. FlowField then initializes only currently violated
constraints whose quadratic coefficient is zero, pycma's effective criterion
for needing initialization even if its bookkeeping flag is set: the
Lagrange multiplier starts at zero, and the quadratic coefficient uses the
inverse square of the maximum absolute observed residual, with finite positive
guards. Native adaptation takes over afterward. Existing adaptive coefficients
and raw observations remain unchanged; the manifest records this fallback and
diagnostics count its uses.

The adapter supports multiple nonlinear inequalities through pycma. The
[2016 AL-CMA-ES study](https://doi.org/10.1007/978-3-319-45823-6_17)
examines a single linear inequality; its convergence observations and
[related convergence analysis](https://www.cmap.polytechnique.fr/~nikolaus.hansen/proceedings/2016/GECCO/proceedings/p213.pdf)
do not establish convergence for P003's filtered and projected volume
constraint. FlowField uses the newer pycma variant and cumulative step-size
adaptation, rather than reproducing the paper's MSR variant. At dimensions
above 100, the manifest labels the diagonal approximation `Sep-AL-CMA-ES`.

SRES implements [Runarsson and Yao's original 2000 strategy](https://doi.org/10.1109/4235.873238).
Randomized bubble ranking compares objectives when both individuals are
feasible, and otherwise chooses the objective with probability `Pf=0.45` or
the sum of squared positive constraint residuals. Offspring replace the parent
generation after ranking. Only step-size vectors undergo intermediate
recombination; lognormal adaptation precedes Gaussian coordinate mutation.
Out-of-bound coordinates are retried ten times, then retain their parent's
value. This is the original SRES variation, without ISRES differential
variation or exponential smoothing.

Both adapters use `--population` (offspring count, default 4, minimum 4) and
`--sigma` (normalized initial step size, default 0.1). AL-CMA-ES counts the
baseline outside its CMA population. SRES includes it once in the initial
population and fills the remaining `population - 1` members uniformly. Its
parent count is `max(1, floor(0.15 * population))`, so the default population
selects one parent; initial sigma also caps each coordinate's adapted sigma.
These are small-budget CFD comparison settings. The original SRES experiments
used 30 parents and 200 offspring with a dimension-dependent initial step size;
FlowField's defaults do not reproduce that experimental protocol. All choices
are recorded in `optimizer_settings` and checked on resume.

```bash
python -m pip install -e '.[optim,p003,ioh]'

flowfield optimize --problem P003 --optimizer alcmaes --regime single \
  --budget 100 --seed 42 --population 4 --sigma 0.1 \
  --output runs/p003/constrained/alcmaes-42 --dry-run

flowfield optimize --problem P003 --optimizer sres --regime single \
  --budget 100 --seed 42 --population 4 --sigma 0.1 \
  --output runs/p003/constrained/sres-42 --dry-run

flowfield benchmark --problem P003 --optimizers alcmaes sres --regime single \
  --seeds 42 43 44 45 46 --budget 100 --population 4 --sigma 0.1 \
  --output runs/p003/constrained/evolution-seeds42-46 --dry-run
```

These commands validate plans. Remove `--dry-run` when the CFD environment is
ready, using fresh output directories. SRES itself needs no extra package;
P003 and optional IOH logging still need their own extras. Discovery and dry
runs do not import pycma or NumPy for these optimizer adapters.

The baseline, failed evaluations and partial generation members all consume
the budget. Updates require complete generations, and journal replay resumes
partial generations without repeating evaluations. Failed observations rank
after valid observations; their objective and constraints do not initialize or
update the augmented Lagrangian, and SRES does not invent missing constraints.
Successful infeasible observations remain part of the algorithms' selection.
Use the JSON feasible-best records for comparison: native IOH scalar traces are
diagnostic and can contain infeasible values or configured failure penalties.

## Scalable P003 on a fixed medium CFD mesh

Specify the dimension directly when launching optimization; no configuration
file is needed:

```bash
.venv/bin/flowfield-optimize --problem P003 --optimizer scbo \
    --dimension 500 --seed 42 --budget 200 --backend native --timeout 14400 \
    --output runs/p003/scalable/n500-scbo-42
```

Change `--dimension` to select another size and `--optimizer` to select an
constrained algorithm, such as `qnei`. Supported examples include **500, 512, 1000, 2000,
2500, 3000, 4000, 5000, and 6000**. Other exact counts are accepted when they
fit a supported rectangular design grid; unsupported counts are rejected
before any CFD starts. The grid is selected automatically and shown with the
actual CFD cell count in `--dry-run` output and saved run metadata.

The multi-seed benchmark command accepts the same option:

```bash
.venv/bin/flowfield-benchmark --problem P003 --optimizers scbo qnei \
    --dimension 500 --seeds 42 43 44 45 46 --budget 200 \
    --backend native --timeout 14400 \
    --output runs/p003/scalable/n500-benchmark
```

`--dimension` selects the medium mesh automatically. It applies to P003 only
and cannot be combined with `--config`. Omitting it preserves the original
default or an explicitly supplied configuration. An optimization run saves
the dimension and complete effective configuration; resume using just
`--resume --output RUN`, optionally with `--extend-budget TOTAL`.

These instances vary the number of nodal design variables while retaining
the same 8,320-cell medium CFD mesh, physical
plate, 1.2 mm inlet/outlet widths, 0.35 mm filter radius, beta 50 projection,
power weight 1, uniformity weight 0, and material stage 1.
The maximum CFD iteration count is 10,000: the medium-mesh uniform pilot did
not meet its balance tolerances within the legacy limit of 3,000. The original
convergence tolerances are unchanged, and the solver stops when they are met.

| Optional configuration | Variables | Design points, rows × columns |
| --- | ---: | ---: |
| `n500.json` | 500 | 25 × 20 |
| `n1000.json` | 1,000 | 40 × 25 |
| `n2000.json` | 2,000 | 50 × 40 |
| `n3000.json` | 3,000 | 75 × 40 |
| `n4000.json` | 4,000 | 80 × 50 |
| `n5000.json` | 5,000 | 100 × 50 |
| `n6000.json` | 6,000 | 100 × 60 |

These instances explicitly select `design_mapping="bilinear_cell_filter_v1"`:
bilinear interpolation from the control nodes to CFD cell centers, followed by
an area-weighted radial cone filter on those cells, then the original projection
and material interpolation. This makes low-dimensional grids possible without
enlarging the physical filter radius. It is a new parameterization, not an exact
copy of the paper's direct nodal filtering. Use the same mapping at every
dimension being compared. The original `nodal_filter` mapping and its default
configuration fingerprint and numerical outputs are preserved.

For advanced control, the optional configurations in `benchmarks/P003/scalable/`
remain available. To export a configuration or specify points on both axes
explicitly, use the following commands. They generate configurations only,
run no CFD or optimization, and refuse to overwrite an existing file.

```bash
.venv/bin/flowfield-p003 scalable-config --dimension 2500 \
    --output benchmarks/P003/scalable/n2500.json

# Nearly equal physical point spacings; exactly 512 variables.
.venv/bin/flowfield-p003 scalable-config --shape 32 16 \
    --output benchmarks/P003/scalable/n512.json
```

`--mesh medium`, `--stage 1`, and `--filter-radius 0.00035` are the defaults.
`--iterations` changes the maximum CFD solver iteration count (default 10,000),
not the optimizer budget.
`--dry-run` inspects the mapping without writing files. The report lists the
actual dimension, grid shape, cell count, point spacings and variable support.
Exact counts must factor into a rectangular grid with at least three points
per axis. Among the supported factorizations the generator chooses the closest
physical point spacings; it never rounds the dimension or pads unused variables.
For more even spacing across the dimension sweep, use explicit shapes and
accept nearby counts such as 512 rather than 500. Either axis is rejected if
it has more design points than CFD cells, which would force redundancy in this
bilinear mapping. Support checks do not establish numerical rank or CFD accuracy.

Use `--config PATH` instead of `--dimension N` only when supplying a custom
configuration. `flowfield-p003 gcmma --dimension 500 --output RUN` also accepts
the direct dimension option, but that runner applies its own continuation schedule and uses
one finite-difference CFD probe per variable per gradient. Compare fixed-stage
instances separately from continuation campaigns; include gradient probes in
CFD budgets. Geometry plotting reconstructs the selected mapping automatically.

New mesh, dimension or mapping settings require new runs. Archived runs keep
their original settings. GCMMA additionally pins the source code, so retain the
original checkout for resuming a pre-update GCMMA campaign even if it uses the
unchanged legacy mapping.

The medium mesh is a common analysis resolution, not a claim of mesh independence.
Forward CFD checks passed for a 500-variable uniform design (3,833 solver
iterations) and a 6,000-variable parallel-channel design (1,228 iterations),
including the existing independent balance checks. These check the implementation
at the dimension endpoints; they do not establish mesh independence or compare
optimization performance, since the two designs differ.
Check representative designs on finer meshes before using small differences in
power to rank algorithms. A fixed physical filter produces more smoothing
relative to point spacing at higher dimensions, so record this setting and the
control-grid shape when reporting results. Individual variable influence does
not guarantee equal sensitivity or difficulty across dimensions.

## P003 GCMMA with material continuation

`flowfield-p003 gcmma` optimizes every raw topology node (2,145 variables on
the default 65 × 33 grid). It uses the optional
[mmapy 0.3.1 implementation of GCMMA](https://github.com/arjendeetman/GCMMA-MMA-Python)
(GPL-3.0), including conservative inner iterations. The PDE objective gradient
uses finite differences; the channel-volume constraint uses the exact derivative
of the filter and projection. This is not an adjoint implementation.

The default objective is negative power divided by initial power, with power
weight 1 and current-uniformity weight 0. Initial normalization is calibrated
once and frozen. Volume is an explicit inequality, not an objective penalty in
GCMMA. Derivative probes can exceed the volume limit and are never repaired;
accepted steps must satisfy it.

At the default 5 Pa, the material continuation is `(p,q) = (2,1000), (3,100),
(5,10)`, with 60 accepted iterations per stage and projection beta 50. The
optimized design carries forward and the CFD is recomputed at every stage.
These parameters penalize gray material through diffusivity and Brinkman drag;
there is no additional arbitrary gray-pixel term in the objective. Below or at
4 Pa, the default schedule also includes stage 0, `(1,10000)`.

From the repository root, with native OpenCFD OpenFOAM v2312 already sourced:

```bash
.venv/bin/python -m pip install -e '.[gcmma,plot]'
mkdir -p runs/p003
output="runs/p003/gcmma-continuation-42"

nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/flowfield-p003 gcmma \
    --output "$output" \
    --backend native --timeout 14400 --workers 8 \
    --stages 1 2 3 --iterations-per-stage 60 \
    --fd-scheme forward --fd-step 0.0001 --move 0.01 \
    --check-gradients --discard-probe-cases \
    --max-evaluations 390000 \
    > "${output}.log" 2>&1 < /dev/null &
echo $! > "${output}.pid"
```

`--workers 8` runs up to eight independent serial CFD probes; set it to suit the
server's available CPU and memory. The schedule needs **386,320 CFD evaluations**
if every first trial is accepted, including calibration and directional checks.
With all 15 inner trials used at every step it needs 388,840, before any explicit
retries. The 390,000 cap leaves room for retries. Add `--dry-run` to inspect a
command without creating files or running CFD. GCMMA starts from the uniform
design deterministically; looping over seeds 42–46 repeats the same experiment.

The first gradient in every stage is checked against three centered directional
differences at two step sizes. Failed checks or CFD solves stop the run. Completed
requests are saved individually, including partial gradients. Resume the same
campaign after its process has stopped:

```bash
output="runs/p003/gcmma-continuation-42"
nohup env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/flowfield-p003 gcmma --resume --output "$output" \
    --backend native --timeout 14400 --workers 8 \
    --retry-interrupted \
    >> "${output}.log" 2>&1 < /dev/null &
echo $! > "${output}.pid"
```

Saved settings are reused. `--retry-interrupted` counts each unfinished CFD
request again; completed requests are reused. After correcting a runtime error,
`--retry-failed` similarly retries failed requests and preserves the old failure
record. `--extend-budget 1000` adds 1,000 to the existing total cap. Changing
model settings, continuation, numerical dependencies or implementation requires
a new campaign. TuRBO output cannot be resumed as GCMMA.

`--discard-probe-cases` deletes only successful gradient/check CFD folders after
saving their JSON results; it retains all baseline, trial and failed cases.
Designs, metrics, configurations and attempt records remain available for
replay and geometry plotting, including when a probe is the best feasible
design. Omitting this flag keeps all cases (about 2 TB for the default schedule
at the locally measured 6.2 MB per case); JSON records alone still require
substantial storage. A deleted probe's flow fields require a new CFD evaluation
to inspect. Each stage has its own `best-feasible.json`, `current.json`, and
`accepted-iterations.json`. The latter records accepted outer iterations;
generic black-box convergence journals are not produced. Stage objective
values should not be compared as if they used the same material model.

Plot the final stage's best saved geometry without CFD or ParaView:

```bash
.venv/bin/flowfield-plot "$output/stage-3" --kind geometry \
    --output "$output/geometry.png" \
    --pixels-output "$output/geometry-pixels.png"
```

The pixel image has 65 rows and 33 columns. `completed_schedule` means that all
requested iterations ran, not that an optimality tolerance was met or the paper
was reproduced. The forward physics remains provisionally validated.

## BoTorch multi-objective Bayesian optimization

Two optional optimizers use the named physical `objectives` and explicit
`constraints`, independently of the scalar diagnostic `objective`:

| Optimizer ID | BoTorch acquisition | Search criterion |
| --- | --- | --- |
| `qlognehvi` | `qLogNoisyExpectedHypervolumeImprovement` | Log noisy expected hypervolume improvement |
| `qlognparego` | `qLogNParEGO` | Log noisy expected improvement of a new random augmented Chebyshev scalarization |

Install the optional dependency and run either method directly:

```bash
.venv/bin/python -m pip install -e '.[mobo,p003,plot]'
.venv/bin/flowfield-optimize --problem P003 --dimension 500 \
    --optimizer qlognehvi --seed 42 --budget 100 \
    --backend native --timeout 14400 \
    --output runs/p003/mobo/qlognehvi-d500-42
```

Replace `qlognehvi` with `qlognparego` and choose a fresh output directory for
the second method. The existing `--dimension` option selects the design grid
and medium CFD mesh. No configuration file or scalar objective weights are
needed. Both power and current-density uniformity remain active objectives.

The benchmark runner also accepts both methods across seeds:

```bash
.venv/bin/flowfield-benchmark --problem P003 --dimension 500 \
    --optimizers qlognehvi qlognparego --seeds 42 43 44 45 46 \
    --budget 100 --backend native --timeout 14400 --no-ioh \
    --output runs/p003/mobo/d500-seeds42-46
```

Add `--dry-run` to either command to inspect settings without installing
BoTorch, writing files or running CFD. Actual execution uses BoTorch 0.16.1
with a CPU, double-precision `SingleTaskGP`, independent standardized outputs,
the default dimension-scaled RBF priors and learned observation noise.
All FlowField objectives are minimized: the adapter negates them for BoTorch's
maximization convention. Named constraints retain their `g(x) <= 0` direction.
At least two finite named objectives are required; there is no scalar fallback.

Both adapters propose one evaluation at a time (`q=1`). They select the largest
BoTorch acquisition value over a fresh uniform candidate pool. This is a finite
candidate approximation, not BoTorch's continuous multistart acquisition
optimizer. P003 candidates are never repaired: its channel-volume constraint is
modeled as a separate output and used in acquisition feasibility weighting.
The GP observes the submitted coordinates, including infeasible designs.
Other problems may explicitly provide a repair hook; a constraint enforced by
that hook is checked against returned results and excluded from the GP.

`--bo-initial-points` controls initialization attempts including the baseline
(default 5). `--bo-candidates` controls pool size (default 2048), and
`--mobo-mc-samples` controls Sobol Monte Carlo samples (default 128; power of two,
at least 16). Initial candidates use a seeded Latin hypercube. Failed attempts
still count against the budget and are excluded from the GP and Pareto archive;
their scalar failure penalties are never treated as physical measurements.
If failures leave fewer than two valid observations, initialization continues
within the original attempt budget. A numerical model/acquisition failure stops
the run rather than silently switching algorithms.

By default qLogNEHVI infers its acquisition reference point once, at its first
model step, from feasible valid observations (or all valid observations if none
are feasible). It freezes that point for the rest of the run. To set a common
point explicitly, pass `--mobo-reference-point` as a JSON object whose keys
exactly match the raw objective names and whose values use the original
minimization signs and units. For example, the *acquisition* setting
`'{"negative_power_domain_W":0,"current_std_A_m2":1000}'` specifies zero power
and 1,000 A/m² standard deviation; it is not a validated benchmark scoring
reference. qLogNParEGO draws a new seeded Dirichlet(1) scalarization vector at
each model step and requires no hypervolume reference point. Its weights are
independent of P003's scalar power/uniformity weights.

Complete observations and acquisition metadata are journaled. The effective
reference point and qLogNParEGO weights are recorded in proposal metadata;
`pareto.json` contains all observed feasible nondominated designs. Resume and
budget extension use the existing commands and reconstruct proposals without
rerunning CFD. Resume verifies settings and the original Python, NumPy, SciPy,
PyTorch, BoTorch, GPyTorch and linear-operator versions. Model/acquisition work
uses one PyTorch CPU thread and restores the caller's thread count and CPU RNG.

These adapters use the multi-objective/Pareto execution path. Select
`--regime multi` explicitly and use `flowfield-analyze` below for shared
hypervolume scoring. Scalar `best_objective` and IOH traces remain diagnostics;
do not use them to rank these algorithms' Pareto-front quality. Acquisition
reference points inferred separately per run are not a common scoring reference.
The adapters accept full P003 dimensions, but correctness tests at 500 and
6,000 variables do not establish sample efficiency at those dimensions.

The implementations use the upstream [BoTorch 0.16.1 acquisition APIs](https://botorch.readthedocs.io/en/v0.16.1/acquisition.html)
for [qLogNEHVI](https://botorch.readthedocs.io/en/v0.16.1/_modules/botorch/acquisition/multi_objective/logei.html)
and [qLogNParEGO](https://botorch.readthedocs.io/en/v0.16.1/_modules/botorch/acquisition/multi_objective/parego.html).

## Objective regimes and IOHinspector analysis

`flowfield-optimize` and `flowfield-benchmark` accept `--regime single|multi`.
The Python `optimize`, `plan_benchmark`, and `run_benchmark` APIs accept the same
`regime` keyword. Explicit selections reject incompatible optimizers before
preflight or CFD. Existing commands that omit it retain per-optimizer inference.

| Regime | Optimizers | Benchmark result |
| --- | --- | --- |
| `single` | random, CMA-ES, lq-CMA-ES, PSO, DE, BO, TuRBO, COBYLA, SCBO, qnei, FuRBO, AL-CMA-ES, SRES | Best feasible scalar objective |
| `multi` | random, NSGA-II, qLogNEHVI, qLogNParEGO | Feasible Pareto archive and hypervolume history |

Random search uses the same proposals in both regimes. In `multi` it also
maintains `pareto.json`. Explicit multi-objective execution requires at least
two finite named raw objectives; scalar values remain diagnostic. The regime
and validation policy are saved and cannot change on resume. P003 uses
`negative_power_domain_W` and `current_std_A_m2`, both minimized, regardless
of its scalar power/uniformity weights. Its channel-volume constraint remains
`g(x) <= 0`, with feasibility tolerance `1e-12`.

P002 supports the same regime with its original seven variables and the raw
objectives `voltage_V` and `pressure_sum_Pa`, both minimized. Its configured
scalarization (`total_power_w`, `voltage_v`, or `pressure_sum_pa`) only affects
scalar diagnostics during a multi-objective run.

`flowfield-benchmark --population N` sets the population for selected NSGA-II,
CMA-ES, lq-CMA-ES, PSO, DE, AL-CMA-ES, and SRES runs (default 4); it leaves random
and BO methods alone. `--sigma` sets the normalized initial step size for
CMA-ES, lq-CMA-ES, AL-CMA-ES and SRES. See the
[constrained evolution guide](#al-cma-es-and-sres-constrained-evolution-strategies)
for the AL-CMA-ES and SRES defaults and their reference variants.
PSO is a continuous scalar optimizer with no extra optimizer dependency. Its
baseline consumes one attempt outside the swarm; see the
[PSO guide](#particle-swarm-optimization-pso) for examples and
the fixed update coefficients.
DE includes the baseline in its initial population; see the
[DE guide](#differential-evolution-de) for its initialization and budget accounting.
`--failure-penalty VALUE` applies the same explicit failure policy to every
selected run. Rejected meshes and failed solves still count as attempts;
their scalar penalties never become physical objective vectors or contribute
to feasible hypervolume. Without this option, CFD failures stop the campaign.
Both controls are validated by `--dry-run` and recorded in the campaign plan.

### P002 multi-objective benchmark

Install the optimizer, logging, and analysis dependencies, then run this small
proof of concept on the server after loading OpenFOAM v2312:

```bash
.venv/bin/python -m pip install -e '.[mobo,ioh,inspector,plot]'

.venv/bin/flowfield-benchmark \
    --problem P002 --regime multi \
    --optimizers random nsga2 qlognehvi qlognparego \
    --seeds 42 --budget 6 --population 4 \
    --bo-initial-points 3 --bo-candidates 64 --mobo-mc-samples 32 \
    --failure-penalty 1000000 --backend native --timeout 1800 \
    --output runs/p002/multi-poc-42

.venv/bin/flowfield-analyze \
    --input runs/p002/multi-poc-42 --regime multi \
    --output runs/p002/multi-poc-42-analysis
```

For local use, select `--backend docker` with Docker Desktop and the v2312
image ready. The four methods run sequentially, spending at most 24 CFD
attempts including baselines and failures. This is a pipeline check, not a
comparison of optimizer performance. `--population 4` applies to NSGA-II;
random and BO retain their own sampling policies. Add `--dry-run` to validate
the plan without running CFD or creating files. Always choose a new output.

The scalar failure penalty is only a continuation policy and diagnostic. A
failed solve has no physical voltage/pressure vector, is excluded from GP
training and Pareto archives, and contributes no hypervolume improvement.
The campaign manifest records the objective names and links each run's
`P002/<optimizer>/seed-<seed>/pareto.json`. The analysis produces a
`convergence.png`, `indicators.csv`, and IOHinspector dataset. Higher feasible
hypervolume is better. Keep `analysis-settings.json` to freeze the shared
normalization/reference across later comparisons with `--settings`.

For a longer run that survives disconnecting SSH, choose a fresh campaign path:

```bash
mkdir -p runs/p002
campaign="runs/p002/multi-b100-seeds42-46"
nohup bash -c '
    set -e
    export PYTHONUNBUFFERED=1
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    .venv/bin/flowfield-benchmark \
        --problem P002 --regime multi \
        --optimizers random nsga2 qlognehvi qlognparego \
        --seeds 42 43 44 45 46 --budget 100 --population 10 \
        --failure-penalty 1000000 --backend native --timeout 1800 \
        --output "$1"
    .venv/bin/flowfield-analyze --input "$1" --regime multi \
        --output "${1}-analysis"
' _ "$campaign" > "${campaign}.log" 2>&1 < /dev/null &
echo $! > "${campaign}.pid"
```

This runs 20 optimizer/seed combinations sequentially, with a maximum of 2,000
attempts, using the default BO settings. It does not modify P002's geometry,
seven-variable dimension, coarse mesh policy, or convergence tolerances.
`tail -f "${campaign}.log"` follows the log. Existing results can be analyzed
separately without new CFD, for example:

```bash
.venv/bin/flowfield-analyze --input runs/p002/nsga2 --regime multi \
    --output runs/p002/nsga2-hypervolume
```

### P003 multi-objective proof of concept

For a small **local** P003 proof of concept, start Docker Desktop and use the
existing OpenFOAM v2312 image. If the image is absent, pull it first with
`docker pull opencfd/openfoam-default:2312`. No SSH or external server is used:

```bash
cd /Users/zhuang/FlowField
.venv/bin/python -m pip install -e '.[mobo,p003,ioh,inspector]'

.venv/bin/flowfield-benchmark \
    --problem P003 --dimension 500 --regime multi \
    --optimizers nsga2 qlognehvi qlognparego --seeds 42 --budget 6 \
    --bo-initial-points 3 --bo-candidates 64 --mobo-mc-samples 32 \
    --backend docker --timeout 14400 \
    --output runs/p003/multi-poc-d500-42

.venv/bin/flowfield-analyze \
    --input runs/p003/multi-poc-d500-42 --regime multi \
    --output runs/p003/multi-poc-d500-42-analysis
```

This spends at most 18 CFD attempts: six per optimizer, including each baseline.
The medium mesh and 500-variable parameterization are unchanged. Six attempts
and one seed verify the pipeline; they do not establish algorithm performance.
Use new output paths for another campaign. Add `--dry-run` to the benchmark
command to validate the plan without creating files or launching CFD. Native
Linux execution can instead use `--backend native` after sourcing OpenFOAM.

Analysis only reads existing journals and never instantiates a problem or
executes a solver. It also works on older scalar-optimizer runs that retained
both raw objectives:

```bash
.venv/bin/flowfield-analyze \
    --input runs/p003-turbo-42 --regime multi \
    --output runs/p003/turbo42-hypervolume
```

Inputs may be run directories, parent/benchmark directories, or individual
`evaluations.jsonl` paths. Resume-session copies are excluded; overlapping
input paths are deduplicated. Duplicate algorithm/seed runs are rejected.
Analyze each problem/configuration, dimension and failure policy separately.
Unfinished and failed attempts remain in the evaluation clock. Only valid,
feasible objective vectors contribute hypervolume. A recovered attempt is
counted once; a run without a feasible solution has zero hypervolume. If no
selected run has feasible observations, provide an explicit reference point.
Incomplete/truncated JSON lines are rejected; retry once the writer finishes.

The new analysis directory contains:

- `evaluations.csv`, `mapping.json`, `columns.json`: all attempts, raw objective
  vectors, constraints, validity, feasibility and recorded evaluation times.
- `iohinspector/`: the converted IOHinspector Parquet dataset, ready for
  `DataManager.add_dataset(...)`. No upload occurs.
- `analysis.json`, `indicators.csv`, `convergence.png`: per-run anytime scores
  at every recorded attempt, without extrapolating to unspent budget.
- `analysis-settings.json` in multi mode: shared objective normalization and
  the hypervolume reference, plus the problem identity for reuse.

To compare mean hypervolume across seeds for the 500-dimensional P003 runs:

```bash
base="runs/p003/multi-d500"
.venv/bin/flowfield-analyze \
    --input "$base/nsga2" "$base/qlognehvi" "$base/qlognparego" \
    --regime multi --plot-kind mean-convergence \
    --output "$base/plots/mean-hypervolume"
```

The figure is `plots/mean-hypervolume/convergence.png`. Use a new output
directory for each analysis. Each curve averages the per-seed feasible
hypervolumes, with a shaded ±1 sample standard deviation and the legend below
the axes. All algorithms/seeds share the same normalization and reference.
Higher hypervolume is better. The mean requires at least two seeds per algorithm
and stops at its shortest seed history, including zero-hypervolume seeds.
Pareto fronts are not pooled across seeds. Original vectors and individual
indicator histories remain in the exports; omit `--plot-kind mean-convergence`
to draw individual seed curves instead. Python callers can pass
`plot_kind='mean-convergence'` to `analyze_runs(...)`.

Hypervolume is computed by IOHinspector 0.2.1's `add_indicator` and `HyperVolume`,
using moocore 0.3.2. Full histories are imported with `monotonic=False`; filtering
by scalar improvements would lose genuine Pareto improvements. Invalid and
infeasible rows are represented by zero-volume reference points only in the
temporary scoring frame; the exported physical objectives are retained.

By default, each objective is normalized using the minimum and maximum over
**all selected feasible observations, across algorithms and seeds**. The shared
reference is `(1.1, ..., 1.1)` in normalized coordinates. A constant axis uses
`max(abs(value), 1)` as its recorded scale. These are empirical analysis
settings, not a known Pareto front or optimal hypervolume. Reuse the generated
settings for later comparisons; independently normalized reports have different
scales and their scores must not be compared directly:

```bash
.venv/bin/flowfield-analyze --input runs/p003/multi-poc-d500-42 \
    --settings runs/p003/multi-poc-d500-42-analysis/analysis-settings.json \
    --output runs/p003/multi-poc-d500-42-analysis-repeat
```

Alternatively, `--reference-point` accepts a JSON map with **raw minimization
values** for every objective. This disables normalization and produces
hypervolume in the product of the raw objective units. For example,
`'{"negative_power_domain_W":0,"current_std_A_m2":1000}'` is a user-selected
reference, not a physically validated standard. Designs outside that reference
box contribute no volume. This scoring reference is independent of BoTorch's
`--mobo-reference-point` acquisition setting.

Recorded cumulative time is the sum of evaluation durations, excluding BO
fitting/proposal overhead. It becomes unknown when a duration is missing; it
is not reported as total campaign wall time. Source journal hashes and analysis
dependency versions are included in `analysis.json`.

For single-objective runs, use `flowfield-analyze --regime single` to export
the same IOHinspector dataset and compute best feasible scalar histories.
`flowfield analyze` is an equivalent entry point. To access the exported data
directly (without discarding scalar non-improvements):

```python
from iohinspector import DataManager

manager = DataManager()
manager.add_dataset("runs/p003/multi-poc-d500-42-analysis/iohinspector")
data = manager.load(monotonic=False, include_meta_data=True)
# columns.json maps objective_0, objective_1, ... to physical objective names.
```

See the [IOHinspector project](https://github.com/IOHprofiler/IOHinspector) and
its [multi-objective tutorial](https://github.com/IOHprofiler/IOHinspector/blob/main/examples/MO_Examples.ipynb).

## Plot convergence while an optimization is running

Compare just the first 200 evaluation attempts, including running constrained jobs:

```bash
.venv/bin/flowfield-plot \
    runs/p003/constrained/scbo runs/p003/constrained/qnei \
    --kind convergence --allow-incomplete --max-evaluations 200 \
    --output runs/p003/constrained/plots/convergence-first-200.png
```

`--max-evaluations` caps the history before computing best-so-far values, counting
the baseline and saved failed attempts. `--allow-incomplete` reads a snapshot of
finished observations without changing the active run, synthesizing interruption
penalties, or rerunning CFD. Pending evaluations and partial final journal lines
are omitted. Curves stop at the last available observation if it is below the
limit. Remove the limit to show all available evaluations, or rerun to refresh.
Both options also support `--kind mean-convergence`; its mean and standard
deviation use the capped histories and stop at each optimizer's shortest seed.
The default remains to require completed runs.

To average across seeds, use the same inputs and options with
`--kind mean-convergence` and an output such as `plots/mean-convergence-first-200.png`.
Each optimizer has one curve: the arithmetic mean of each seed's best feasible
objective at that evaluation count. The shaded band is ±1 sample standard
deviation across seeds. At least two seeds per optimizer are required, with
matching physical objective/configuration and failure policy. Both convergence
plot types place the legend below the axes, outside the data area.

## Plot objective histories

Plot the scalar score and every named raw objective against evaluation attempts:

```bash
python -m pip install -e '.[plot]'
flowfield plot runs/my-run --kind objectives --output runs/plots/objectives.png
```

```python
from flowfield.benchmarking import plot_objectives

figure = plot_objectives('runs/my-run', output='runs/plots/objectives.pdf')
```

The returned Matplotlib Figure has a scalar panel followed by one panel per raw
objective in alphabetical order, each with its own y scale. This supports scalar
and multi-objective optimizers, including scalarized problems whose raw
components have different units. Raw values retain their saved names, signs and
units; the scalar includes any constraint penalties. Journals without named
objectives produce just the scalar panel.

An iteration here is one evaluation attempt, including the baseline and failed
attempts, rather than an optimizer generation. Curves show candidate values,
not best-so-far values. Circles mark feasible candidates, crosses mark constraint
violations, and failed or missing values leave gaps. A missing component never
falls back to the scalar score. Lines stop at the last actual attempt.

Pass one run directory, a parent directory, or a list of directories to compare
completed runs of the same problem/configuration and dimension. Different
budgets and optimizer failure policies are labeled in the legends. PNG, SVG and
PDF are supported. Plotting only reads saved journals; it never reruns CFD.

## Plot a multi-objective Pareto front

Use the saved `pareto.json` archive to plot all observed feasible nondominated
designs, including designs from a partial final generation:

```bash
flowfield plot runs/p002-nsga2-42 --kind pareto --output runs/plots/pareto.png
```

```python
from flowfield.benchmarking import plot_pareto

ax = plot_pareto('runs/p002-nsga2-42',
                 objectives=('pressure_sum_Pa', 'voltage_V'),
                 output='runs/plots/pareto.pdf')
```

The function returns a Matplotlib Axes and accepts an existing `ax=`. Pass run
directories, parents containing NSGA-II or BoTorch multi-objective runs, or `pareto.json` files with their
adjacent `experiment.json` manifests. Multiple runs get separate series; their
objective/configuration, dimension and failure policy must match. Different
budgets are allowed and labeled. PNG, SVG and PDF output are supported.

Two raw objectives are selected automatically in alphabetical order. Override
the axes with `objectives=(x_name, y_name)` or `--objectives X Y`. For more than
two objectives, an explicit pair is required: the plot projects the full Pareto
set without recomputing dominance on just those two axes. Two-objective points
are connected in x order as a visual guide; higher-dimensional projections use
markers only. All objectives retain their saved signs and units and are
minimized. Scalar diagnostic scores are not used as coordinates.

The plot reads the archive directly without replaying journals or rerunning CFD.
It also supports snapshots from interrupted runs and labels the result as a
saved front, not a completed optimization. An empty archive with known objective
names is shown explicitly; an archive without at least two known objectives
cannot define a two-dimensional plot.

## Responsibility boundaries

| Concern | Owner | Contract |
| --- | --- | --- |
| Discovery and requirements | `catalog.py`, `registry.py` | Metadata and lazy factory selection |
| Configured inspection | `inspection.py` | Bounds, baseline, identity; no execution |
| Mathematical problem | `problem.py`, `problems/<level>/<id>/` | Design → objectives, constraints, status, evidence |
| Geometry and physical model | Each problem's config, geometry, mesh and case modules | Design → immutable case inputs |
| Simulation lifecycle | `evaluation.py`, `runtime.py` | Validate inputs, run once, record failures and timing |
| Physical metrics and scalarization | Each problem's metrics/extraction modules | Saved solver outputs → declared formulation |
| One optimization run | `optimization/runner.py`, samplers and state | Proposal/feedback, budget, journal and resume |
| Optimizer CLI policy | `optimization/cli.py` | CLI settings and multi-problem orchestration |
| Experiment planning | `benchmarking/planning.py` | Problem × optimizer × seed specification |
| Experiment execution | `benchmarking/runner.py` | Fresh independent runs and matrix manifest |
| Reporting | `benchmarking/analysis.py`, `plotting.py`, `ioh.py` | Saved traces and optional export |
| User entry points | `cli.py`, problem-specific CLIs | Argument transport and dispatch |

The execution core imports no concrete benchmark implementation. The top-level
CLI imports neither an optimizer nor a simulation implementation for discovery.
Importing a concrete problem through an existing public class name remains
supported and loads only that problem's implementation package.

The paper motivates flexible formulations from multiple physical outputs.
FlowField retains named raw objectives and constraints alongside the explicit
scalarization owned by each problem. Changing an objective or its weights must
change its instance identity. The refactor does not introduce silent
reweighting, fake cheap CFD, new surrogate models, BBOB transformations or HPC
scheduling. MECHBench itself describes instance transformations and faster
surrogate/multi-fidelity evaluations as future work (Section 4).

## Add a benchmark without changing an optimizer

Implement `FlowFieldProblem.decode` and `evaluate_raw`, declare bounds, and
provide `initial_design` when the midpoint is not a physical baseline. Use
`CFDProblem` plus `CaseDefinition` only when standalone simulation cases apply.
Keep fixed-input checks in `preflight` and optimization-specific setup checks
in `validate_optimization` if needed. Constructors, inspection and decoding must
not create cases or execute solvers.

```python
from flowfield import ProblemInfo, register_problem

register_problem('MyProblem', MyProblem,
    info=ProblemInfo('MyProblem', 'My physical design problem', level=2,
                     evaluation_kind='cfd', requirements=('My solver',)))
```

Registration is explicit and process-local. Custom problems can participate in
filtered discovery, inspection and the same experiment runners. To ship a new
built-in, add its lazy factory path and description to `catalog.BUILTINS`, bundle
its necessary resources, and verify its mathematical and physical contract.
Optional dependencies should load where their functionality is used.

Existing `create_problem`, `get_problem`, problem-class imports, dedicated
problem commands, `flowfield-optimize`, `flowfield-benchmark`, `flowfield-plot`
and `flowfield-check` remain supported. The old P000 physical-unit commands
still work; their implementation now lives in `problems/p000/cli.py` and can
also be called explicitly through `flowfield p000` or `flowfield-p000`.
