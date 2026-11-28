# Methods, solvers and run configuration

Documentation: `docs/src/high-level/methods.md`, `reconstruction.md`, `algorithms.md`,
`image_decomposition.md`, `performance.md` and `task_splitting.md`; tutorials
`04_reconstruction_methods.jl` and `06_algorithms_and_configuration.jl`. Source: `src/reconstruction/**`.

## reconstruct and ReconstructionConfig

```julia
reconstruct(acq, method = DirectReconstruction(); x₀ = nothing, kwargs...)   # reconstruct.jl:39
ReconstructionConfig(; scaling = QuantileScaling(), verbosity = Silent(), threaded = Threads.nthreads() > 1,
    task_executor = nothing, disable_inverse_scale_output = false, disable_task_splitting = nothing,
    fft_planning = :auto)                                                     # config.jl:77
ReconstructionConfig(conf; disable_task_splitting = true)                    # extend an existing one
reconstruct(acq, m; config = conf, verbosity = Verbose())                    # keywords override config
```

- Unknown keywords throw. `maxit`, `tol`, `reltol`, `algorithm`, `on_iteration`, `verbose`, `freq` and
  `printfunc` throw with a message saying where they belong (`_METHOD_OWNED_KWARGS`, `config.jl:183`).
- `verbosity`: `Silent()`, `ProgressBar(; output = stderr, dt = 0.1)`,
  `Verbose(; printfunc = println, freq = nothing, timing = true)`, or one of `:silent`, `:progress`,
  `:verbose`.
- `task_executor`: `SequentialExecutor()` or `MultiThreadingExecutor()` (rejected on a device). The default
  picks threads when the tasks are small or at least as many as the threads.
- `disable_task_splitting = nothing` splits on the host but not on a device
  (`DEVICE_DISABLES_TASK_SPLITTING`), and not for a non-Cartesian direct or unregularized solve.
- `fft_planning`: `:auto`, `:measure` (0.1–0.3 s per 2D plan, kept in the on-disk wisdom) or `:estimate`.
  `plan_fft_wisdom(acq; rigor = :patient, threaded = true)` plans ahead of time.
- `x₀` must live where the k-space lives and have the full variable size (`Ristretto.variable_size(method, acq)`),
  split or not. Only an iterative method takes one; a direct method throws `ArgumentError`.

Scaling (`src/scaling.jl`): `QuantileScaling(p = 0.99)` (the default), `NoScaling()`, `BartScaling()`,
`MaxScaling()`, `StdScaling()`, `NoiseLevelScaling()`, `MeasurementBasedScaling()`,
`KSpaceNormScaling(target = 100)`, `SystemMatrixBasedScaling()` and `FixedScaling(scale)`, all with
positional arguments. The output is scaled back to data units unless `disable_inverse_scale_output = true`.
`pseudo_replica` requires `NoScaling` or `FixedScaling`. A custom rule subtypes `Ristretto.Scaling` and
implements `Ristretto.get_scale(scaling, acq, x₀, 𝒜)` returning a positive factor (see `low-level.md`).

## Methods

| Method | Constructor |
|---|---|
| direct | `DirectReconstruction(; coil_combination = nothing)`: `AdjointSensitivity()` with maps, `NoCoilCombination()` (one image per coil) without. `RootSumSquares()` combines a maps-less acquisition; an explicit `AdjointSensitivity()` there is an error (`src/reconstruction/direct_reconstruct_dispatch.jl`). |
| iterative | `IterativeReconstruction(regs...; algorithm = DEFAULT_ALGORITHMS, fidelity = L2Loss(), signal_model = nothing, exact_opnorm = false, maxit = 100, reltol = 1e-4, on_iteration = nothing)` |
| fidelity | `L2Loss()`, `HardConsistency(; maxit = 50, tol = 1e-6)` (pair it with `DouglasRachford()`), `NoFidelity()` |
| signal model | `TemporalBasis(Φ; time_dim = nothing)` (Φ is Nt × K), `KSpaceToImage(coil_combination = RootSumSquares())`; custom models subtype `Ristretto.SignalModel` (`low-level.md`) |
| partial Fourier | `Homodyne(; filter = LinearRamp() \| StepRamp(), coil_combination = nothing)`, `PhaseConstrained(; coil_combination, maxit = 25, tol = 1e-6)` (relative CG tolerance), `POCS(; maxit = 20, reltol = 1e-4, coil_combination)`; `coil_combination = nothing` → AdjointSensitivity with maps, NoCoilCombination without; `partial_fourier_band(acq)`; 2D only |
| GRAPPA | `GRAPPA(; kernel_size = (4, 3), calib_size = (24, 24), calib_λ = 1e-4, coil_combination = RootSumSquares())`: regular stride, full kx, contiguous ACS around the center (calibrates on the fully sampled part of the `calib_size` window); 2D, frames reconstructed one at a time; runs on the host |
| SPIRiT | `SPIRiT(; kernel_size = (5, 5), calib_size = (24, 24), maxit = 25, calib_λ = 1e-4, coil_combination, iterative = false)`; the term `SPIRiTConsistency(kernel, λ = 1.0)` with `kernel = Ristretto.spirit_kernel(acq; kernel_size, calib_size, calib_λ)` (public, not exported); `iterative = true` takes one frame |
| L+S | `IterativeReconstruction(Component(:L, LowRank(…)), Component(:S, …); …)`; `x₀` as a Tuple or NamedTuple |

### Iteration limit and tolerance

`maxit` defaults to 100 and `reltol` to 1e-4 on `IterativeReconstruction`. An algorithm constructed with its
own `maxit` runs that many iterations (`algorithm = FISTA(maxit = 500)` runs 500), and one constructed
with its own `tol` or `stop` stops by that criterion. Setting `maxit` on both the method and the algorithm,
or `reltol` on the method and `tol` on the algorithm, throws an `ArgumentError`. `maxit = nothing` and
`reltol = nothing` defer to the algorithm's values, its defaults included (FISTA's and POGM's default `maxit` is
10 000, so give one). Which parameters the caller set on an algorithm is reported by
`ProximalAlgorithms.explicit_parameters(alg)`; the method resolves this in `_resolve_termination` and
`_iteration_limit` (`src/reconstruction/methods/iterative_reconstruction.jl`).

`reltol` is relative: the absolute threshold handed to the solver is
`max(10eps, reltol * maximum(abs, x₀))`, and `0` disables the test. `on_iteration = IterationTrace(x -> metric(x))`
records `trace.iterations`, `.times` and `.values`.

## Algorithms

Aliases of the vendored ProximalAlgorithms (`src/Ristretto.jl:50-61`): `ISTA`, `FISTA`, `POGM`, `ADMM`,
`DouglasRachford`, `CG`, `CGNR`, `ChambollePock` (also `PDHG`), `VuCondat`, `NCG` and `LBFGS`.
`DEFAULT_ALGORITHMS = (CG(), CGNR(), LBFGS(), POGM(), ADMM(), DouglasRachford())`
(`src/reconstruction/methods/reconstruction_method.jl:41`): the first whose assumptions the model meets is
used. A smooth quadratic model goes to CG or CGNR, a smooth non-quadratic one to LBFGS, a single non-smooth
term whose operator has a diagonal `AᴴA` (wavelet, temporal Fourier, identity) to POGM, and everything else
to ADMM. FISTA and ISTA are used only when asked for. A tuple of candidates is allowed.

- Ristretto passes `Lf = n‖𝒜‖²` (an upper estimate) to FISTA and POGM. `exact_opnorm = true` can
  underestimate slightly, and POGM diverged on an `Lf` that was 1.2 % too low. An `Lf` set on the
  algorithm (`POGM(; Lf)`; `gamma` for DouglasRachford, `beta_f` for VuCondat) is used as given and
  skips the estimate.
- ADMM: Ristretto sets `cg_maxit = 10`. `rho`, if given, is relative to `‖𝒜‖²`, and the default penalty is
  adaptive (`SpectralRadiusApproximationPenalty`). Other keywords: `penalty_sequence`, `P`, `cg_tol`, `y0`,
  `z0`. A warm start resets `z0` to zero, and the inner CG tolerance is absolute (`known-bugs.md`). A
  research project found that the adaptive ρ oscillated on L+S while a fixed `ADMM(; rho = 0.1)` converged.
- TGV needs ADMM; if the adaptive penalty does not settle, pass a fixed `rho` (the tests use
  `ADMM(rho = 1.0)`).
- PDHG and VuCondat derive `tau`, `sigma`, `gamma1` and `gamma2` when they are omitted; the TV examples use
  `maxit = 500`.
- LBFGS: `memory = 5`, `eta`.
- The per-iteration fields an `on_iteration` callback sees are listed in `docs/src/high-level/algorithms.md:481`.

## Threading

Give Julia physical-core threads (`-t N`) and never call `BLAS.set_num_threads` yourself; solves run inside
`Ristretto.with_serial_blas`. For several workers per node set `OPENBLAS_NUM_THREADS=1`; with MKL set
`KMP_BLOCKTIME=0` before starting Julia. The NFFT operating point cannot be set through `reconstruct`, only
through `get_encoding_operator(acq; m, sigma, precompute)`, whose defaults are m = 3, σ = 1.5 and
`Ristretto.NFFT.TENSOR` (`DEFAULT_NFFT_*` in `src/encoding/fourier_operators.jl:339-341`).
