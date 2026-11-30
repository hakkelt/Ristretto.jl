# Known bugs

Open problems in the source on 2026-11-30. Paths are relative to the repository. Re-check an
entry against the source before acting on it, and fix a bug in `deps/` code on the owning fork branch (`package-dev.md`), never in
`deps/` itself.

## Ristretto

**Component tests can hang under load.** `reconstruct: components interact with task splitting` and
`on_iteration on the component path yields a ReconImage with components` were seen to time out
(over 280 s and over 900 s) with 2 to 4 threads, with the main thread in
`_direct_reconstruct_components` (`src/reconstruction/direct_reconstruct_dispatch.jl`) and the GC threads
at 100 %. Not investigated; node load may explain it.

## Dependencies (fix on the fork, then re-vendor)

**ADMM warm start resets the auxiliary variables to zero.** `prepare_initial_duals`
(`deps/ProximalAlgorithms/src/algorithms/admm.jl:200-219`) zero-fills `y0` and `z0`, and nothing in
`src/` sets them. With `x₀` given, the first x-step solves `(AᴴA + ρBᴴB)x = Aᴴy` and jumps away from the
warm start (in one real-time series the objective rose from 1.84e4 to 2.19e4). A fix exists as ProximalAlgorithms fork
PR hakkelt/ProximalAlgorithms.jl#19 (branch `fix/admm-warm-start-z0`, default `z0 = Bᵢ x0`, stacked on #20
below); it is not in `deps/vendor.toml`. Repro: solve with `algorithm = ADMM()`, then rerun with
`x₀ = unname(x)`, `maxit = 1` and `on_iteration = IterationTrace()` and compare `‖x₁ − x₀‖/‖x₀‖`; use
`scaling = NoScaling()` in both runs so that `x₀` is in the solver's units. Workaround: pass
`ADMM(; z0 = …)` with `Bᵢ x` per term.

**ADMM's inner CG uses an absolute tolerance.** `ADMM()` passes `cg_tol = min(1e-2, 100 tol)`
(`admm.jl:567`) to CG, whose stop is `sqrt(r²) ≤ tol` (`deps/ProximalAlgorithms/src/algorithms/cg.jl:425`).
When the residual of the warm-started x-update is already below it, CG takes no step, x freezes and ADMM
runs to `maxit`. It depends on the data's scale. Ristretto sets ADMM's `cg_maxit` to 10 but not `cg_tol`
(`patch_algorithm_with_default_values` in `src/reconstruction/build_model.jl`). A fix that makes `cg_tol` relative to the warm-start residual is
fork PR hakkelt/ProximalAlgorithms.jl#20 (`fix/admm-cg-relative-tol`), not vendored; ADMM iteration counts
will change when it is.

**Array-valued parameters of some proximal functions may fail on a GPU.** On device storage these
proximal steps run an indexed broadcast (`map_prox_idx!`/`map_reduce_prox_idx!`) whose closure captures
an array: `SqrNormL2` with an array λ captures `lambda` (`deps/ProximalOperators/src/functions/sqrNormL2.jl`),
`IndBox` and `IndRealBox` with array bounds capture `lb`/`ub` (`indBox.jl:60`, `indRealBox.jl:56`), and
scalar-λ `NormL1` with an array γ captures `gamma` and `f` (`normL1.jl`). A weighted `NormL1` (array λ)
avoids this shape with a plain broadcast that takes the weights as an argument (`weighted_prox_device!`,
`normL1.jl:83`). In Ristretto this reaches `BoxConstraint` with array bounds
(`src/regularization/constraint_reg.jl:107-115`) and `L2Image` with an array λ when a splitting algorithm
takes its proximal step. Unverified on a device. Workaround: put the weights into a diagonal operator and
keep λ scalar.

## Limitations and unconfirmed reports

**Threaded FFTW segfault.** Intermittent segfaults in threaded FFTW plans inside FFTW.jl's task
callback (`spawn_apply`), with a threefold slowdown as well, when a threaded FFTW plan is applied
from inside user code's own `Threads.@threads` loop. The encoding operators (`DFT`, `NFFTOp`) plan
with FFTL and are not affected. FFTW still runs in the preprocessing helpers (sensitivity
estimation, coil compression, FOV shift, gradient delays), in simulation (`simulate_acquisition`,
the sampling-pattern PSF, the SPARKLING mesh FFTs) and in DSPOperators' `Conv`/`Xcorr`. Workaround:
`FFTW.set_num_threads(1)` (or `num_threads = 1` / `threaded = false` where offered) before calling
those from a threaded loop.

**Chambolle–Pock NFFT pair on the host (low confidence).** A user report gives 0.8 s / 1.4 s
per NFFT pair "through Ristretto defaults" in a GPU run, against 13 / 39 ms for a device `NFFTOp`. This
contradicts `docs/src/high-level/gpu.md`, which lists the NFFT as native. Check where the operator's
arrays live before filing it.
