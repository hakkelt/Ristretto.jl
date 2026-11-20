# Known bugs

Open problems in the current source (as of 2026-11-20). Paths are relative to the repository. Re-check an
entry against the source before acting on it, and fix a bug in `deps/` code on the owning fork branch (`package-dev.md`), never in
`deps/` itself.

## Ristretto

**L1Wavelet with an array λ does not stop task splitting.** `get_affected_dims(::L1Wavelet, …)`
(`src/regularization/wavelet_reg.jl:68`) returns only the spatial dimensions, also for an array λ,
whereas the element-wise terms report every dimension for one (`_elementwise_affected_dims` in
`src/regularization/regularization.jl`). With batch dimensions present, each task's wavelet coefficients
are smaller than the whole-image λ, so `materialize` throws its size `ArgumentError`. Workaround:
`disable_task_splitting = true`.

**Component tests can hang under load.** `reconstruct: components interact with task splitting` and
`on_iteration on the component path yields a ReconImage with components` were seen to time out
(over 280 s and over 900 s) with 2 to 4 threads, with the main thread in
`_direct_reconstruct_components` (`src/reconstruction/direct_reconstruct_dispatch.jl`) and the GC threads
at 100 %. Not investigated; node load may explain it.

**Odd-length Cartesian k-space center is off by one.** For odd N the Fourier operator's k-space side
uses `ifftshift`, so DC sits at `cld(N, 2) + 1` (9 of 15), while the MRD loader places k = 0 at
`N ÷ 2 + 1`, as `fftshift` and BART do. Odd encoded axes from scanner data get a one-sample offset (a
linear image phase). Even N is fine.

**TV and TGV give NaN on tutorial 09.** On the M4Raw slice of `docs/literate/09_real_data_cartesian.jl`,
`TotalVariation`, `L1Wavelet` + `TotalVariation` (ADMM) and `TotalGeneralizedVariation` (ADMM) return
all-NaN images while `L2Image` and `L1Wavelet` are finite (seen 2026-11-20; the docs build fails on it).
Not investigated.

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
(`admm.jl:567`) to CG, whose stop is `sqrt(r²) ≤ tol` (`deps/ProximalAlgorithms/src/algorithms/cg.jl:426`).
When the residual of the warm-started x-update is already below it, CG takes no step, x freezes and ADMM
runs to `maxit`. It depends on the data's scale. Ristretto sets ADMM's `cg_maxit` to 10 but not `cg_tol`
(`src/reconstruction/build_model.jl`). A fix that makes `cg_tol` relative to the warm-start residual is
fork PR hakkelt/ProximalAlgorithms.jl#20 (`fix/admm-cg-relative-tol`), not vendored; ADMM iteration counts
will change when it is.

**Array-valued parameters of some proximal functions may fail on a GPU.** `SqrNormL2` with an array λ,
`IndBox`/`IndRealBox` with array bounds and scalar-λ `NormL1` with an array γ use an indexed kernel whose
closure captures the function object (not isbits), the shape that broke the weighted `NormL1` before it was
fixed. Unverified on a device. Workaround: put the weights into a diagonal operator and keep λ scalar.

## Limitations and unconfirmed reports

**Contourlet is applied frame by frame.** `L1Contourlet` wraps `StackedNSCTOp` in a `BatchOp`
(`src/regularization/contourlet_reg.jl:44`), and `is_thread_safe(::StackedNSCTOp) = false`
(`src/encoding/contourlet_stack_op.jl:50`); on a GPU the transform runs on the host. About 6 minutes per
trial for 864 frames. Batching the 2D FFTs would fix it.

**Threaded NFFT/FFTW segfault.** Intermittent segfaults in threaded FFTW plans inside FFTW.jl's task
callback (`spawn_apply`), with a threefold slowdown as well. Seen with hand-built
`NFFTOp`s under user code's own frame threading, not through `reconstruct`. Workaround:
`NFFTOp(...; threaded = false)` and threads over frames. Repro: many threads, `Threads.@threads` over
frames, each applying a threaded `NFFTOp`.

**Chambolle–Pock NFFT pair on the host (low confidence).** A user report gives 0.8 s / 1.4 s
per NFFT pair "through Ristretto defaults" in a GPU run, against 13 / 39 ms for a device `NFFTOp`. This
contradicts `docs/src/high-level/gpu.md`, which lists the NFFT as native. Check where the operator's
arrays live before filing it.
