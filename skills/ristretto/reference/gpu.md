# GPU

Documentation: `docs/src/high-level/gpu.md`. Extensions: `ext/RistrettoGPUExt.jl` (any GPUArrays backend)
and `ext/RistrettoCUDAExt.jl`. Source: `src/acquisition_data/adapt.jl`, `src/encoding/host_staging.jl`.

```julia
using Ristretto, Adapt, CUDA
acq_gpu = adapt(CuArray, acq)        # k-space, maps and dcf move; trajectory and subsampling stay on the host
img_gpu = reconstruct(acq_gpu, IterativeReconstruction(TotalVariation(7e-3)))
img = Array(img_gpu)
```

There is no `device` keyword: a reconstruction runs where the k-space lives. The k-space, the maps, the
DCF and `x₀` must all be on the host or all on the device, otherwise an `ArgumentError` names both array
types. Use `ComplexF32`.

## What runs on the device (`docs/src/high-level/gpu.md:30`)

| Part | Where |
|---|---|
| Cartesian and non-Cartesian encoding (FFT, NFFT, Toeplitz normal operator), scaling, all algorithms | device |
| L1/L2/L0 image and wavelet terms, the TV family, TGV, Huber, temporal TV and Fourier, joint sparsity, constraints | device |
| `LowRank` (penalty and `max_rank` form) | device SVD (`NuclearNorm` checks `runs_natively(svd!, X)`, `deps/ProximalOperators/src/functions/nuclearNorm.jl:43`) |
| `LocallyLowRank`, `MultiScaleLowRank` | block gathering on the device; CUSOLVER's batched Jacobi solver when a block has at most 32 voxels or at most 32 frames, otherwise a Gram matrix on the device whose eigendecomposition runs **on the host** |
| `StructuredLowRank` | device |
| `L1Contourlet` | transform on the host (`StackedNSCTOp`, not thread-safe), the rest on the device |
| GRAPPA, SPIRiT, sensitivity estimation, coil compression, DCF, gradient delays | host copy, result moved back |
| prewhitening, map normalization, direct and partial-Fourier methods | device |
| simulation | host only; `adapt` the result |
| `PlugAndPlay` | the denoiser receives device arrays |

Host time in an LLR solve with large blocks and many frames is therefore expected; `LowRank` itself stays
on the device.

## Settings that differ

- `threaded` is ignored, and `MultiThreadingExecutor()` is rejected.
- Task splitting is off by default (`DEVICE_DISABLES_TASK_SPLITTING = true`); pass
  `disable_task_splitting = false` to force it. On an A100 the split solve took 0.94 to 1.44 times as long
  as the unsplit one for multi-slice data and 4.2 times as long for a 30-frame cine CG-SENSE.
- `fft_planning` has no effect.

## Known device problems (details in `known-bugs.md`)

- An array λ (`L1Image(Γ)`, `L2Image`, `L1Wavelet`, `TemporalTotalVariation`, `L1TemporalFourier`) and
  `ReferencePrior`'s reference may be host arrays: `materialize` moves them to the variable's device.
  Versions before 2026-11-17 fail on CUDA there; keep λ scalar on those.
- `BatchOp` applies a non-thread-safe operator (the contourlet) frame by frame, which is slow for long
  series.
- An unconfirmed report has a Chambolle–Pock solve "through Ristretto defaults" applying the NFFT pair on
  the host (0.8 s / 1.4 s per application), while a device `NFFTOp` built by hand ran in 13 / 39 ms.
  Check `typeof` of the operator's storage before trusting a GPU timing.
