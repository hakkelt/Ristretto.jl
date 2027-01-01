---
name: ristretto
description: >-
  Load first whenever a task uses Ristretto (`using Ristretto`, its API, examples or docs), reconstructs or simulates MRI data with Ristretto in Julia, or works on the Ristretto.jl source. Map of Ristretto.jl (Regularized Imaging Solvers Toolbox, an MIT-licensed MRI reconstruction package, github.com/hakkelt/Ristretto.jl) — every feature group with its entry points, data/dimension conventions, where each topic is documented, and gotchas. Covers AcquisitionInfo (Cartesian and non-Cartesian), reconstruct/IterativeReconstruction/DirectReconstruction, regularizers (wavelet, TV, TGV, low-rank, LLR, structured low-rank, PnP, …), solvers (CG/CGNR, FISTA, POGM, ADMM, PDHG, …), scaling and ReconstructionConfig, preprocessing (DCF, prewhitening, coil compression, ESPIRiT/sensitivities, gradient-delay correction), partial Fourier, GRAPPA, SPIRiT, subspace/L+S decomposition, simulation (phantoms, trajectories, sampling patterns), analysis (pseudo-replica, SNR), export (NIfTI/DICOM/MRD), GPU, task splitting, and the low-level operator / StructuredOptimization interface.
---

# Ristretto.jl

Ristretto (GitHub `hakkelt/Ristretto.jl`, MIT license) is an MRI reconstruction
package for Julia ≥ 1.11. It is registered in General: `Pkg.add("Ristretto")`. To use a local checkout, use
`Pkg.develop(path = …)` or a `[sources] Ristretto = {path = "…"}` entry. The package vendors its author's forks of OperatorCore, AbstractOperators,
NFFT, ProximalOperators, ProximalAlgorithms and StructuredOptimization under `deps/` and includes
them as submodules. Reach them as `Ristretto.AbstractOperators`, `Ristretto.StructuredOptimization`,
`Ristretto.NFFT` and so on; never `Pkg.add` the upstream packages.

This skill describes version 0.2.2. Check the `version` line of the checkout's `Project.toml` before
relying on a name or signature from it.

**Where to read.** `pkgdir(Ristretto)` is the source of the version in use (a `Pkg.develop`ed
checkout or the cloned repository); this skill is `skills/ristretto` in that repository. The sources of
truth are
`src/Ristretto.jl` (the `export` and `public` lists), the docstrings under `src/`,
`docs/src/high-level/*.md`, `docs/src/low-level/*.md`, `docs/src/theory.md`, the tutorials in
`docs/literate/NN_*.jl` (01 getting started, 02 acquisition info, 03 simulation, 04 reconstruction
methods, 05 regularization, 06 algorithms and configuration, 07 dynamic data and decomposition,
08 non-Cartesian, 09 real Cartesian data, 10 real dynamic data, 11 advanced reconstruction,
12 low-level interface), `AGENTS.md` and `NAMING.md`.

## Core workflow

```julia
using Ristretto
acq = AcquisitionInfo(ksp; sensitivity_maps = smaps, subsampling = (:, mask_ky), image_size = (nx, ny))
x0  = reconstruct(acq)                     # DirectReconstruction(): adjoint, coil-combined with the maps
m   = IterativeReconstruction(L1Wavelet(0.2), TotalVariation(0.3); maxit = 50, reltol = 1e-4)
x   = reconstruct(acq, m; scaling = KSpaceNoiseScaling(), verbosity = ProgressBar())
x   = reconstruct(acq, m; config = ReconstructionConfig(; verbosity = Verbose()), disable_task_splitting = true)
img = unname(x)                            # x is a ReconImage (an AbstractArray carrying a Header)
```

The signature is `reconstruct(acq, method = DirectReconstruction(); x₀ = nothing, kwargs...)`
(`src/reconstruction/reconstruct.jl:41`). Run settings are keywords (`scaling`, `verbosity`,
`threaded`, `task_executor`, `disable_task_splitting`,
`disable_inverse_scale_output`) or a `config = ReconstructionConfig(...)`, and keywords given next to
`config` override its fields.

## Always-on rules

- `maxit`, `reltol`, `algorithm` and `on_iteration` belong to the method. Passed to `reconstruct` they
  throw with a pointer to the right place (`src/reconstruction/config.jl`, the table of misplaced
  keywords). `IterativeReconstruction` defaults to `maxit = 100` and `reltol = 1e-4`, but an algorithm
  constructed with its own `maxit` (or `tol`/`stop`) wins: `algorithm = FISTA(maxit = 500)` runs 500
  iterations. Setting the same limit on both the method and the algorithm throws an `ArgumentError`.
- The spatial regularizers (`L1Wavelet`, `L0Wavelet`, `L1MSTransform` and its named forms `L1Contourlets`, `L1Shearlets`, `L1Surfacelets`, `TotalVariation`, `AnisotropicTotalVariation`,
  `SecondOrderTotalVariation`, `EdgePreservingRoughness`, `TotalGeneralizedVariation`, and `PlugAndPlay`) take a `dims`
  keyword. The default `nothing` means the spatial dimensions the acquisition encodes, but only inside
  `reconstruct` (`L1MSTransform` and its named forms first take the transform's own number of dimensions); see
  `reference/regularizers.md`.
- Cartesian subsampled k-space is **compacted**: it holds only the acquired samples. `image_size` is
  inferred from Bool masks and `:`, but must be given for ranges and index vectors.
- Trajectories are in cycles per pixel, and NFFT nodes must lie in **[-0.5, 0.5)**.
- A per-frame non-Cartesian trajectory whose frame count cannot be read unambiguously from the axis
  names or sizes needs `frame_dims` (see `reference/dynamic-noncartesian.md`).
- `simulate_acquisition` drops the sensitivity maps unless `keep_sensitivity_maps = true`.
- `compress_coils(acq, n)`, `estimate_sensitivities`, `density_compensation`, `prewhiten` and `shift_fov` each return
  a new `AcquisitionInfo`. The compression matrix itself comes from `coil_compression_matrix`.
- An acquisition carrying `:calibration` extra profiles (MRD imports often do) needs `calibration = :kspace`
  or `:extra_profiles` in `estimate_sensitivities`, `GRAPPA`, `SPIRiT` and `spirit_kernel`.
- Invalid input throws `ArgumentError` or `DimensionMismatch` with a message naming the offending
  argument or term.
- Work in one persistent Julia session (a REPL, or a Julia MCP server if the agent has one): the first
  `reconstruct` compiles for a minute or two, later calls take well under a second.
- Changing Ristretto itself (and never editing `deps/` directly) is described in `reference/package-dev.md`.

## Reference files (load only what the task needs)

| Task | File |
|---|---|
| Build an `AcquisitionInfo`, dimensions and names, FFT shifts, headers, raw MRD | `reference/acquisition-and-conventions.md` |
| Real-time or per-frame radial, time dimensions, task splitting of dynamic data | `reference/dynamic-noncartesian.md` |
| Pick or tune a regularizer, λ start values, signatures, the `dims` keyword | `reference/regularizers.md` |
| Methods (direct, GRAPPA, SPIRiT, partial Fourier, L+S), algorithms, configuration, scaling, threading | `reference/solvers-and-config.md` |
| DCF, prewhitening, coil compression, sensitivities, gradient delays, FOV shifts | `reference/preprocessing.md` |
| Running on a GPU, and what falls back to the host | `reference/gpu.md` |
| Phantoms, sampling patterns, trajectories, noise, pseudo-replica and SNR, NIfTI/DICOM/MRD | `reference/simulation-analysis-export.md` |
| Encoding operators, `build_model`, `@minimize`, custom regularizers, signal models and scalings | `reference/low-level.md` |
| Changing the package: tests, docs, commits, vendoring | `reference/package-dev.md` |
| Something errors or looks wrong | `reference/gotchas.md` |
