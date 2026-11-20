# Gotchas

## API

- Run settings go to `reconstruct` as keywords or as `config = ReconstructionConfig(...)`; there is no
  positional configuration argument. Iteration control (`maxit`, `reltol`, `algorithm`, `on_iteration`)
  goes to the method.
- `IterativeReconstruction` runs `maxit = 100` with `reltol = 1e-4` unless told otherwise. An algorithm
  constructed with its own `maxit` (or `tol`/`stop`) uses that instead, so `algorithm = FISTA(maxit = 500)`
  runs 500 iterations. Setting `maxit` on both the method and the algorithm, or `reltol` on the method
  together with `tol` on the algorithm, throws an `ArgumentError`. `maxit = nothing` or `reltol = nothing`
  defers to the algorithm's values, its defaults included.
- The spatial regularizers resolve `dims = nothing` from the acquisition only inside `reconstruct`.
  Called on an array directly (`get_operator`, `build_model`, `calculate`), a 3-D image or a named image
  with `:z` needs `dims = 2` or `dims = 3`.
- Not every term takes λ first: `L0Image`/`L0Wavelet(; threshold | count)`, `LowRank(; max_rank)`,
  `StructuredLowRank(; max_rank, window)` (the penalty form is `StructuredLowRank(λ; window)`),
  `NonNegative()`, `BoxConstraint(lower, upper)`, `PlugAndPlay(denoiser; complex_handling, strength)`.
- The wavelet defaults are `WT.db2` and `levels = 2`.
- `Component`s and bare terms cannot be mixed in one `IterativeReconstruction`.
- On a maps-less acquisition `DirectReconstruction()` returns one image per coil; ask for
  `coil_combination = RootSumSquares()` to combine them. An explicit `AdjointSensitivity()` there is an
  error.
- `compress_coils(acq, n)` returns only the compressed acquisition. Get the matrix with
  `coil_compression_matrix(acq, n)` and apply it with `compress_coils(acq_or_data, C)`. An unnamed array
  with a per-readout (`GeometricCompression`, 3-D) matrix needs `image_space = true` (maps) or `false`
  (k-space), or it throws.
- `simulate_acquisition` drops the maps unless `keep_sensitivity_maps = true`.
- `center_fraction` is a keyword of every sampling pattern: `VariableDensitySampling(dist, R; center_fraction = 0.08)`.
- `build_model(𝒜, y, regs)` returns `(terms, x, auxiliaries)` for every input.
- `materialize*`, `get_operator`, `get_encoding_operator`, `calculate`, `get_affected_dims` and the rest of
  the extension surface are `public` but not exported: qualify them with `Ristretto.` or import them.
  `Variable(T, dims...)` splats the dimensions. No dependency is reexported as a whole; only
  `NamedDimsArray`, `dimnames`, `unname`, `WT`, `wavelet`, `ContourletParams` and `parabolic_levels` are.
- `RING(; init = :bad)` throws an `ArgumentError` at construction, not when the estimate runs.
- MRD export is `save(ISMRMRDFile(path), img)`; a `.nii.gz` file needs `File{format"NIfTI"}`.
- The NFFT operating point (`m`, `sigma`, `precompute`) is only reachable through
  `get_encoding_operator`, not through `reconstruct`.

## Data

- Cartesian subsampled k-space is compacted; a zero-filled full grid is wrong input.
- Non-Cartesian k-space must have the element type `Complex{eltype(traj)}` (a Float32 trajectory needs
  ComplexF32 data).
- NFFT rejects nodes outside **[-0.5, 0.5)**: clamp a corrected or shifted trajectory and zero the few
  edge samples.
- `dcf = nothing` means no density compensation. A DCF turns the adjoint into gridding, which matters for
  CG and for operator norms.
- A per-frame trajectory whose frame axes are not evident from the names or sizes is read as shared:
  pass `frame_dims` (`dynamic-noncartesian.md`).
- The slice axis of 2D multi-slice data is `:z`; per-slice maps are `(nx, ny, nc, nz)`.
- Images are centered in the FOV by default, as scanner data are; `shifted_image_dims` lists axes stored
  in FFT order. Its meaning flipped on 2026-11-20: older scripts passing `(:x, :y)` now reconstruct a
  half-FOV-rolled image (NRMSE near √2 against a reference is the symptom).
- Without maps the coil axis is a batch axis of the image: task splitting may split over it, and the
  low-rank terms treat it as described in `regularizers.md`.

## Performance

- The first non-Cartesian `reconstruct` in a fresh session compiles for about 2 minutes; later calls
  take under a second. Use a persistent session.
- `PipeMenonDCF` is recomputed on every call (about 2 s for 256 × 465 samples); keep the
  density-compensated acquisition instead of recomputing it.
- A quick single-coil reference reconstruction: no maps,
  `IterativeReconstruction(L2Image(λ); algorithm = CGNR(), maxit = 20)`.
- Do not set BLAS threads yourself; with several workers per node set `OPENBLAS_NUM_THREADS=1`.
- `fft_planning = :measure` pays off for repeated reconstructions of one geometry.
- B0 maps (through a user-built Toeplitz operator) multiplied the time per iteration by 6 to 17.

## Things Ristretto lacks

Users have had to build these themselves: a ragged per-frame NFFT (different spoke counts per frame, no
non-Cartesian `PartitionedKSpace`), time chunking of real-time series with thousands of frames, a weighted
locally low-rank term as a custom `Regularization`, and models that bring their own solver (subspace,
spline, Kalman). Code that calls private names (`Ristretto._select_algorithm` and friends) to do so can
break without notice.
