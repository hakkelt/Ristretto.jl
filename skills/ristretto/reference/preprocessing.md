# Preprocessing

Documentation: `docs/src/high-level/preprocessing.md`. Source: `src/preprocessing/*.jl`. On a GPU every
estimator below except prewhitening and map normalization runs on a host copy and moves its result back.

A typical order is: prewhiten, compress coils, then (non-Cartesian only) correct gradient delays and
compute a DCF, and finally estimate sensitivities.

## Noise prewhitening

```julia
Ψ   = estimate_noise_covariance(noise; coil_dim = nothing)   # Nc × Nc; coil dim :coil, else 2 (2-D array), 3 (3-D), 4 (≥ 4-D)
acq = prewhiten(acq, Ψ)                                       # also whitens attached maps; applies L⁻¹ with Ψ = LLᴴ
acq = prewhiten(acq)                                         # Ψ from the acquisition's :noise extra profiles
```

Every coil transform (`prewhiten`, `compress_coils`, `Adapt.adapt`) also transforms `extra_profiles(acq)`;
the whitened noise stays attached. `GeometricCompression` throws for a group not on the k-space readout
(other sample count, center sample or dwell time, e.g. a longer noise scan): use `SVDCompression` or drop it
with `AcquisitionInfo(acq; extra_profiles = filter(...))`.

`prewhiten(data::AbstractArray, Ψ; coil_dim)` works on a bare array too.

## Shifting the field of view

```julia
acq = shift_fov(acq, (0, 20))                           # voxels, one entry per spatial axis; + moves content to higher indices
acq = shift_fov(acq, (0.5FOV, -2.5))                    # f * FOV = f·N voxels, not rounded (odd N: Fourier interpolation)
acq = shift_fov(acq, Δ; update_offset = true)           # also move header offset so anatomy keeps patient coordinates
x0  = shift_fov(x0, (0, 20))                            # bare image-shaped array (leading axes), always circular
```

A phase ramp on the k-space samples; the encoding operator, trajectory, DCF and sampling pattern are
unchanged. Circular on a Cartesian grid; a true translation (no wrap) for off-grid non-Cartesian samples.
Maps are translated (circshift / Fourier interpolation — estimate maps after shifting rather than shifting
masked ESPIRiT maps), non-`:noise` extra profiles are ramped. Header offset unchanged by default; raw-data
header positions are never applied automatically.

## Coil compression

```julia
acq_cc = compress_coils(acq, n_virtual; method = SVDCompression())                        # the acquisition only
C      = coil_compression_matrix(acq, n_virtual; method = SVDCompression())
acq_cc = compress_coils(acq, C)                                                          # apply a given matrix
ksp_cc = compress_coils(ksp, C; coil_dim = nothing, image_space = false)                  # bare array
```

- `SVDCompression()` gives a `(n_virtual, Nc)` matrix. `GeometricCompression()` computes one SVD per readout
  position, aligned along x, and gives a `(n_virtual, Nc, Nx)` matrix, `Nx` the encoded readout
  (`image_size[1]`). A readout stored as one contiguous range of the encoded one (an asymmetric echo)
  gets matrices for every encoded position, fitted with the positions outside the range zero, and
  `compress_coils` returns k-space cut back to the stored range. Any other first-axis subsampling throws;
  use `SVDCompression` there.
- Attached maps are compressed with the same matrix.
- `coil_compression_matrix` and `compress_coils` also accept bare arrays. A per-readout (3-D) matrix acts
  differently on k-space and on image-space data, so for an unnamed array pass `image_space = false`
  (k-space) or `image_space = true` (sensitivity maps); without it the call throws an `ArgumentError`.
  Applying a matrix to several acquisitions (a calibration scan and the main scan, say) is the usual reason
  to compute it separately.

## Sensitivity maps

```julia
acq  = estimate_sensitivities(acq; method = SelfCalibrating(; calib_size = 24))        # Cartesian
acq  = estimate_sensitivities(acq; method = ESPIRiT(; calib_size = 24, kernel_size = 6,
           eigenvalue_threshold = 0.8, subspace_threshold = 0.05))     # the defaults; 0 keeps every pixel
acq  = estimate_sensitivities(acq_nc; method = AdaptiveCombine(; kernel_size = 5),
           dcf = :auto, average_dims = (:time,), threaded = true)    # non-Cartesian
maps = estimate_sensitivities(kspace; method, is3D = false, coil_dim = nothing, image_size = nothing)
acq  = estimate_sensitivities(acq; calibration = :extra_profiles)   # maps from :calibration extra profiles (Cartesian)
acq  = normalize_sensitivity_maps(acq; threshold = 1e-4)
```

- An acquisition carrying `:calibration` extra profiles throws unless `calibration = :kspace` or
  `calibration = :extra_profiles` is passed. GRAPPA, SPIRiT and `spirit_kernel` follow the same rule
  (`solvers-and-config.md`).
- It returns a new acquisition with maps of size `acq.image_size` (subsampled k-space is put on the
  full grid first).
- Batch axes named in `average_dims` (default `(:time,)`) are averaged first, each sample over the batches that
  acquired it; every other one gets its own maps. Cartesian maps can differ between slices (`:z`) only, so a
  `:contrast`, `:set` or `:repetition` axis throws until `average_dims` names it; do not average contrasts of
  opposite sign. Non-Cartesian `average_dims = ()` gives maps per frame. A bare array gets maps for every slab.
- Non-Cartesian estimation grids with a density-compensated adjoint (`dcf` defaults to `acq.dcf`, or to
  `:auto`, which lets NFFTOperators estimate one, when the acquisition has none); `dcf = nothing` is
  rejected.
- Maps are centered, like the images, also from the bare-array method.

## Density compensation (non-Cartesian only)

```julia
acq = density_compensation(acq; method = PipeMenonDCF(; maxit = 20, edge_correction = true, edge_samples = 3))
acq = density_compensation(acq; method = VoronoiDCF(; bounds = nothing, edge_correction = true, edge_samples = 3))  # 2D only
w   = correct_dcf_edges(dcf; edge_samples = 3, fit_samples = 8)
```

- A per-frame trajectory gets weights per frame. A Cartesian acquisition throws.
- A DCF makes the encoding adjoint a gridding operator rather than the true adjoint. That is fine for a
  direct reconstruction and for sensitivity estimation; for CG and for operator-norm-based solves consider
  `AcquisitionInfo(acq; dcf = nothing)`.
- `PipeMenonDCF` is recomputed on every call (about 2 s for 256 × 465 samples), so keep the result.

## Gradient delays (radial)

```julia
S   = estimate_gradient_delays(acq; method = RING())      # (dx = Sxx, dy = Syy, dxy = Sxy), trajectory units
acq = correct_gradient_delays(acq; method = RING())       # moves each node from k to k + S n
```

- The model is `k_actual = k_nominal + S n`, with `n` the unit spoke direction (Peters 2003, Moussavi 2014,
  Rosenzweig 2019). `correct_gradient_delays` always applies the **full** `S n`, including its sideways
  part, as `bart traj -q … -O` does.
- `RING(; fov = 1.2, region = 5.0, upsampling = 100, pairs = 1, init = :auto, phase = false)` intersects
  near-orthogonal spokes and refines all delays jointly by Gauss–Newton. `init = :auto` starts from
  `OpposingSpokes` on full-circle data and from a coarse grid otherwise (the explicit choices are
  `:intersections`, `:opposing` and `:grid`). `phase = true` also fits the per-spoke B0 eddy-current phase;
  it is off by default and helps single-coil data. RING works for any spoke ordering, including 180°
  linear.
- `OpposingSpokes(; fov = 1.2, max_delay = 8.0, tolerance = 5.0)` (Block and Uecker) needs full-circle
  coverage (golden angle over 360°) and neglects the sideways shift of anisotropic delays, which biases
  off-center objects.
- Spokes must be straight with uniform sample spacing. Only the first two coordinates are used, coils and
  other axes are pooled, and a per-frame trajectory is pooled over its frames.
- After correction, clamp the nodes into [-0.5, 0.5) (and zero those samples) before building operators.
