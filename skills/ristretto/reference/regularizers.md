# Regularizers

Documentation: `docs/src/high-level/regularization.md` (one section per term, the λ table under
"Starting Values for λ" at line 700, and the "Choosing a Regularizer" table after it); tutorials
`docs/literate/05_regularization.jl`, `07_dynamic_and_decomposition.jl` and
`11_advanced_reconstruction.jl`. Source: `src/regularization/*_reg.jl`.

## Signatures

Not every term takes λ as its first positional argument.

| Term | Constructor | Notes |
|---|---|---|
| ℓ₂ | `L2Image(λ)`, alias `Tikhonov` | Smooth, so it is handled together with the data term; with an array λ it still runs through CG/CGNR, which support a per-element λ. |
| ℓ₁ | `L1Image(λ)` | λ is a scalar or an array of the image's size. |
| ℓ₀ | `L0Image(; threshold \| count)` | Exactly one of the two. |
| wavelet ℓ₁ | `L1Wavelet(λ; wavelet = WT.db2, levels = 2, dims = nothing, padding = :free)` | λ may be an array of the size of the wavelet coefficients. A side that is not a multiple of `2^levels` is padded: `:free` solves for the margin as an extra variable and keeps FISTA/POGM; `:zero` needs ADMM. |
| wavelet ℓ₀ | `L0Wavelet(; threshold \| count, wavelet = WT.db2, levels = 2, dims = nothing)` | |
| multiscale transform ℓ₁ | `L1MSTransform(λ, transform; dims = nothing)` | Any AbstractMultiscaleTransforms transform; load its package (Contourlets: `NSCT`, `CT`, `TICT`, `STICT`; Surfacelets: `NSSurfacelet`, `Surfacelet`; Shearlets: `BandlimitedShearlets`, `CompactShearlets`, `NSSTShearlets`). `dims = nothing` takes the transform's own 2 or 3 (`Ristretto.transform_ndims`), else the acquisition's. Scalar λ. Start λ ≈ `0.03` for `NSCT` and 2D `BandlimitedShearlets`, `0.05` for `CT`, `0.003` for `NSSurfacelet` (a seventh to a third of the `L1Wavelet` λ in 2D, a thirtieth for the surfacelets). The contourlet transforms and `NSSTShearlets` are not tight frames, so the solver uses their synthesis as the adjoint and does not solve `λ‖𝒯x‖₁` exactly: harmless for `NSCT`, costly for `CT`; prefer `NSCT` or a tight frame. |
| named multiscale ℓ₁ | `L1Contourlets(λ; scales = 3, direction_levels = nothing, dims = nothing)`, `L1Shearlets(λ; system = :bandlimited, scales = nothing, direction_levels = nothing, dims = nothing)`, `L1Surfacelets(λ; scales = 3, direction_levels = nothing, dims = nothing)` | `L1MSTransform` with `NSCT`, `BandlimitedShearlets` (`system = :nsst`: `NSSTShearlets`, 2D, not tight; `scales` only for `:bandlimited`, `direction_levels` only for `:nsst`) and `NSSurfacelet`. The constructor throws until `using Contourlets` / `Shearlets` / `Surfacelets`. Same λ as the `L1MSTransform` row. |
| TV | `TotalVariation(λ; dims = nothing)` | Isotropic; scalar λ. |
| anisotropic TV | `AnisotropicTotalVariation(λ; dims = nothing)` | |
| second-order TV | `SecondOrderTotalVariation(λ; dims = nothing)` | |
| TGV | `TotalGeneralizedVariation(λ; ratio = 2.0, dims = nothing)` | Adds an auxiliary variable; solve with ADMM. |
| Huber | `EdgePreservingRoughness(λ; δ = 0.01, dims = nothing)` | Smooth, so LBFGS is selected when it stands alone. |
| temporal | `TemporalTotalVariation(λ; time_dim = nothing)`, `L1TemporalFourier(λ; time_dim = nothing)` | λ may be an array (the size of δₜx for TTV, of the image for the Fourier term). |
| global low rank | `LowRank(λ; row_dims = nothing, column_dim = nothing)` (nuclear-norm penalty), `LowRank(; max_rank, row_dims = nothing, column_dim = nothing)` (rank constraint) | Rows: `row_dims` (default: the spatial dimensions), columns: `column_dim`; one Casorati matrix per index of every other dimension. |
| LLR | `LocallyLowRank(λ; block_size, row_dims = nothing, column_dim = nothing, coil_dim = :coil, shift = :none, rng)`, alias `LLR` | Scalar λ. |
| multi-scale LR | `MultiScaleLowRank(λ; block_sizes, row_dims = nothing, column_dim = nothing, coil_dim = :coil, weights = nothing, shift = :none, rng)` | λ is a scalar or one value per scale. |
| k-space SLR | `StructuredLowRank(λ; window, …)` or `StructuredLowRank(; max_rank, window, structure = :c, weights = nothing, batch_dims = nothing, kspace_center = nothing)` | Use with `signal_model = KSpaceToImage()`; `:s` and `:g` are about 2.7 times slower than `:c`. |
| joint sparsity | `JointSparsity(λ; group_dim)` | ℓ₂,₁ over `group_dim`. |
| prior image | `ReferencePrior(λ, reference)` | λ may be an array of the image's size. |
| constraints | `NonNegative(; complex_handling = :error)`, `BoxConstraint(lower, upper; complex_handling = :error)` | |
| plug-and-play | `PlugAndPlay(denoiser; complex_handling, strength = 1, dims = nothing)` (`complex_handling` ∈ `:magnitude`/`:split`/`:native`, required) | Called as `denoiser(img, σ)` once per slice of the `dims` spatial dimensions (the `dims` protocol below); no denoiser is bundled. |

`time_dim = nothing` (and `column_dim = nothing` of the low-rank terms) finds the dimension named
`:time`, which only works for named data; for a plain array pass an integer. `WT` and `wavelet` are reexported, so
`L1Wavelet(λ; wavelet = WT.db4)` works after `using Ristretto` alone; the multiscale transforms are
not, so `L1MSTransform` needs `using Contourlets` (or Surfacelets, Shearlets) too, and so do
`L1Contourlets`, `L1Shearlets` and `L1Surfacelets`, whose constructors throw until their package is loaded. Every option type prints as the
constructor call that rebuilds it, e.g. `repr(L1Wavelet(0.01; dims = 3))`.

## The `dims` keyword of the spatial terms

`L1Wavelet`, `L0Wavelet`, `TotalVariation`, `AnisotropicTotalVariation`, `SecondOrderTotalVariation`,
`EdgePreservingRoughness` and `TotalGeneralizedVariation` act on the leading dimensions of the image and
repeat over the rest. `dims` says how many leading dimensions (docs: "Spatial dimensions: the `dims`
keyword", `regularization.md:78`):

- `nothing` (the default) means the spatial dimensions the acquisition encodes: 2 for a 2D acquisition,
  multi-slice included, and 3 for an `is3D` acquisition. `reconstruct` fills this in before anything
  else (`default_spatial_dims`).
- `2` or `3` means the first two or three dimensions.
- A tuple of two or three names or indices must list the image's leading dimensions in order.
  `dims = (:x, :y)` on a volume regularizes slice by slice; `dims = (:x, :y, :z)` on a 2D multi-slice
  acquisition applies a 3D term across the slices, which couples them and so stops task splitting over
  them.

Outside `reconstruct` (`get_operator`, `build_model`, `calculate` on an array) there is no acquisition to
read the default from. `nothing` then works only for a 2-D array or for a named image without a `:z`
dimension; anything else throws an `ArgumentError` asking for `dims = 2` or `dims = 3`.

A third-party spatial regularizer joins the same protocol through three public functions:
`Ristretto.check_spatial_dims(dims, name)` validates the keyword in the constructor,
`Ristretto.default_spatial_dims(reg, n)` returns a copy with `dims = nothing` replaced by `n`, and
`Ristretto.resolve_spatial_dims(dims, image_dims, name)` returns the number of leading dimensions inside
`get_operator`, `get_affected_dims` and `bind_dimensions`. The docstring of `default_spatial_dims`
(`src/regularization/regularization.jl`) has a complete example.

## Array λ

`L1Image`, `L2Image`, `L1TemporalFourier` and `ReferencePrior` accept an array λ of the size of the whole
image, `TemporalTotalVariation` one of the size of its temporal differences δₜx, and `L1Wavelet` one of
the size of all the wavelet coefficients (`size(get_operator(reg, x), 1)`). Such a term reports every
image dimension as coupled, so the reconstruction is not split into tasks, and a λ of the wrong size
throws an `ArgumentError` naming the term.

## λ scale

The problem solved is `½‖𝒜x − y‖² + Σ R(x)`, with 𝒜 at its natural norm. The data are first divided by
the default `KSpaceNoiseScaling()` factor (the noise standard deviation of the zero-filled image,
measured in the outer k-space), so λ is a multiple of the noise level and independent of the data's
units and signal-to-noise ratio. Noise-free simulated data have no noise to measure: the default then
warns and falls back to `QuantileScaling(0.99)`; pass `scaling = QuantileScaling()` explicitly there,
and expect λ about a hundredth of the values below. Start values from the table: `L2Image` 0.1
(quadratic, so independent of the scaling), `L1Image` 0.1, `L1Wavelet` 0.2, `TotalVariation` and
`AnisotropicTotalVariation` 0.3 in 2D (about 0.02 in 3D), `SecondOrderTotalVariation` 0.15,
`TotalGeneralizedVariation` and `EdgePreservingRoughness` 0.2, `L1TemporalFourier` 0.03,
`TemporalTotalVariation` 0.2, `LowRank` 10, `LocallyLowRank` 1 (block 8), `MultiScaleLowRank` 1.2
(blocks `(4, 8, 16)`), `StructuredLowRank` 2.5, `L0Wavelet` threshold 5 and `L0Image` threshold 70
(narrow optimum; the threshold is quadratic in the scaling), `JointSparsity` 0.9, `ReferencePrior` 0.5.
Sweep in factors of 2 to 3. Under task splitting λ is rescaled per slice (`scale_regularization`), so the
same λ means the same thing whether or not the reconstruction is split.

## Low-rank details

- `row_dims` must be the leading dimensions of the image the term sees, followed by `column_dim`.
  In `reconstruct` the other dimensions are split into tasks first, so `(:x, :y, :echo, :time)` works
  with the default `row_dims`; list `:echo` in `row_dims` for one joint matrix across echoes (it must
  then come before `:time`).
- `block_size` of `LocallyLowRank` is an Integer or a tuple over the row dimensions. An
  Integer is expanded to every row dimension except the coil axis named by `coil_dim`
  (default `:coil`, ignored when there is none). The coil axis of a maps-less image is one full-extent
  block, so all coils are stacked into one Casorati matrix; `block_size = (b, b, 1)` keeps the coils
  separate instead. A singleton axis with any other name (`:slice`, `:contrast`) is expanded like a
  spatial axis, so `block_size = 8` on `(n, n, 1, nt)` becomes `(8, 8, 8)` and fails; give a tuple such
  as `(8, 8, 1)` or point `coil_dim` at that axis.
- With a shifted grid the blocks must divide the spatial size. `shift = :random` changes the objective
  at every proximal evaluation, so use it only with ISTA, FISTA or ADMM. `IterativeReconstruction` refuses
  POGM with it, the default algorithm tuple included, so pass `algorithm` explicitly.
- The cost is one SVD of a `(∏ block_size) × n_frames` matrix per block and iteration.
- The LLR prox forms Gram matrices in the working precision (Float32), which puts it about 6e-5 away
  from an exact singular value thresholding (measured in a research project, not checked in the
  package's tests).

## Coupling and task splitting

Element-wise terms with a scalar λ couple nothing. Spatial terms couple the dimensions `dims` resolves
to (`:x`, `:y` for a 2D acquisition, so every batch dimension is split). Temporal terms couple
`:time`. The low-rank terms couple their `row_dims` (by default the spatial dimensions, plus a coil axis
before `column_dim` for the block-wise ones) and `column_dim`. `L0Image(; count)`
couples everything, and so do `L1Image`, `L2Image`, `L1Wavelet`, `L1TemporalFourier`,
`TemporalTotalVariation` and `ReferencePrior` when λ is an array. See `docs/src/high-level/task_splitting.md`.

## Not available

Learned unrolled networks, a weighted LLR, weighted temporal TV with device-safe weights, and
deterministic averaging over shifted LLR grids are not part of the package (a research project built
its own versions; see `gotchas.md`). For custom terms, see `low-level.md`.
