# Low-level interface

Documentation: `docs/src/low-level/operators.md`, `abstract_operators.md`, `proximal_operators.md` and
`custom_reconstruction.md`; tutorial `docs/literate/12_low_level_interface.jl` is the worked reference. The
forks' own docs are at hakkelt.github.io/{StructuredOptimization,AbstractOperators,ProximalOperators,ProximalAlgorithms}.jl/dev.

## Imports

The package reexports none of its dependencies as a whole, so load the vendored copies through it:

```julia
using Ristretto
using Ristretto: get_encoding_operator, get_fourier_operator, get_sensitivity_map_operator,
    get_subsampling_operator, materialize, get_operator, get_affected_dims, calculate, Regularization
using Ristretto.AbstractOperators, Ristretto.StructuredOptimization, Ristretto.ProximalOperators
using Ristretto.WaveletOperators: WaveletOp, WT, wavelet
```

`build_model` is exported. `AbstractOperators` and `ProximalOperators` both export `Sum`, so import it
explicitly (`using Ristretto.AbstractOperators: Sum`).

## Operators

- `get_encoding_operator(acq; threaded = true)`; a non-Cartesian acquisition also
  takes `reltol` (default `Ristretto.DEFAULT_NFFT_RELTOL = 1e-3`). All FFTs are FFTL's, planned in milliseconds. There are also
  `get_encoding_operator(ksp; is3D, sensitivity_maps, image_size, subsampling, …)` (`is3D` a required keyword; likewise
  `get_fourier_operator(ksp; is3D)` and `get_sensitivity_map_operator(smaps; is3D)`) and a `NamedDimsArray`
  method.
- The factors are `𝒮 = get_sensitivity_map_operator(acq)` (Cartesian or non-Cartesian; it spans the frames
  and other dimensions the maps do not cover), `ℱ = get_fourier_operator(acq)` and
  `𝒫 = get_subsampling_operator(acq)` (Cartesian only), with `𝒫 * ℱ * 𝒮 ≈ 𝒜`; for Cartesian data the
  encoding operator may be a fused operator. A per-frame trajectory gets one NFFT per frame.
- Named data give `NamedDimsOp`s. `Ristretto.build_encoding_operator(acq, method; threaded)` is
  what `reconstruct` uses; it includes the signal model.
- `reshape(op, …)` returns a `Reshape`. With a DCF the adjoint is not the true adjoint, so a dot test fails.

## Building and solving by hand

```julia
𝒜 = get_encoding_operator(acq); y = acq.kspace_data
terms, x, aux = build_model(𝒜, y, (L1Wavelet(2f-3; dims = 2),); threaded = true)   # what reconstruct builds
solve(terms, FISTA(maxit = 60)); x̂ = ~x
v = Variable(copy(𝒜' * y))                                  # or Variable(ComplexF32, nx, ny): splat the dims
x̂, it = @minimize ls(𝒜 * v - y) + λ * norm(𝒲 * v, 1) with FISTA(maxit = 60, verbose = false)
```

`build_model(𝒜, y, reg_or_regs; threaded = true, x₀ = nothing, fidelity = L2Loss())`
(`src/reconstruction/build_model.jl`) always returns `(terms, x, auxiliaries)`: the data term first, the
image variable (read the solution from `~x`), and the extra variables a term such as
`TotalGeneralizedVariation` introduces (usually empty). Spatial terms need `dims` here unless the image is
2-D or named without `:z`, because there is no acquisition to take the default from.

Syntax: `ls(ex)`, `norm(ex, 1)`, `norm(ex, 2)`, `norm(ex, 2, 1)`, `norm(ex, *)`, `problem(...)` and
`solve(p, alg)`. Several `Variable`s give an L+S-style split (`(â, b̂), it = @minimize … with FISTA(...)`).
`reconstruct` additionally handles scaling, `Lf = n‖𝒜‖²`, algorithm selection, task splitting and output
naming; when you bypass it you own all of that.

## Custom regularizer (the interface is `public`, not exported)

`struct Foo{T} <: Ristretto.Regularization; λ::T; end` plus the following (`AGENTS.md` "Adding a
regularizer", `docs/src/high-level/regularization.md` "Writing a Regularizer",
`src/regularization/regularization.jl`):

- `Ristretto.get_operator(::Foo, x::AbstractArray; threaded)`, wrapped in a `NamedDimsOp` for named `x`;
- `Ristretto.materialize(reg::Foo, x::Variable; threaded)` returning a `StructuredOptimization.Term`;
- `Ristretto.get_affected_dims(::Foo, image_dims)`, the dimensions the term couples (`()` for an
  element-wise term), which drives task splitting;
- `Ristretto.scale_regularization(reg::Foo, factor)` if the term is homogeneous (λ becomes
  `λ·factor^((2−p)/k)`);
- `Ristretto.bind_dimensions(reg::Foo, image_dims)` if it has a `time_dim` or `dim` parameter;
- `Ristretto.materialize_with_auxiliaries` only if it introduces extra variables;
- for a spatial term with a `dims` keyword, `Ristretto.check_spatial_dims` in the constructor,
  `Ristretto.default_spatial_dims(reg, n)`, and `Ristretto.resolve_spatial_dims` wherever the number of
  dimensions is needed (see `regularizers.md`).

A materialized term is entered by one thread at a time but may thread internally.
`Ristretto.calculate(reg, x)` evaluates the term. New algorithms need no registration: any ProximalAlgorithms
`IterativeAlgorithm` works.

## Custom signal model and scaling

A signal model relates the optimization variable to the returned image. A new one subtypes the public
abstract `Ristretto.SignalModel` and implements (docstring in
`src/reconstruction/methods/coil_combination.jl`):

- `Ristretto.model_encoding_operator(::M, acq; threaded)`, the operator from the variable to
  the measured k-space;
- `Ristretto.apply_signal_model(::M, x̂, acq; threaded)`, the image a solved variable stands for;
- `Ristretto.variable_size(::M, acq)`, the size of the variable;
- `Ristretto.output_dims(::M, acq)`, the dimensions of the returned image;
- `Ristretto.get_affected_dims(::M, image_dims)`, the dimensions the model mixes.

Regularizers act on the variable, not on the image. A custom scaling rule subtypes `Ristretto.Scaling` and
implements one method, `Ristretto.get_scale(::MyScaling, acq, x₀, 𝒜)`, returning a positive factor; the
data are divided by it and the image multiplied by it (`src/scaling.jl`).
Terms holding quantities in image units (`ReferencePrior`'s reference, `BoxConstraint`'s bounds,
`EdgePreservingRoughness`'s `δ`) are divided by the same factor before the solve.

## Custom preprocessing methods

Each preprocessing step dispatches on a public supertype. A new method subtypes it and adds one method
to an exported function, with the method object first:

| supertype | implement | return |
|---|---|---|
| `Ristretto.DensityCompensation` | `density_compensation(m, trajectory, image_size; array_type)` | host weights, `size(trajectory)[2:end]`, `eltype(trajectory)` |
| `Ristretto.CoilCompression` | `coil_compression_matrix(m, data, n_virtual, coil_dim)` | `(n_virtual, n_coils)` matrix, or `(n_virtual, n_coils, n_readout)` per readout position |
| `Ristretto.SensitivityEstimation` | `estimate_sensitivities(m, kspace, coil_dim, is3D)` | maps of `kspace`'s size and eltype, in FFT order; `kspace` is one unnamed, centered host slab |
| `Ristretto.GradientDelay` | `estimate_gradient_delays(m, traj, ksp, image_width)` | `(dx, dy, dxy)` in cycles per pixel |

The user-facing forms (`density_compensation(acq; method = m)` and the rest) then accept the new method.

## Custom reconstruction methods

A new method subtypes `Ristretto.IterativeMethod` or `Ristretto.DirectMethod` and implements
`Ristretto.lower(m, acq)` (or `Ristretto.lower(m)`), returning one of the package's own methods
(`IterativeReconstruction`, `DirectReconstruction`, `GRAPPA`, `SPIRiT`, `Homodyne`, `POCS`,
`PhaseConstrained`); `reconstruct` runs only those and throws an `ArgumentError` for anything else.
`Ristretto.check_applicable(m, acq)` may be overridden to reject acquisitions; `reconstruct` calls it
before lowering, and again on the lowered method.
