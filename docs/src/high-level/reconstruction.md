# [Image Reconstruction](@id reconstruction)

`reconstruct(acq, method)` turns an [`AcquisitionInfo`](@ref) into an image. `method` defaults to
[`DirectReconstruction`](@ref), the adjoint ``\mathcal{A}^H y``; an [`IterativeReconstruction`](@ref)
solves ``\min_x \tfrac12\|\mathcal{A}x - y\|_2^2 + \sum_i \lambda_i R_i(x)`` with the
[regularizers](regularization.md) it is given and an [algorithm](algorithms.md) it picks or is
told. This page covers the call, its result and the run settings. Batch dimensions are split into
independent solves automatically ([Task Splitting](task_splitting.md)).
[Getting started](../tutorials/01_getting_started.md) and
[Algorithms and configuration](../tutorials/06_algorithms_and_configuration.md) show them in use.

## API Reference

```@docs
reconstruct
DirectReconstruction
IterativeReconstruction
ReconstructionConfig
```

## The result: `ReconImage`

```@setup recon
using Ristretto
using GeometricMedicalPhantoms: create_shepp_logan_phantom, MRISheppLoganIntensities
using Random
Random.seed!(0)
n, nc, nt = 64, 8, 8
phantom = create_shepp_logan_phantom(n, n, :axial; ti = MRISheppLoganIntensities(), eltype = ComplexF32)
smaps = coil_sensitivities((n, n), nc)
pattern = create_sampling_pattern(VariableDensitySampling(PolynomialDistribution(3), 3.0; center_fraction = 0.08), (n, n))
simulate(x, acq) = add_noise(simulate_acquisition(x, acq; inverse_crime_check = false, keep_sensitivity_maps = true); snr_db = 30)
acq = simulate(phantom, AcquisitionInfo(; image_size = (n, n), subsampling = pattern, sensitivity_maps = smaps))
using NamedDims
ksp_ms = NamedDimsArray{(:kx, :ky, :coil, :z)}(rand(ComplexF32, n, n, nc, 4))
maps_ms = NamedDimsArray{(:x, :y, :coil, :z)}(rand(ComplexF32, n, n, nc, 4))
acq_ms = AcquisitionInfo(ksp_ms; sensitivity_maps = maps_ms, header = (; fov = (220, 220), slice_thickness = 5))
```

`reconstruct` returns a [`ReconImage`](@ref): the image (a `NamedDimsArray` inside when the
k-space was named) with a copy of the acquisition's [`Header`](@ref). It behaves as the array it
holds, and keyword indexing returns a `ReconImage` whose geometry describes the part selected:

```@example recon
acq_cartesian = acq # hide
acq = acq_ms # hide
img = reconstruct(acq)                  # acq: named (:kx, :ky, :z) k-space with a header
Ristretto.header(img[z = 2]).offset    # moved by one slice spacing
Ristretto.header(img[x = 17:48]).fov   # the field of view of the crop
```

Tagging the image (`settag!(img, :reader, "A")`) never changes the acquisition. `Array(img)` is
a plain array. Arithmetic and broadcasting act on the image data and return it without the
header, as a `NamedDimsArray` or an `Array`; keyword indexing is what keeps the header. To carry
the header over to a computed image of the same shape, wrap the result again:

```@example recon
magnitude = ReconImage(abs.(img), Ristretto.header(img))
Ristretto.header(magnitude).fov == Ristretto.header(img).fov
```

```@docs
ReconImage
```

Regularizers, methods, scalings and the other option types print as the call that builds them,
with the keywords left at their defaults omitted:

```@example recon
IterativeReconstruction(L1Wavelet(0.5; dims = (:x, :y)), TotalVariation(0.1); maxit = 50)
```

## Configuration Control

There are two separate places a parameter can live, and which one it belongs to is decided by
one question: *does it mean anything without knowing the method?*

- **Method parameters** — `maxit`, `reltol`, `algorithm`, and everything else only a particular
  method can act on — go to that method's constructor. They are keyword-only there.
- **Run settings** — scaling, output, threading, task splitting — go to `ReconstructionConfig`,
  or straight to `reconstruct` as keywords.

Passing `maxit`, `reltol` or `algorithm` to `reconstruct` throws rather than being silently
ignored.

```@example recon
acq = acq_cartesian # hide
method = IterativeReconstruction(L1Wavelet(0.5); maxit = 50, reltol = 1e-5)   # method parameters
reconstruct(acq, method; scaling = KSpaceNoiseScaling(), verbosity = Silent())   # run settings as keywords
config = ReconstructionConfig(; scaling = KSpaceNoiseScaling())                   # or reusable
reconstruct(acq, method; config, verbosity = Verbose())                          # keywords override it
nothing # hide
```

### Important Configuration Options

#### Iteration Control

`maxit`, `reltol` and `algorithm` are method parameters; [Optimization Algorithms](algorithms.md#Iterations-and-Tolerance)
covers what they mean and how they interact with the algorithm's own settings.

#### Output

`verbosity` takes one of three modes: `Silent()` (the default), `ProgressBar()`, or
`Verbose(; freq, printfunc)`, a log line every `freq` iterations written through `printfunc`
(`println` by default; pass a function that collects the lines to capture them). It also accepts
the symbols `:verbose`, `:progress` and `:silent`; a `Bool` is an `ArgumentError`.

```@docs
Verbosity
Silent
ProgressBar
Verbose
```

#### Scaling

The k-space data are divided by a scale `s` before the solve and the image is multiplied by it
afterwards, so a regularization weight `λ` acts on data of a fixed intensity. For a positively
homogeneous penalty (every norm-based regularizer) dividing the data by `s` is the same problem as
multiplying `λ` by `s`, so each rule below is equally a rule for the effective `λ`. Every rule but
`SystemMatrixBasedScaling`, `FixedScaling` and `NoScaling` is proportional to the data, which is
what makes the result independent of the data's intensity: `reconstruct` of `c·y` is `c` times
`reconstruct` of `y`. The one exception is `KSpaceNoiseScaling` on integer k-space (raw ADC
samples) whose noise spans only a few units: it fits the rounding to integers there, which `c·y`
no longer shows, so its scale changes by slightly more or less than `c`.

| scaling | `s` | source | robust to a few hot voxels |
|---|---|---|---|
| [`QuantileScaling`](@ref) | 99th percentile of `\|𝒜ᴴy\|` | percentile normalization | yes, to about 1 % of the voxels |
| [`BartScaling`](@ref) | 90th percentile of `\|𝒜ᴴy\|`, or its maximum when the spread is large | BART `pics` (Uecker et al. 2015) | no when it selects the maximum |
| [`MaxScaling`](@ref) | maximum of `\|𝒜ᴴy\|` | fastMRI (Zbontar et al. 2018) | no |
| [`StdScaling`](@ref) | standard deviation of `𝒜ᴴy` | fastMRI baselines (Zbontar et al. 2018) | partly |
| [`NoiseLevelScaling`](@ref) | noise level of `𝒜ᴴy` (MAD of the finest Haar details) | Donoho and Johnstone 1994 | yes |
| [`KSpaceNoiseScaling`](@ref) (default) | noise level of outer k-space (MAD) times the white-noise gain of `𝒜ᴴ` | noise estimate from Donoho and Johnstone 1994; adjoint gain: Ristretto | yes |
| [`MeasurementBasedScaling`](@ref) | mean `\|y\|` | RegularizedLeastSquares.jl (Knopp and Grosser 2021) | yes |
| [`KSpaceNormScaling`](@ref) | `‖y‖₂ / 100` | BART `nlinv` (Uecker et al. 2008) | yes |
| [`SystemMatrixBasedScaling`](@ref) | `trace(𝒜ᴴ𝒜) / N` | RegularizedLeastSquares.jl (Knopp and Grosser 2021) | not data-dependent |
| [`FixedScaling`](@ref) | a given number | | |
| [`NoScaling`](@ref) | 1 | | |

The sources are listed under [References](#References) at the end of this page.

On the benchmark harness's synthetic cases, which span 1- and 8-coil 2D, radial, 3D and
multi-slice Cartesian, and Cartesian and radial cine, all simulated with one noise model, one `λ`
per penalty for all cases reaches this NRMSE above each case's own best `λ`:

| scaling | mean excess NRMSE | worst excess NRMSE | cost on a 128³ × 8 coil volume |
|---|---|---|---|
| `QuantileScaling` | 9.9 % | 45 % | 1.9 ms |
| `StdScaling` | 9.0 % | 54 % | 2.9 ms |
| `MaxScaling` | 11.5 % | 74 % | 2.1 ms |
| `BartScaling` | 12.0 % | 95 % | 5.4 ms |
| `NoiseLevelScaling` | 21 % | 166 % | 4.3 ms |
| `SystemMatrixBasedScaling` | 35 % | 202 % | 543 ms |
| `MeasurementBasedScaling` | 490 % | 6500 % | 2.7 ms |
| `KSpaceNormScaling` | 630 % | 7200 % | 2.2 ms |

`QuantileScaling`, `StdScaling`, `MaxScaling` and `BartScaling` are close on these cases. Of
them, `QuantileScaling` keeps that accuracy while a single hot voxel moves `MaxScaling`, and
`BartScaling` whenever it selects the maximum, by the voxel's own factor. The rules that read only
the k-space or only the operator do not see the gain between k-space and image, which differs
between a Cartesian and a radial encoding by six orders of magnitude (`‖𝒜‖² ≈ 1` against
`≈ 2·10⁶`).

[`KSpaceNoiseScaling`](@ref), the default, makes `λ` a multiple of the noise standard deviation of
`𝒜ᴴy`, so one `λ` suits acquisitions whose signal-to-noise ratio differs. It costs one application
of `𝒜ᴴ` and a median, under 1 % of a regularized solve. It reads the noise from the outer k-space,
so simulated data without noise give it nothing to measure: it then warns and uses
`QuantileScaling(0.99)`. On such data, choose `QuantileScaling()` explicitly.

```@docs
QuantileScaling
BartScaling
MaxScaling
StdScaling
NoiseLevelScaling
KSpaceNoiseScaling
MeasurementBasedScaling
KSpaceNormScaling
SystemMatrixBasedScaling
FixedScaling
NoScaling
```

Choose one with `reconstruct(acq, method; scaling = BartScaling())`, or in a `ReconstructionConfig`.

A rule of your own is a subtype of `Ristretto.Scaling` with one method of `Ristretto.get_scale`:

```julia
struct MedianScaling <: Ristretto.Scaling end
Ristretto.get_scale(::MedianScaling, acq, x₀, 𝒜) = median(abs, unname(x₀))

reconstruct(acq, method; scaling = MedianScaling())
```

```@docs
Ristretto.Scaling
Ristretto.get_scale
```
`disable_inverse_scale_output = true` returns the image in the scaled units instead of the data's.
A direct method (`DirectReconstruction`, GRAPPA, SPIRiT, the partial-Fourier methods) solves no
scaled problem, so its image is always in the units of the data.

## Several Terms and Components

Regularizers are listed one after another in `IterativeReconstruction`, and their sum is
minimized; [Regularization](regularization.md#Combining-Multiple-Regularizers) says which solver a
combination gets. Additive models (a low-rank background plus a sparse foreground) pass
`Component`s instead; see [Image Decomposition](image_decomposition.md).

## Initial Guess

`x₀` starts the solver from a given image, in the data's units: a direct reconstruction, or the
result of a neighboring λ in a parameter sweep. It must have the size of the variable, and only an
iterative reconstruction accepts one: a direct method throws an `ArgumentError`.

```@example recon
x_l1 = reconstruct(acq, IterativeReconstruction(L1Wavelet(0.5)))
x = reconstruct(acq, IterativeReconstruction(L1Wavelet(0.3)); x₀ = x_l1)
nothing # hide
```

## Advanced Method Options

### Operator Norm and Step Size

The encoding operator is not rescaled. For the proximal algorithms Ristretto estimates
$\|\mathcal{A}\|$ and passes the step-size hint $L_f = \|\mathcal{A}\|^2$ to the algorithm; a
constant set on the algorithm itself (`algorithm = FISTA(; Lf)`) is used instead, and the
estimate is then skipped. See [Operator norm, step size and λ](@ref).

### Normal Operator Optimization

For least-squares problems the gradient of the data term can be evaluated through the normal
operator $\mathcal{A}^*\mathcal{A}$ in a single pass, whenever that product has an
implementation cheaper than applying $\mathcal{A}$ and then $\mathcal{A}^*$ — which it does for
the FFT- and NFFT-based encoding operators this package builds. Nothing has to be requested:
the model always carries the plain least-squares term, and the substitution is decided when the
problem is handed to a solver, against the full set of variables the problem turns out to have.

## References

Scaling rules:
- Uecker, M., Ong, F., Tamir, J. I., Bahri, D., Virtue, P., Cheng, J. Y., Zhang, T., & Lustig, M. (2015). *Berkeley Advanced Reconstruction Toolbox.* Proc. Intl. Soc. Mag. Reson. Med. 23, 2486. <https://doi.org/10.5281/zenodo.10277939> — the `pics` rule of [`BartScaling`](@ref).
- Uecker, M., Hohage, T., Block, K. T., & Frahm, J. (2008). *Image reconstruction by regularized nonlinear inversion — joint estimation of coil sensitivities and image content.* Magnetic Resonance in Medicine, 60(3), 674-682. <https://doi.org/10.1002/mrm.21691> — the `nlinv` rule of [`KSpaceNormScaling`](@ref).
- Zbontar, J., Knoll, F., Sriram, A., et al. (2018). *fastMRI: An open dataset and benchmarks for accelerated MRI.* arXiv:1811.08839. <https://doi.org/10.48550/arXiv.1811.08839> — [`MaxScaling`](@ref), [`StdScaling`](@ref).
- Donoho, D. L., & Johnstone, I. M. (1994). *Ideal spatial adaptation by wavelet shrinkage.* Biometrika, 81(3), 425-455. <https://doi.org/10.1093/biomet/81.3.425> — the median-absolute-deviation noise estimate of [`NoiseLevelScaling`](@ref), which [`KSpaceNoiseScaling`](@ref) applies to outer k-space; the white-noise gain of `𝒜ᴴ` that it multiplies the estimate by is Ristretto's own.
- Knopp, T., & Grosser, M. (2021). *MRIReco.jl: An MRI reconstruction framework written in Julia.* Magnetic Resonance in Medicine, 86(3), 1633-1646. <https://doi.org/10.1002/mrm.28792> — the framework whose RegularizedLeastSquares.jl solvers define the normalizations behind [`MeasurementBasedScaling`](@ref) and [`SystemMatrixBasedScaling`](@ref).
- Hutchinson, M. F. (1989). *A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines.* Communications in Statistics — Simulation and Computation, 18(3), 1059-1076. <https://doi.org/10.1080/03610918908812806> — the trace estimate of [`SystemMatrixBasedScaling`](@ref).
