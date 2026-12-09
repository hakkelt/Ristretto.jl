# Regularization

The reference for every regularization term: its docstring, when to use it, and the constraints
it puts on the solver. The objective the terms enter is stated in
[Theoretical Background](../theory.md). The tutorials show the terms at work:
[Regularization](../tutorials/05_regularization.md) runs each spatial term on one test problem,
[Dynamic imaging](../tutorials/07_dynamic_and_decomposition.md) the temporal and low-rank ones, and
[Advanced reconstruction](../tutorials/11_advanced_reconstruction.md) the structured low-rank
k-space terms.

```@setup reg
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
acq_reference = acq
# a dynamic series: the phantom with one ellipse's intensity varying over the frames
series = cat((phantom .* (1 .+ 0.3f0 .* Float32(sin(2π * t / nt)) .* (abs.(phantom) .> 0.9f0)) for t in 1:nt)...; dims = 3)
acq_dynamic = simulate(series, AcquisitionInfo(; image_size = (n, n),
    subsampling = [(:, circshift(pattern[2], 2t)) for t in 1:nt], sensitivity_maps = smaps))
echoes = cat((phantom .* w for w in (1.0f0, 0.7f0, 0.45f0))...; dims = 3)
acq_multiecho = simulate(echoes, AcquisitionInfo(; image_size = (n, n), subsampling = pattern, sensitivity_maps = smaps))
acq_calibrationless = AcquisitionInfo(simulate(phantom, AcquisitionInfo(; image_size = (n, n),
    subsampling = create_sampling_pattern(UniformRandomSampling(2.0; center_fraction = 0.0), (n, n)), sensitivity_maps = smaps));
    sensitivity_maps = nothing)
```

## Available Regularization Methods

### Image Domain Regularization

#### ℓ₂ Image Domain (Tikhonov) Regularization

The simplest form of regularization, penalizing large pixel values. `L2Image` is the canonical name;
`Tikhonov` is an exported alias for the same type.

```@docs
L2Image
Tikhonov
```

**When to use:**
- Noise reduction without strong assumptions about image structure
- As a baseline for comparison with other methods, especially for parallel imaging
- Fast and simple regularization (it is computationally cheap and can be optimized with Conjugate Gradient)

#### L1 Regularization

Promotes sparse images (many pixels close to zero):

```@docs
L1Image
```

**When to use:**
- Images that are naturally sparse (e.g., angiography) and you want to suppress small values

### Wavelet Domain Regularization

#### Wavelet Sparsity

Promotes sparsity in the wavelet domain:

```@docs
L1Wavelet
```

**When to use:**
- Natural images with structure at multiple scales
- Most MRI applications (anatomy has multi-scale features)
- Standard compressed sensing reconstruction

**Image sizes:** every spatial side has to be a multiple of `2^levels`, so another size is padded
to the next multiple. With the default `padding = :free` the margin is an extra variable solved
for with the image, the term keeps its exact prox, and `FISTA`/`POGM` solve it as they do an
unpadded image. `padding = :zero` fills the margin with zeros, which needs `ADMM`.

#### [Spatial dimensions: the `dims` keyword](@id spatial-dims)

Every spatial regularizer — the wavelet, multiscale transform, total-variation, edge-preserving and
total generalized variation terms, and the denoiser window of `PlugAndPlay` — acts on two or three
dimensions of the image and repeats over the others.
Which ones is the `dims` keyword:

| `dims` | acts on | example |
|---|---|---|
| `nothing` (default) | the spatial dimensions the acquisition encodes: 2 for a 2D acquisition, also a multi-slice one, 3 for a 3D acquisition | `L1Wavelet(5e-3)` |
| `2` or `3` | the first two or three dimensions of the image | `TotalVariation(1e-3; dims = 3)` |
| a tuple of names | those dimensions, which must be the leading ones of the image | `L1Wavelet(5e-3; dims = (:x, :y))` on a 3D volume: slice by slice; `L1Wavelet(5e-3; dims = (:x, :y, :z))` on a multi-slice acquisition, whose slices are `:z`: a 3D transform across the slices |

A 3D term across the slices of a multi-slice acquisition couples the slices, so they are no longer
reconstructed as separate tasks (see [Task Splitting](task_splitting.md)).

### Multiscale Directional Transforms

Promotes sparsity in the domain of a directional multiscale transform. Like a wavelet transform it
splits the image by scale, and it splits every scale further by orientation, so elongated, oriented
structure (vessels, curved edges, organ boundaries) needs fewer coefficients than in a separable
wavelet basis. Any transform of the
[AbstractMultiscaleTransforms](https://github.com/hakkelt/AbstractMultiscaleTransforms.jl)
interface works; Ristretto depends only on the interface, so load the package that provides the
transform:

| Package | Transforms | Dimensions |
|---|---|---|
| [Contourlets.jl](https://github.com/hakkelt/Contourlets.jl) | `NSCT`, `CT`, `TICT`, `STICT` | 2 |
| [Surfacelets.jl](https://github.com/hakkelt/Surfacelets.jl) | `NSSurfacelet`, `Surfacelet` | 3 |
| [Shearlets.jl](https://github.com/hakkelt/Shearlets.jl) | `BandlimitedShearlets`, `CompactShearlets` | 2 or 3 |
| | `NSSTShearlets` | 2 |

```@docs
L1MSTransform
```

```julia
using Contourlets: NSCT
reg = L1MSTransform(0.03, NSCT(scales = 3))       # dims = 2: slice by slice

using Surfacelets: NSSurfacelet
reg = L1MSTransform(0.003, NSSurfacelet(scales = 3))  # dims = 3
```

`dims` is filled in from the transform when it takes one number of dimensions, so a contourlet term
on a 3D acquisition acts slice by slice; a shearlet system follows the acquisition, as
`L1Wavelet` does. A transform from another package declares its number of dimensions with
[`Ristretto.transform_ndims`](@ref).

The recommended transforms also have terms of their own, which take the transform's options as
keywords. Each needs its package loaded, as `L1MSTransform` does, and is otherwise the same term;
its λ starts from the row of its transform in [Starting Values for λ](#Starting-Values-for-λ):

```@docs
L1Contourlets
L1Shearlets
L1Surfacelets
```

```julia
using Contourlets
reg = L1Contourlets(0.03)                # L1MSTransform(0.03, NSCT(scales = 3))

using Shearlets
reg = L1Shearlets(0.03; scales = 3)      # L1MSTransform(0.03, BandlimitedShearlets(scales = 3))
```

**When to use:**
- Anatomy with long, thin or curved structure that a wavelet basis represents poorly
- With a nonsubsampled transform (`NSCT`, `NSSurfacelet`, the shearlet systems), for a
  shift-invariant penalty without the blocking a decimated transform can leave

**Which transform:** `NSCT`, `BandlimitedShearlets` or `NSSurfacelet`. The contourlet transforms
and `NSSTShearlets` are not tight frames, so the solver uses their synthesis in place of the adjoint and does not solve
exactly `λ‖𝒯x‖₁`. On a small denoising test this cost `NSCT` almost nothing (NRMSE 0.117 against
0.115 with the true adjoint) and `CT` most of its benefit (0.140 against 0.117, from 0.153 noisy).
`TICT` and `STICT` were not part of that test; their synthesis differs from their adjoint about as
much as `NSCT`'s does, and `TICT` has more coefficients per pixel than `NSCT`.

**Cost:** the nonsubsampled transforms are redundant, one image-sized subband per direction and
scale, so an iteration costs several times as much as with `L1Wavelet` and needs that much more
memory. The decimated `CT` and `Surfacelet` have about 1.3 and 4 coefficients per voxel.

### Total Variation

#### Isotropic Total Variation

Promotes piecewise-constant images by penalizing rapid changes:

```@docs
TotalVariation
```

**When to use:**
- Images with sharp edges and flat regions
- Brain imaging with gray/white matter boundaries
- When you want strong edge preservation

**Practical tip:** TV can create a "cartoon-like" appearance. Use lower λ values (0.01 to 0.3) to preserve texture.

#### Anisotropic Total Variation

The same finite differences, summed with an ℓ₁ norm instead of the isotropic ℓ₂,₁ mixed norm — the
directional derivatives are penalized independently rather than as a gradient vector per pixel:

```@docs
AnisotropicTotalVariation
```

**When to use:**
- Structure that is genuinely axis-aligned (phantoms, grids, rectangular hardware)
- When the separable prox matters: it is plain soft thresholding of the difference coefficients

**The trade-off:** the penalty is not rotation invariant. It is cheapest for horizontal and vertical
edges, so diagonal boundaries can pick up a faint staircase texture that
[`TotalVariation`](@ref) does not produce. Isotropic TV remains the default for anatomy.

#### Second-Order Total Variation

Penalizes the second derivatives instead of the first, so a smooth intensity ramp costs nothing:

```@docs
SecondOrderTotalVariation
```

**When to use:**
- Images dominated by smooth intensity variation (coil shading, slow tissue transitions, B1 inhomogeneity), where first-order TV produces staircasing — flat plateaus separated by artificial steps
- Almost always in combination with a first-order term rather than alone, since a jump is penalized through its (large) second derivative and is therefore blurred

**Example:**
```@example reg
# first-order TV for the edges, second-order for the ramps
img = reconstruct(acq, IterativeReconstruction(TotalVariation(0.1), SecondOrderTotalVariation(0.2)))
nothing # hide
```

**Practical tip:** If you find yourself tuning the balance between first- and second-order TV, use
[`TotalGeneralizedVariation`](@ref) instead: it makes the same trade-off adaptively, per voxel.

#### Total Generalized Variation

Balances first- and second-order behavior automatically through an auxiliary vector field:

```@docs
TotalGeneralizedVariation
```

**When to use:**
- The default replacement for [`TotalVariation`](@ref) whenever staircasing is a concern, i.e. on any image that is not genuinely piecewise constant — which in MRI is most of them
- Especially worthwhile at high acceleration, where the TV staircasing artifact is strongest
- On a 3D acquisition the auxiliary field and the symmetrized gradient run over all three spatial
  dimensions; `dims = (:x, :y)` treats the slices independently instead

**Example:**
```@example reg
img = reconstruct(acq, IterativeReconstruction(TotalGeneralizedVariation(0.1); algorithm = ADMM(), maxit = 500))
nothing # hide
```

**Practical tip:** TGV requires `ADMM` — the auxiliary field is coupled to the image through `∇x − w`, which
the proximal-gradient algorithms cannot separate. It also doubles the number of unknowns, so expect roughly
twice the memory and a modest increase in cost per iteration. `ratio` rarely needs changing from its default
of `2.0`; increasing it makes the result approach plain TV.

#### Infimal-Convolution Total Variation

The infimal convolution of first- and second-order TV needs no regularization type of its own: it *is* an
image decomposition into a piecewise-constant "cartoon" part and a piecewise-linear "ramp" part, which the
[Image Decomposition](image_decomposition.md) machinery already expresses.

```@example reg
components = (
    Component(:cartoon, TotalVariation(0.1)),
    Component(:ramp, SecondOrderTotalVariation(0.1)),
)
img = reconstruct(acq, IterativeReconstruction(components...; algorithm = ADMM(), maxit = 500))
img.cartoon   # the edges, shorthand for img.components.cartoon
img.ramp      # the smooth background, shorthand for img.components.ramp
nothing # hide
```

Compared to [`TotalGeneralizedVariation`](@ref) this is the older and slightly weaker model — the two parts
are separated globally rather than adaptively per voxel — but it has the advantage that the separated
components are themselves available, which is useful when the smooth part is the bias field or the background.

#### Edge-Preserving Roughness (Huber)

A smooth interpolation between a quadratic roughness penalty and total variation:

```@docs
EdgePreservingRoughness
```

**When to use:**
- When TV's piecewise-constant bias is unwanted but a quadratic penalty over-smooths edges
- With gradient-based algorithms: the penalty is differentiable everywhere, so it needs no proximal step
- Statistical / model-based reconstruction, where this is the classical choice of potential function

**Example:**
```@example reg
img = reconstruct(acq, IterativeReconstruction(EdgePreservingRoughness(0.1; δ = 0.01)))
nothing # hide
```

**Practical tip:** `δ` is an absolute intensity, so it must be set relative to the image scale. A workable
recipe is to take a preliminary reconstruction, compute the magnitudes of its finite differences, and use a
low percentile (5–20%) of those as `δ`: differences below that count as noise and are smoothed quadratically,
those above count as edges and are preserved.

### Temporal Regularization

#### Temporal Fourier Sparsity

For dynamic imaging, promotes sparsity in the temporal Fourier domain:

```@docs
L1TemporalFourier
```

**When to use:**
- Dynamic or cine imaging
- Cardiac MRI
- DCE-MRI (dynamic contrast enhanced)
- When motion is periodic or smoothly varying

**Example:**
```@example reg
img = reconstruct(acq_dynamic, IterativeReconstruction(L1TemporalFourier(1.0; time_dim = 3)))
nothing # hide
```

**Practical tip:** This works best when temporal changes are smooth or periodic. For irregular motion, consider temporal total variation or low-rank methods instead.

#### Temporal Total Variation

For dynamic imaging with irregular or non-periodic motion, penalizes the frame-to-frame differences:

```@docs
TemporalTotalVariation
```

**When to use:**
- Free-breathing and real-time acquisitions, where the temporal Fourier assumption of periodicity fails
- Contrast dynamics that are piecewise smooth in time (DCE-MRI, first-pass perfusion)
- As the sparse part of an L+S model (see [Image Decomposition](image_decomposition.md))

**Example:**
```@example reg
img = reconstruct(acq_dynamic, IterativeReconstruction(TemporalTotalVariation(2.0; time_dim = 3)))
nothing # hide
```

**Practical tip:** Like spatial TV, this term uses a non-tight operator, so reconstruction falls back to ADMM. It is the temporal counterpart of [`TotalVariation`](@ref) and is often combined with it (`(TotalVariation(0.1), TemporalTotalVariation(2.0))`) — the "spatiotemporal TV" of the golden-angle radial sparse parallel (GRASP) literature.

### Low-Rank Regularization

#### Nuclear Norm

Promotes low-rank structure in dynamic data, as a nuclear-norm penalty (`LowRank(λ)`) or as a hard
limit on the rank (`LowRank(; max_rank)`):

```@docs
LowRank
```

**When to use:**
- Dynamic imaging with temporal correlations
- Background suppression in DCE-MRI
- Data with strong spatiotemporal correlations
- When images share common features across time

**Example:**
```@example reg
# Dynamic series with low-rank structure
img = reconstruct(acq_dynamic, IterativeReconstruction(LowRank(10.0; column_dim = 3)))

# The same model with the rank limited to 3 instead of penalized
img = reconstruct(acq_dynamic, IterativeReconstruction(LowRank(; max_rank = 3, column_dim = 3)))
nothing # hide
```

**Practical tip:** Low-rank methods can be computationally expensive. Use for datasets where temporal correlations are strong.

**Other dimensions:** every dimension besides `row_dims` and `column_dim` is a batch dimension. For a
multi-echo cine with the dimensions `(:x, :y, :echo, :time)`, `LowRank(λ; column_dim = :time)` gives
one Casorati matrix per echo, and `reconstruct` solves the echoes as separate tasks. A joint model
across echoes lists the dimension among the rows, `LowRank(λ; row_dims = (:x, :y, :echo), column_dim = :time)`;
the row dimensions must then come first, followed by `column_dim`.

#### Locally Low Rank

Instead of one Casorati matrix for the whole image, penalizes the nuclear norm of every spatial block separately:

```@docs
LocallyLowRank
LLR
```

**When to use:**
- Dynamic series where the temporal dynamics differ across the field of view (cardiac motion vs. static background, focal contrast uptake) — a global low-rank model needs a high rank to represent all of them at once, a local one does not
- Quantitative parameter mapping (T1/T2 relaxometry, MR fingerprinting), where each voxel neighborhood follows a low-dimensional signal model

**Example:**
```@example reg
img = reconstruct(acq_dynamic, IterativeReconstruction(LocallyLowRank(5.0; block_size = 8, column_dim = 3)))
nothing # hide
```

**Practical tip:** `block_size` trades locality against cost and stability: 4-8 voxels for strongly varying dynamics, 12-16 when the temporal signal is smooth over larger regions. Each iteration performs one SVD of a `(∏ block_size) × n_frames` matrix per block. A single fixed block grid can leave visible block boundaries at large λ; pass `shift = :random` to redraw the grid before every proximal step, which averages them out (see below).

**Coil images without sensitivity maps:** the image then keeps a `:coil` axis. `LocallyLowRank` never splits it into blocks: every block stacks the voxels of all coils into one Casorati matrix, since the coil images share their temporal dynamics. `block_size` names only the other row dimensions; a tuple with a `1` on the coil axis (for example `(8, 8, 1)`) regularizes every coil on its own instead.

##### Shifting the Block Grid

`LocallyLowRank` accepts a `shift` argument controlling where the tiling grid starts:

| `shift` | Grid | Objective | Use with |
|---|---|---|---|
| `:none` (default) | fixed at the first voxel | stationary | any algorithm |
| `:fixed` | one random origin, drawn once | stationary | any algorithm |
| `:random` | redrawn before every prox | changes per iteration | `ISTA`, `FISTA`, `ADMM` only; pass `algorithm` |

`:random` is the standard remedy for block artifacts in the literature. The grid wraps circularly, so the
tiling remains a permutation of the voxels and the prox stays exact — but only when every spatial extent is
divisible by the block edge, which is checked. Because the objective is no longer the same function at every
iteration, the algorithms that compare objective values across iterations must not be used with it: the
line searches (`PANOC`, `PANOCplus`, `ZeroFPR`) and the default `POGM`, whose adaptive restart does. Pass
`algorithm` explicitly.

```@example reg
img = reconstruct(acq_dynamic, IterativeReconstruction(LocallyLowRank(5.0; block_size = 8, column_dim = 3, shift = :random); algorithm = FISTA()))
nothing # hide
```

#### Multi-Scale Low Rank

Penalizes the same block-wise nuclear norm at several block sizes at once:

```@docs
MultiScaleLowRank
```

**When to use:**
- Dynamic series containing both large, globally correlated dynamics (respiratory motion of the whole field of view) and small, localized ones (focal contrast uptake), where no single `block_size` is right for both
- As a less sensitive alternative to tuning `block_size` for [`LocallyLowRank`](@ref)

**Example:**
```@example reg
img = reconstruct(acq_dynamic, IterativeReconstruction(MultiScaleLowRank(5.0; block_sizes = (4, 8, 16), column_dim = 3)))
nothing # hide
```

**Practical tip:** The term uses the *proximal average* of the per-scale penalties, which approximates their
sum; the objective value it reports is the weighted average of the per-scale penalties. If you want the exact
multi-scale model of Ong & Lustig — one separate image component per scale — build it from components instead,
which also gives you the separated scales:

```@example reg
components = Tuple(
    Component(Symbol(:scale, b), LocallyLowRank(5.0; block_size = b, column_dim = 3)) for b in (4, 8, 16)
)
```

Cost grows linearly with the number of scales, so two or three are usually enough.

`λ` may also be a vector with one entry per scale, giving coarse and fine scales independent
thresholds instead of the single value applied everywhere:

```@example reg
MultiScaleLowRank([2.0, 5.0, 10.0]; block_sizes = (4, 8, 16), column_dim = 3)
```

This is a different knob from `weights`: `λⱼ` is scale `j`'s own nuclear-norm threshold, while
`weights` is the convex combination the proximal average takes across the (already-thresholded)
scales. Doubling `weights[j]` changes how much scale `j`'s penalty counts toward the reported
average; doubling `λⱼ` changes what scale `j`'s prox actually shrinks toward.

#### Structured Low Rank k-Space (SAKE / LORAKS-C)

Promotes low rank of the **block-Hankel matrix** built from sliding windows over multi-coil
k-space, with the coils stacked as extra columns. This is a *calibrationless* parallel-imaging
prior: it recovers the missing samples of an undersampled multi-coil acquisition without
sensitivity maps and without an ACS-calibrated kernel. The structure it exploits is the same
linear predictability GRAPPA and SPIRiT use, except that it is estimated from the undersampled
data itself.

```@docs
StructuredLowRank
```

**When to use:**
- Undersampled multi-coil Cartesian data with **no** sensitivity maps and **no** (or too small) calibration region
- As a complement to, or replacement for, GRAPPA/SPIRiT when calibration lines are unavailable
- Moderate acceleration (R ≈ 2-4); higher factors need a calibration region or a warm-started `x₀`

**Parameters:**
- Exactly one of `λ` (nuclear-norm penalty, the convex LORAKS-C form) or `max_rank` (hard rank
  constraint, the SAKE form) — they are mutually exclusive, as for [`L0Image`](@ref).
- `window` is the sliding-window size over the k-space encoding dimensions, typically `(5, 5)` or `(6, 6)` in 2D and `(4, 4, 4)` in 3D.

**Example:**
```@example reg
acq = acq_calibrationless # hide
# calibrationless: acq holds multi-coil k-space, no sensitivity_maps
rec = reconstruct(
    acq,
    IterativeReconstruction(
        StructuredLowRank(3.0; window = (6, 6));
        signal_model = KSpaceToImage(RootSumSquares()),
        algorithm = ADMM(),
        maxit = 100,
    ),
)
acq = acq_reference # hide
nothing # hide
```

!!! warning "The `max_rank` form is non-convex"
    A hard rank cap is a projection onto a non-convex set, and it is applied to the *lifted*
    matrix rather than to k-space itself, so any splitting algorithm using it is a heuristic:
    the result depends on the starting estimate and convergence is not guaranteed. Use the `λ`
    form when you want a convex problem.

**Practical tip:** The optimization variable is the full multi-channel k-space, so pair the term
with `signal_model = KSpaceToImage(...)` (as `SPIRiT(; iterative = true)` does). Each iteration
costs one economy SVD of a `prod(gridsize .- window .+ 1) × (prod(window) * ncoils)` matrix per
batch slab, so keep `window` small.

**LORAKS phase constraints — the S and G matrices.** `structure` selects which LORAKS matrix is
lifted. `:c` (the default) is the block-Hankel matrix above, low rank when the image has limited
support and — with several coils — through the coil relations. `:s` is the LORAKS S-matrix, which
reads k-space on both sides of DC and is low rank when the image **phase varies smoothly**; `:g`
is the other phase construction of Haldar (2014), offered for completeness and weaker by the
paper's own analysis (rank-deficient, but not necessarily *low* rank unless the support is
limited too). Both are real by construction, so their prox runs a real SVD of a matrix with twice
the rows and columns of the C matrix: 2.7-2.8× the C-matrix cost per proximal call, measured on a
64²×8 slab with a `(5, 5)` window (76 ms against 209 ms and 212 ms).

Unlike `:c`, the phase structures say something about a **single-channel** acquisition, which is
LORAKS' original point: no coils, no calibration, no phase estimate. On a 32×32 single-channel
partial-Fourier problem (62 % of `ky` from one side) they cut the NRMSE from 0.182 zero-filled to
0.123 (`:s`) and 0.132 (`:g`).

```@example reg
StructuredLowRank(2.0; window = (5, 5), structure = :s)
```

The reflection about DC uses Ristretto's centered k-space convention by default; pass `kspace_center`
when DC sits elsewhere. ALOHA's
`weights` apply to `:c` only. To impose support *and* phase structure at once, as LORAKS does,
add two terms — one `:c`, one `:s` — each with its own `λ`.

**ALOHA — transform-domain weighting.** `weights` lifts `w ⊙ k` instead of `k`, where `w` is the
annihilating filter implied by a sparsity model: if a transform of the image is sparse, the
correspondingly weighted k-space is annihilated by a short filter, so its block-Hankel matrix is
low-rank *even for a single channel* — a structure on top of the coil relations SAKE and LORAKS-C
use. `:tv` is one first-difference weight per encoding dimension; `:wavelet` adds the step-2 Haar
detail band; an array (or a collection of arrays) is a custom weight or pyramid. Several weights
are combined by a proximal average, as [`MultiScaleLowRank`](@ref) combines its scales, and the
first entry of a built-in model is the approximation band — the plain unweighted term — because a
difference weight vanishes at DC and the detail bands alone constrain nothing there.

```@example reg
StructuredLowRank(3.0; window = (6, 6), weights = :tv)
```

!!! note "When the weighting pays"
    The annihilation only holds when the sparsifying transform's support is small enough for the
    window: a filter of edge length `w` annihilates roughly `w - 1` spikes per direction. On the
    package's toy phantoms — whose gradient support is hundreds of pixels at `window = (5, 5)` —
    the weighted terms measurably *worsen* the reconstruction relative to plain LORAKS-C, because
    a lift that is not low-rank is being pushed toward low rank anyway. Verify on your own data,
    with `weights = nothing` as the baseline, before adopting it.

### Hard Thresholding

Penalizes or constrains the *number* of non-zero coefficients rather than their magnitude. One type per
sparsifying transform, each taking `threshold` (penalty form) XOR `count` (constraint form):

```@docs
L0Image
L0Wavelet
```

**When to use:**
- When the amplitude bias of the ℓ₁ terms is a problem: soft thresholding shrinks the coefficients it keeps, hard thresholding does not, so lesion or vessel intensities are not systematically underestimated
- The `count` form when the sparsity level is known a priori and is easier to specify than a penalty weight — the same argument that makes `LowRank(; max_rank)` preferable to `LowRank(λ)` in some settings

**Example:**
```@example reg
# ℓ₀ penalty on wavelet coefficients, warm-started from an ℓ₁ solution
x_l1 = reconstruct(acq, IterativeReconstruction(L1Wavelet(0.1)))
img = reconstruct(acq, IterativeReconstruction(L0Wavelet(threshold = 5.0)); x₀ = x_l1)
nothing # hide
```

**Practical tip:** Both terms are non-convex, so the solvers only guarantee a stationary point and the result
depends on the starting image. Warm-starting from an ℓ₁ reconstruction is the reliable recipe. Note also that
the threshold is `sqrt(2γλ)` rather than `γλ`, so a `λ` carried over from an ℓ₁ term will not give a
comparable sparsity level.

### Plug-and-Play Priors

Uses an off-the-shelf image denoiser as the proximal operator, i.e. as an implicit image prior:

```@docs
PlugAndPlay
```

**When to use:**
- When a denoiser is available that encodes far more about the images than any hand-written penalty — a learned denoiser (DnCNN and successors) or BM3D
- As a drop-in upgrade of a wavelet or TV term without changing the reconstruction pipeline

**Example:**
```julia
using BM3D
img = reconstruct(
    acq,
    IterativeReconstruction(
        PlugAndPlay((image, σ) -> bm3d(image, σ); complex_handling = :magnitude, strength = 0.05);
        algorithm = ISTA(),
        maxit = 100,
    ),
)
```

**Practical tip:** No denoiser ships with this package; anything callable as `denoiser(image, σ)` works. The
implicit prior has no value function, so the reported objective is `NaN` and objective-based convergence
checks are meaningless — use `ISTA` or `ADMM` with a fixed iteration budget. `FISTA` and `POGM` reject the term,
since a generic denoiser is not provably the prox of a convex function, and the line-search algorithms need objective
values. To check the wiring end to end, a soft-thresholding "denoiser" that thresholds at `σ²` has the proximal
operator of [`L1Image`](@ref) with `λ = strength²` under `complex_handling = :magnitude`, and an `ISTA` reconstruction
with it matches the `L1Image` one to rounding error.

### Joint Sparsity

For multi-contrast, multi-echo or multi-directional data, forces the components to share a common support:

```@docs
JointSparsity
```

**When to use:**
- Multi-echo, multi-contrast (T1w/T2w/FLAIR) or diffusion data of the same anatomy: the edges are in the same place in every image, only their intensities differ
- Velocity- or phase-encoded series
- Preferable to independent `L1Image`/`L1Wavelet` on each contrast, because the joint norm couples them

**Example:**
```@example reg
# echoes stored along dimension 3, sharing the same support
img = reconstruct(acq_multiecho, IterativeReconstruction(JointSparsity(1.0; group_dim = 3)))
nothing # hide
```

**Practical tip:** Joint sparsity is most effective on a sparsifying transform of the images. Combining `JointSparsity` with a wavelet regularizer per contrast (`(JointSparsity(1.0; group_dim = 3), L1Wavelet(0.1))`) is a common compromise.

### Reference-Image Prior

Promotes sparsity of the *difference* to a known image instead of the image itself:

```@docs
ReferencePrior
```

**When to use:**
- Dynamic series where a high-quality temporal average or a previous time frame is available
- Follow-up or multi-contrast exams where an earlier high-SNR scan of the same anatomy exists
- Interventional / real-time imaging with a fully sampled baseline

**Example:**
```@example reg
x_ref = reconstruct(acq_reference, IterativeReconstruction(L1Wavelet(0.1)))
img = reconstruct(acq, IterativeReconstruction(ReferencePrior(1.0, x_ref), L1Wavelet(0.1)))
nothing # hide
```

**Practical tip:** The reference must be in the same units as the reconstruction; when data scaling is enabled the reference is rescaled automatically. A wrong reference biases the result toward it, so combine it with an ordinary sparsity term (as in the PICCS convex combination) rather than using it alone.

### Constraints

Constraints are enforced exactly by projection instead of being traded off against data consistency, so they carry no `λ`:

```@docs
NonNegative
BoxConstraint
```

**When to use:**
- Quantitative maps with a physically meaningful range (proton density, relaxation rates, diffusion coefficients)
- Magnitude-only or phase-resolved real-valued reconstructions

By default, applying either to complex data throws an `ArgumentError` — the plain non-negative
orthant and box are only ordered for real numbers. Pass `complex_handling = :real` to project a
complex image onto the real orthant/box instead (imaginary part discarded, real part clamped),
following RegularizedLeastSquares.jl's `PositiveRegularization` convention.

**Elsewhere:** BART exposes the non-negative constraint as `pics -R S:0:0:0`, and constrains the
image to be real-valued with the separate `pics -c` flag. SigPy has
`sigpy.prox.BoxConstraint(shape, lower, upper)`, with `lower = 0` for non-negativity.
RegularizedLeastSquares.jl (used by MRIReco.jl) has `PositiveRegularization` and
`RealRegularization`, which take the real part the way `complex_handling = :real` does.

**Example:**
```@example reg
# MRI images are complex: project onto the real non-negative orthant each iteration
img = reconstruct(
    acq, IterativeReconstruction(TotalVariation(0.1), NonNegative(; complex_handling = :real))
)
nothing # hide
```

## Combining Multiple Regularizers

Terms are listed one after another; the objective is their sum, and `reconstruct` picks a solver
that can handle the combination (ADMM as soon as there is more than one non-smooth term or a
non-tight operator):

```@example reg
method = IterativeReconstruction(L1Wavelet(0.5), TotalVariation(0.1), L1TemporalFourier(2.0))
```

## Starting Values for λ

The default [`KSpaceNoiseScaling`](@ref) divides the data by the noise standard deviation of the
zero-filled image, so λ is a multiple of the noise level, whatever the scanner's units and the
acquisition's signal-to-noise ratio. The ranges below are the λ whose error was within 5 % of the
best on each of these test cases, joined: a Shepp-Logan phantom simulated off-grid (128², 8 coils,
4× variable density, 30 dB), tutorial 9's real 0.3 T brain slice (3× variable density), tutorial
7's torso cine (its fixed ky lines, and a variant with the lines shifted from frame to frame), an
area-sampled 64³ phantom for `L1Wavelet`, `TotalVariation` and `NSSurfacelet`, tutorial 8's
radial and Cartesian phantoms for `TotalVariation`, and the sweeps on real OCMR cine data printed
in tutorial 10. The start value is near the middle of the cases' optima. They are starting points
for a sweep, not settings: too noisy or aliased → increase λ; too smooth or blurry → decrease it;
move in factors of 2–3.

Simulated data without noise give the default nothing to measure: it then warns and falls back to
[`QuantileScaling`](@ref), under which λ is relative to the bright tissue's intensity and these
values do not apply.

| Regularizer | Start | Range | Notes |
|---|---|---|---|
| `L2Image` | `0.1` | `0.01` … `0.3` | the penalty is quadratic, so its λ does not depend on the scaling; on the phantom anything below `0.03` is equally good; on the brain slice and OCMR the optimum is `0.08` … `0.2` |
| `L1Image` | `0.1` | `0.05` … `0.5` | only for images sparse in themselves; on the brain slice it hardly changes the error |
| `L1Wavelet` | `0.2` | `0.03` … `1` | optimum `0.08` on the phantom, `0.36` on the brain slice, `0.09` on the 64³ phantom and `0.6` on OCMR |
| `L1MSTransform`, `NSCT` | `0.03` | `0.007` … `0.2` | optimum `0.011` on the phantom and `0.11` on the brain slice, a seventh to a third of the `L1Wavelet` optimum on the same data |
| `L1MSTransform`, `CT` | `0.05` | `0.01` … `0.3` | optimum `0.016` on the phantom and `0.23` on the brain slice; `CT` is not recommended (see [Multiscale Directional Transforms](#Multiscale-Directional-Transforms)) |
| `L1MSTransform`, `BandlimitedShearlets` (2D) | `0.03` | `0.007` … `0.15` | optimum `0.016` on the phantom and `0.074` on the brain slice, a fifth of the `L1Wavelet` optimum; the 3D system was not measured |
| `L1MSTransform`, `NSSurfacelet` | `0.003` | `0.002` … `0.05` | measured only on the 64³ phantom, where the `L1Wavelet` optimum is `0.09` |
| `TotalVariation`, `AnisotropicTotalVariation` | `0.3` | `0.07` … `1.2` | in 2D: optimum `0.5` on the phantom, `0.24` on the brain slice, `1.1` and `0.4` on tutorial 8's radial and Cartesian phantoms; in 3D it is ten times lower, `0.02` on both 64³ phantoms |
| `SecondOrderTotalVariation` | `0.15` | `0.05` … `0.35` | |
| `TotalGeneralizedVariation` | `0.2` | `0.04` … `0.8` | `ratio` left at `2.0` |
| `EdgePreservingRoughness` | `0.2` | `0.1` … `1` | `δ` at the 15th percentile of the nonzero gradient magnitudes of an unregularized reconstruction |
| `L1TemporalFourier` | `0.03` | `0.014` … `0.1` | optimum `0.2` on OCMR |
| `TemporalTotalVariation` | `0.2` | `0.1` … `0.6` | optimum `0.24` on the cine with shifted lines and `0.6` on OCMR; with fixed lines the error is flat from `0.008` to `0.5` |
| `LowRank` | `10` | `5` … `60` | optimum `5.6` on the cine with shifted lines and `60` on OCMR; on the cine with the same lines in every frame no λ beat the unregularized solve |
| `LowRank`, `max_rank` form | — | — | no λ; the rank is the number of temporal components to keep |
| `LocallyLowRank` | `1` | `0.4` … `6` | `block_size = 8`; optimum `6` on OCMR |
| `MultiScaleLowRank` | `1.2` | `0.3` … `3` | `block_sizes = (4, 8, 16)` |
| `StructuredLowRank`, `λ` form | `2.5` | `0.5` … `4` | measured only on tutorial 11's calibrationless phantom |
| `StructuredLowRank`, `max_rank` form | — | — | no λ; read the rank off the singular values of `𝓗 k` on the zero-filled data |
| `L0Wavelet`, `threshold` form | `5` | `3` … `15` | warm-started from an `L1Wavelet` solution; optimum `4.4` on the phantom and `11` on the brain slice, where the error jumps between neighboring values; the penalty is quadratic in the scaling, so retune rather than reuse an ℓ₁ λ |
| `L0Image`, `threshold` form | `70` | `70` … `110` | measured on the phantom; on the brain slice no threshold beat the unregularized solve |
| `L0Image`, `L0Wavelet`, `count` form | — | — | no λ; the coefficient budget from the expected sparsity |
| `JointSparsity` | `0.9` | `0.3` … `1.6` | measured only on tutorial 5's three-echo phantom |
| `ReferencePrior` | `0.5` | `0.2` … `1.5` | next to `L1Wavelet(0.3)`, with a prior that differs from the image in one region |
| `PlugAndPlay` | — | — | depends on the denoiser; `strength` is in the units of the scaled image, where the noise standard deviation is 1. A soft-threshold denoiser at `strength = sqrt(λ)` has the prox of `L1Image(λ)` (tutorial 5) |
| `NonNegative`, `BoxConstraint` | — | — | no parameter |

## Choosing a Regularizer

| Data | First choice | Common combinations |
|---|---|---|
| Static 2D/3D anatomy | [`L1Wavelet`](@ref) | + [`TotalVariation`](@ref) |
| Piecewise-constant anatomy, strong edges | [`TotalVariation`](@ref) | + [`L1Wavelet`](@ref) |
| Elongated or curved structure (vessels, boundaries) | [`L1Contourlets`](@ref), [`L1Shearlets`](@ref) | + [`TotalVariation`](@ref) |
| Edges *and* smooth intensity variation (staircasing is a problem) | [`TotalGeneralizedVariation`](@ref) | infimal convolution: [`TotalVariation`](@ref) + [`SecondOrderTotalVariation`](@ref) as components |
| Smooth penalty wanted (gradient-based solver, model-based recon) | [`EdgePreservingRoughness`](@ref) | + [`L1Wavelet`](@ref) |
| ℓ₁ amplitude bias is a problem | [`L0Image`](@ref) / [`L0Wavelet`](@ref) | warm-started from an ℓ₁ solution |
| A trained or off-the-shelf denoiser is available | [`PlugAndPlay`](@ref) | — |
| Periodic dynamics (cine, cardiac) | [`L1TemporalFourier`](@ref) | + [`TotalVariation`](@ref) |
| Irregular dynamics (free-breathing, real-time) | [`TemporalTotalVariation`](@ref) | + [`TotalVariation`](@ref) |
| Strong global spatiotemporal correlation (DCE, perfusion) | [`LowRank`](@ref) | L+S: [`LowRank`](@ref) + [`TemporalTotalVariation`](@ref), see [Image Decomposition](image_decomposition.md) |
| Spatially varying dynamics, parameter mapping | [`LocallyLowRank`](@ref) | + [`TotalVariation`](@ref) |
| Dynamics at several spatial scales at once | [`MultiScaleLowRank`](@ref) | one [`LocallyLowRank`](@ref) component per scale |
| Multi-contrast / multi-echo / diffusion | [`JointSparsity`](@ref) | + [`L1Wavelet`](@ref) |
| A high-quality prior image exists | [`ReferencePrior`](@ref) | + [`L1Wavelet`](@ref) |
| Real-valued images, physical range known | [`NonNegative`](@ref) / [`BoxConstraint`](@ref) | + any penalty |
| Parallel imaging without sparsity assumptions | [`L2Image`](@ref) | — |
| Multi-coil data with no sensitivity maps and no calibration region | [`StructuredLowRank`](@ref) | + [`TotalVariation`](@ref) on the combined image |

## Writing a Regularizer

A regularization outside this package subtypes `Ristretto.Regularization` and implements the
interface below, which [the low-level tutorial](../tutorials/12_low_level_interface.md) walks
through; `materialize` itself is documented under
[Custom Reconstruction](../low-level/custom_reconstruction.md). A spatial term, one acting on the
leading image dimensions, also takes the `dims` keyword of the built-in spatial terms through
`check_spatial_dims`, `resolve_spatial_dims` and `default_spatial_dims`.

```@docs
Ristretto.Regularization
Ristretto.get_operator
Ristretto.scale_regularization
Ristretto.bind_dimensions
Ristretto.calculate
Ristretto.materialize_all
Ristretto.default_spatial_dims
Ristretto.resolve_spatial_dims
Ristretto.check_spatial_dims
Ristretto.transform_ndims
```

## References

Sparsity and total variation:
- Lustig, M., Donoho, D., & Pauly, J. M. (2007). *Sparse MRI: The application of compressed sensing for rapid MR imaging.* Magnetic Resonance in Medicine, 58(6), 1182-1195. — the original CS-MRI formulation with ℓ₁-wavelet and total variation.
- Block, K. T., Uecker, M., & Frahm, J. (2007). *Undersampled radial MRI with multiple coils: Iterative image reconstruction using a total variation constraint.* Magnetic Resonance in Medicine, 57(6), 1086-1098.
- Fessler, J. A. (2010). *Model-based image reconstruction for MRI.* IEEE Signal Processing Magazine, 27(4), 81-89. — quadratic and edge-preserving penalties, non-negativity.
- Charbonnier, P., Blanc-Féraud, L., Aubert, G., & Barlaud, M. (1997). *Deterministic edge-preserving regularization in computed imaging.* IEEE Transactions on Image Processing, 6(2), 298-311. — the Huber-type potential behind [`EdgePreservingRoughness`](@ref).
- Chambolle, A., & Lions, P.-L. (1997). *Image recovery via total variation minimization and related problems.* Numerische Mathematik, 76(2), 167-188. — infimal convolution of first- and second-order TV.
- Bredies, K., Kunisch, K., & Pock, T. (2010). *Total generalized variation.* SIAM Journal on Imaging Sciences, 3(3), 492-526. — [`TotalGeneralizedVariation`](@ref).
- Knoll, F., Bredies, K., Pock, T., & Stollberger, R. (2011). *Second order total generalized variation (TGV) for MRI.* Magnetic Resonance in Medicine, 65(2), 480-491.
- Blumensath, T., & Davies, M. E. (2009). *Iterative hard thresholding for compressed sensing.* Applied and Computational Harmonic Analysis, 27(3), 265-274. — [`L0Image`](@ref) and [`L0Wavelet`](@ref).

Dynamic imaging:
- Lustig, M., Santos, J. M., Donoho, D. L., & Pauly, J. M. (2006). *k-t SPARSE: High frame rate dynamic MRI exploiting spatio-temporal sparsity.* Proc. ISMRM. — sparsity in the temporal Fourier domain ([`L1TemporalFourier`](@ref)).
- Feng, L., Grimm, R., Block, K. T., et al. (2014). *Golden-angle radial sparse parallel MRI: Combination of compressed sensing, parallel imaging, and golden-angle radial sampling for fast and flexible dynamic volumetric MRI.* Magnetic Resonance in Medicine, 72(3), 707-717. — temporal total variation ([`TemporalTotalVariation`](@ref)).
- Otazo, R., Candès, E., & Sodickson, D. K. (2015). *Low-rank plus sparse matrix decomposition for accelerated dynamic MRI with separation of background and dynamic components.* Magnetic Resonance in Medicine, 73(3), 1125-1136. — the L+S model, see [Image Decomposition](image_decomposition.md).

Low-rank models:
- Liang, Z.-P. (2007). *Spatiotemporal imaging with partially separable functions.* Proc. IEEE ISBI, 988-991. <https://doi.org/10.1109/ISBI.2007.357020> — the partially separable / globally low-rank model behind [`LowRank`](@ref), in its penalty and its `max_rank` form.
- Trzasko, J. D., & Manduca, A. (2011). *Local versus global low-rank promotion in dynamic MRI series reconstruction.* Proc. ISMRM, 4371. — [`LocallyLowRank`](@ref).
- Zhang, T., Pauly, J. M., & Levesque, I. R. (2015). *Accelerating parameter mapping with a locally low rank constraint.* Magnetic Resonance in Medicine, 73(2), 655-661.
- Ong, F., & Lustig, M. (2016). *Beyond low rank + sparse: Multiscale low rank matrix decomposition.* IEEE Journal of Selected Topics in Signal Processing, 10(4), 672-687. — [`MultiScaleLowRank`](@ref).
- Bauschke, H. H., Goebel, R., Lucet, Y., & Wang, X. (2008). *The proximal average: Basic theory.* SIAM Journal on Optimization, 19(2), 766-785. — the construction [`MultiScaleLowRank`](@ref) uses to combine the scales.
- Shin, P. J., Larson, P. E. Z., Ohliger, M. A., et al. (2014). *Calibrationless parallel imaging reconstruction based on structured low-rank matrix completion.* Magnetic Resonance in Medicine, 72(4), 959-970. <https://doi.org/10.1002/mrm.24997> — SAKE, the `max_rank` form of [`StructuredLowRank`](@ref).
- Haldar, J. P. (2014). *Low-rank modeling of local k-space neighborhoods (LORAKS) for constrained MRI.* IEEE Transactions on Medical Imaging, 33(3), 668-681. <https://doi.org/10.1109/TMI.2013.2293974> — LORAKS, whose C-matrix penalty is the `λ` form of [`StructuredLowRank`](@ref) and whose S- and G-matrices are its `structure = :s` and `:g`.
- Haldar, J. P., & Zhuo, J. (2016). *P-LORAKS: Low-rank modeling of local k-space neighborhoods with parallel imaging data.* Magnetic Resonance in Medicine, 75(4), 1499-1514. — the multi-channel form of the C and S matrices.
- Jin, K. H., Lee, D., & Ye, J. C. (2016). *A general framework for compressed sensing and parallel MRI using annihilating filter based low-rank Hankel matrix.* IEEE Transactions on Computational Imaging, 2(4), 480-495. — ALOHA (the `weights` argument of [`StructuredLowRank`](@ref)).

Joint sparsity and prior images:
- Majumdar, A., & Ward, R. K. (2011). *Joint reconstruction of multiecho MR images using correlated sparsity.* Magnetic Resonance Imaging, 29(7), 899-906. — [`JointSparsity`](@ref).
- Huang, J., Chen, C., & Axel, L. (2014). *Fast multi-contrast MRI reconstruction.* Magnetic Resonance Imaging, 32(10), 1344-1352.
- Chen, G.-H., Tang, J., & Leng, S. (2008). *Prior image constrained compressed sensing (PICCS).* Medical Physics, 35(2), 660-663. — [`ReferencePrior`](@ref).

Learned and denoiser-based priors:
- Venkatakrishnan, S. V., Bouman, C. A., & Wohlberg, B. (2013). *Plug-and-play priors for model based reconstruction.* Proc. IEEE GlobalSIP, 945-948. <https://doi.org/10.1109/GlobalSIP.2013.6737048> — [`PlugAndPlay`](@ref).
- Ahmad, R., Bouman, C. A., Buzzard, G. T., et al. (2020). *Plug-and-play methods for magnetic resonance imaging.* IEEE Signal Processing Magazine, 37(1), 105-116.

Algorithms:
- Beck, A., & Teboulle, M. (2009). *A fast iterative shrinkage-thresholding algorithm for linear inverse problems.* SIAM Journal on Imaging Sciences, 2(1), 183-202. — FISTA.
- Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). *Distributed optimization and statistical learning via the alternating direction method of multipliers.* Foundations and Trends in Machine Learning, 3(1), 1-122. — ADMM.

## Regularizers Not Currently Available

The following terms appear in the literature and in other reconstruction packages but are not implemented here, because they need building blocks the package does not yet have:

- **Learned reconstruction networks** (unrolled networks, end-to-end variational networks): these replace the reconstruction, not the regularizer. A trained *denoiser* can be used today through [`PlugAndPlay`](@ref).

Note that [`PlugAndPlay`](@ref) supplies the mechanism but no denoisers: any callable
`denoiser(image, σ)` — BM3D, a neural network, anything — can be plugged in, but none is bundled.
