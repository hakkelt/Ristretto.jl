"""
    Scaling

Supertype of the rules that choose the factor the k-space data are divided by before a solve
(and the image multiplied by afterwards), so that a regularization weight acts on data of a
fixed intensity.

A new rule is a subtype with one method of [`get_scale`](@ref):

```julia
using Ristretto
using Statistics: median

struct MedianScaling <: Ristretto.Scaling end
Ristretto.get_scale(::MedianScaling, acq_data, x₀, 𝒜) = median(abs.(unname(x₀)))
```
"""
abstract type Scaling end

"""
    NoScaling() <: Scaling

Do not scale the data (a factor of 1).
"""
struct NoScaling <: Scaling end

"""
    QuantileScaling(p = 0.99) <: Scaling

Scale by the `p`-quantile of `|x₀|`, where `x₀` is the adjoint of the encoding operator applied to
the measured k-space data, with `0 < p ≤ 1`.

A high quantile is the intensity of the object's bright tissue, unaffected by the brightest `1 - p`
of the voxels: with `p = 0.99` a few hot voxels (a k-space spike, fat, inflowing blood) do not move
it until about 1 % of the voxels are outliers. It is the robust member of the normalizations by a
statistic of the image: the maximum ([`MaxScaling`](@ref)), the standard deviation
([`StdScaling`](@ref)) and BART's 90th-percentile-or-maximum rule ([`BartScaling`](@ref)).

The quantile is computed on a deterministic subsample of at most `2^18` voxels taken at a prime
stride, so its cost does not grow with the image; its rank error is `√(p(1-p)/m)` for `m` samples,
0.02 percentile points at `p = 0.99`. `p = 1` gives the exact maximum.
"""
struct QuantileScaling <: Scaling
    p::Float64
    function QuantileScaling(p::Real = 0.99)
        @argcheck 0 < p <= 1 "p must be in (0, 1]"
        return new(Float64(p))
    end
end

"""
    BartScaling() <: Scaling

Scale as BART's `pics` does (Uecker et al., "Berkeley Advanced Reconstruction Toolbox", Proc.
Intl. Soc. Mag. Reson. Med. 23, 2486, 2015): by the 90th percentile of `|x₀|`, where `x₀` is the adjoint of the
encoding operator applied to the measured k-space data, when the maximum exceeds it by less than
twice the gap between the 90th percentile and the median, and by the maximum otherwise. The median
and the 90th percentile are computed on the same subsample as [`QuantileScaling`](@ref)'s; the
maximum is exact.
"""
struct BartScaling <: Scaling end

"""
    MaxScaling() <: Scaling

Scale by the maximum of `|x₀|`, where `x₀` is the adjoint of the encoding operator applied to the
measured k-space data. This is the magnitude normalization of the fastMRI dataset (Zbontar et
al., "fastMRI: An Open Dataset and Benchmarks for Accelerated MRI", arXiv:1811.08839, 2018). A
single bright voxel sets it.
"""
struct MaxScaling <: Scaling end

"""
    StdScaling() <: Scaling

Scale by the standard deviation of `x₀`, where `x₀` is the adjoint of the encoding operator
applied to the measured k-space data: the instance normalization used by the fastMRI baseline
models (Zbontar et al., arXiv:1811.08839, 2018). It weights voxels quadratically, so a small
fraction of outliers moves it.
"""
struct StdScaling <: Scaling end

"""
    NoiseLevelScaling() <: Scaling

Scale by the noise level of `x₀`, where `x₀` is the adjoint of the encoding operator applied to
the measured k-space data, estimated as the median absolute deviation of its finest Haar details
along the first (readout) axis, converted to a standard deviation as for Gaussian noise: the
complex standard deviation `√E|z|²` of the noise (Donoho and Johnstone, "Ideal spatial adaptation
by wavelet shrinkage", Biometrika 81(3), 1994). `λ` is then in units of the noise standard
deviation, as a wavelet threshold is in the universal threshold `σ√(2 log N)`.

The estimate assumes the finest details are mostly noise. It reads low when the adjoint smooths
the noise, as a non-Cartesian adjoint without density compensation does.
"""
struct NoiseLevelScaling <: Scaling end

"""
    MeasurementBasedScaling() <: Scaling

Scale by the mean absolute value of the k-space samples, as `MeasurementBasedNormalization` in
RegularizedLeastSquares.jl does for MRIReco.jl (Knopp and Grosser, "MRIReco.jl: An MRI
reconstruction framework written in Julia", Magn. Reson. Med. 86(3), 2021).
"""
struct MeasurementBasedScaling <: Scaling end

"""
    KSpaceNormScaling(target = 100) <: Scaling

Scale the k-space data to Euclidean norm `target`, as BART's `nlinv` does with `target = 100`
(Uecker et al., "Image reconstruction by regularized nonlinear inversion — joint estimation of coil
sensitivities and image content", Magn. Reson. Med. 60(3), 2008).
"""
struct KSpaceNormScaling <: Scaling
    target::Float64
    function KSpaceNormScaling(target::Real = 100)
        @argcheck target > 0 "target must be positive"
        return new(Float64(target))
    end
end

"""
    SystemMatrixBasedScaling() <: Scaling

Scale by `trace(𝒜ᴴ𝒜) / N`, the mean energy of the encoding operator's columns, as
`SystemMatrixBasedNormalization` in RegularizedLeastSquares.jl does for MRIReco.jl (Knopp and
Grosser, Magn. Reson. Med. 86(3), 2021). The trace is estimated with four Rademacher probes
(Hutchinson, "A stochastic estimator of the trace of the influence matrix for Laplacian smoothing
splines", Commun. Stat. Simul. Comput. 18(3), 1989), so it costs four applications of `𝒜ᴴ𝒜`.

For a positively homogeneous penalty, dividing the data by `s` and dividing `λ` by `s` are the same
problem up to the scale of the solution, so this is RegularizedLeastSquares' regularization weight
`λ·trace(𝒜ᴴ𝒜)/N`. It does not depend on the data, so unlike the other scalings the best `λ` changes
with the data's intensity.
"""
struct SystemMatrixBasedScaling <: Scaling end

"""
    FixedScaling(scale) <: Scaling

Scale by the constant `scale`, which must be positive: to reproduce an earlier reconstruction, or
to put reconstructions of different datasets on one scale.
"""
struct FixedScaling <: Scaling
    scale::Float64
    function FixedScaling(scale::Real)
        @argcheck scale > 0 "scale must be positive"
        return new(Float64(scale))
    end
end

"""
    KSpaceNoiseScaling(; rmin = 0.4) <: Scaling

Scale by the noise standard deviation of the real and imaginary parts of `x₀`, the adjoint of the
encoding operator applied to the measured k-space data. This is `1/√2` times the complex standard
deviation `√E|z|²` that [`NoiseLevelScaling`](@ref) estimates. The noise is measured in k-space and
carried through the adjoint:

- `σₖ`: the standard deviation that the median absolute deviation of the real and imaginary parts of the
  k-space samples at a distance of at least `rmin` from the k-space center (coordinates in cycles
  per voxel, the edge of the sampled band at 0.5) implies for Gaussian noise, pooled over coils and
  frames: the estimator [`NoiseLevelScaling`](@ref) applies to wavelet details (Donoho and
  Johnstone 1994). Parts that are exactly zero (zero-filled samples) are left out. When every part
  is an integer, as k-space stored by an integer ADC is, `σₖ` is fitted to a Gaussian rounded to integers
  instead, since the median of a few integer levels is biased by up to half a unit. That fit is
  not proportional to the data: `σₖ` of `c·y` differs from `c` times that of `y` when the noise
  spans only a few units.
- `g`: the same statistic of `𝒜ᴴw` for complex white noise `w` of the measurement's shape,
  each part of unit variance (a fixed seed, so the factor is deterministic).

The factor is `σₖ · g`, so `λ` is in units of that noise standard deviation and the
same `λ` suits acquisitions of different signal-to-noise ratio. This is the default rule. The estimate assumes the outer
k-space of measured data is dominated by noise, which holds for typical images. Simulated data
without noise, or with signal that reaches the edge of k-space, violate it: when no sample lies
at `|k| ≥ rmin`, when every such sample is zero or when the estimate is not finite, the rule warns
and uses [`QuantileScaling`](@ref)`(0.99)` instead.

The noise model is white: one level for every coil, no correlation between coils. On multi-coil
data whose coils differ in noise level or are correlated this is not the noise level of `x₀`, but
the `λ` that suits one acquisition transfers to another better under this factor than under the
noise level computed with the coil covariance.

Costs one application of the adjoint and a median over at most 2^18 values.
"""
struct KSpaceNoiseScaling <: Scaling
    rmin::Float64
    function KSpaceNoiseScaling(; rmin::Real = 0.4)
        @argcheck 0 < rmin < 0.5 "rmin must lie in (0, 0.5)"
        return new(Float64(rmin))
    end
end

"""
    get_scale(scaling::Scaling, acq_data::AcquisitionInfo, x₀, 𝒜)

Return the factor `scaling` assigns to this acquisition: a positive real number. This is the one
function a custom [`Scaling`](@ref) implements.

# Arguments
- `scaling::Scaling`: the scaling rule.
- `acq_data::AcquisitionInfo`: the acquisition, with its k-space data.
- `x₀`: the adjoint of the encoding operator applied to the k-space data, an array on the image
  grid (a `NamedDimsArray` when the k-space data are named).
- `𝒜`: the encoding operator `x₀` was formed with; only [`SystemMatrixBasedScaling`](@ref) and
  [`KSpaceNoiseScaling`](@ref) read it.

`reconstruct` divides the data by the returned factor and multiplies the image by it. A rule
proportional to the data (`get_scale` of `c·y` is `c` times that of `y`) makes the result
independent of the data's intensity.
"""
get_scale(::NoScaling, acq_data::AcquisitionInfo, x₀, 𝒜) = 1.0

function get_scale(scaling::QuantileScaling, acq_data::AcquisitionInfo, x₀, 𝒜)
    # The subsample's maximum is not the image's.
    scaling.p == 1 && return _max_abs(x₀)
    v = _abs_subsample(x₀)
    return _quantile_select!(v, scaling.p)
end

function get_scale(::BartScaling, acq_data::AcquisitionInfo, x₀, 𝒜)
    v = _abs_subsample(x₀)
    max = _max_abs(x₀)
    median = _quantile_select!(v, 0.5)
    p90 = _quantile_select!(v, 0.9)
    return ((max - p90) < 2 * (p90 - median)) ? p90 : max
end

get_scale(::MaxScaling, acq_data::AcquisitionInfo, x₀, 𝒜) = _max_abs(x₀)

get_scale(::StdScaling, acq_data::AcquisitionInfo, x₀, 𝒜) = std(vec(unname(x₀)))

get_scale(::NoiseLevelScaling, acq_data::AcquisitionInfo, x₀, 𝒜) = _noise_level(unname(x₀))

# Any other storage (a device array): the neighbor differences are formed where `x` lives, and
# only the subsample the median reads is copied to the host. Same subsample, same median as below.
function _noise_level(x::AbstractArray)
    h = size(x, 1) ÷ 2
    h >= 1 || return zero(real(eltype(x)))
    a = reshape(x, size(x, 1), :)
    d = vec(view(a, 2:2:(2h), :) .- view(a, 1:2:(2h - 1), :))
    sub = Array(view(d, _subsample_indices(length(d))))
    parts = vcat(abs.(real.(sub)), abs.(imag.(sub)))
    return _gaussian_std_from_mad(parts)
end

function _noise_level(x::Array)
    h = size(x, 1) ÷ 2
    h >= 1 || return zero(real(eltype(x)))
    ncols = length(x) ÷ size(x, 1)
    a = reshape(x, size(x, 1), ncols)
    idx = _subsample_indices(h * ncols)
    parts = Vector{real(eltype(x))}(undef, 2 * length(idx))
    for (n, k) in enumerate(idx)
        i, j = mod1(k, h), cld(k, h)
        d = a[2i, j] - a[2i - 1, j]
        parts[2n - 1] = abs(real(d))
        parts[2n] = abs(imag(d))
    end
    # A detail's real and imaginary parts each have `√2` times the per-part deviation of `x₀`,
    # which is the complex standard deviation `√E|z|²` of `x₀`'s noise.
    return _gaussian_std_from_mad(parts)
end

function get_scale(::MeasurementBasedScaling, acquisition_data::AcquisitionInfo, x₀, 𝒜)
    return norm(acquisition_data.kspace_data, 1) / length(acquisition_data.kspace_data)
end

function get_scale(scaling::KSpaceNormScaling, acquisition_data::AcquisitionInfo, x₀, 𝒜)
    return norm(acquisition_data.kspace_data) / scaling.target
end

# `𝒜'` is `𝒜`'s inverse where its Fourier transform is unnormalized, not its adjoint, so the probe
# applies it rather than reading `‖𝒜z‖²`. A ±1 probe has `‖z‖² = N`.
function get_scale(::SystemMatrixBasedScaling, acq_data::AcquisitionInfo, x₀, 𝒜)
    x = unname(x₀)
    rng = Random.Xoshiro(0x0005ca1e)
    R = real(eltype(x))
    signs = Array{R}(undef, size(x))
    z = similar(x)
    total = zero(R)
    for _ in 1:SYSTEM_MATRIX_PROBES
        copyto!(z, Random.rand!(rng, signs, (-one(R), one(R))))
        total += real(dot(z, unname(𝒜' * (𝒜 * z))))
    end
    return total / (SYSTEM_MATRIX_PROBES * length(x))
end

const SYSTEM_MATRIX_PROBES = 4

get_scale(scaling::FixedScaling, acq_data::AcquisitionInfo, x₀, 𝒜) = scaling.scale

function get_scale(scaling::KSpaceNoiseScaling, acq_data::AcquisitionInfo, x₀, 𝒜)
    σₖ = _kspace_noise(acq_data, scaling.rmin)
    reason = if isnothing(σₖ)
        "no k-space sample lies at |k| ≥ $(scaling.rmin)"
    elseif isnan(σₖ)
        "the noise of the integer k-space samples at |k| ≥ $(scaling.rmin) is below one unit"
    elseif iszero(σₖ)
        "every k-space sample at |k| ≥ $(scaling.rmin) is zero"
    else
        s = σₖ * _adjoint_noise_gain(acq_data, 𝒜)
        isfinite(s) && s > 0 && return s
        "the noise estimate is $s"
    end
    @warn "KSpaceNoiseScaling: $reason; using QuantileScaling(0.99) instead."
    return get_scale(QuantileScaling(0.99), acq_data, x₀, 𝒜)
end

# MAD estimate of the per-part noise standard deviation of the samples at |k| ≥ rmin, or `nothing`
# when there are none. Each block of the k-space is read as (S, M, F): S sample positions with known
# radii, M coils and batch elements sharing those positions, F frames with radii of their own. At
# most `SCALING_SUBSAMPLE` samples are copied to the host.
function _kspace_noise(acq_data::AcquisitionInfo, rmin::Real)
    blocks = _radius_blocks(acq_data)
    counts = [count(>=(rmin), r) * length(k) ÷ length(r) for (k, r) in blocks]
    total = sum(counts)
    total == 0 && return nothing
    idx = _subsample_indices(total)
    parts = Float64[]
    offset = 0
    for ((k, r), n) in zip(blocks, counts)
        sel = idx[searchsortedfirst(idx, offset + 1):searchsortedlast(idx, offset + n)] .- offset
        offset += n
        isempty(sel) && continue
        values = _gather(k, _far_indices(r, length(k), rmin, sel))
        for v in values
            # An exactly zero sample was not measured (zero filling); a single zero part is noise.
            iszero(v) && continue
            push!(parts, abs(real(v)))
            v isa Complex && push!(parts, abs(imag(v)))
        end
    end
    isempty(parts) && return 0.0
    all(isinteger, parts) && return _gaussian_std_from_integers(parts)
    return _gaussian_std_from_mad(parts)
end

# Linear indices into the block `k` (`n` elements, laid out (S, M, F) against the radii `r` of size
# (S, F)) of the `sel`-th far samples, counting the far samples with S fastest, then M, then F.
function _far_indices(r::AbstractMatrix, n::Int, rmin::Real, sel)
    S, F = size(r)
    M = n ÷ (S * F)
    far = [findall(>=(rmin), view(r, :, f)) for f in 1:F]
    starts = cumsum([0; [length(v) * M for v in far]])
    out = Vector{Int}(undef, length(sel))
    L = LinearIndices((S, M, F))
    for (j, t) in pairs(sel)
        f = searchsortedlast(starts, t - 1)
        u = t - 1 - starts[f]
        nf = length(far[f])
        s, m = far[f][u % nf + 1], u ÷ nf
        out[j] = L[s, m + 1, f]
    end
    return out
end

function _gather(k, idx::Vector{Int})
    v = vec(unname(k))
    v isa Array && return v[idx]
    return Array(v[copyto!(similar(v, Int, length(idx)), idx)])
end

# The k-space blocks and the radius (cycles per voxel) of their sample positions, as pairs
# `(k, r)` with `r` an (S, F) matrix; see `_kspace_noise`.
function _radius_blocks(acq::CartesianAcquisitionInfo)
    k = acq.kspace_data
    G = _grid_radius(acq.image_size)
    subs = acq.subsampling
    if isnothing(subs)
        return [(k, reshape(G, :, 1))]
    end
    subs = _normalize_subsampling(subs)
    if subs isa Tuple
        # One pattern for every coil and batch element: the radii of its samples alone.
        n = _get_subsampled_dims_count(subs)
        ks = unname(k isa PartitionedArray ? first(parts(k)) : k)
        template = zeros(ComplexF64, size(ks)[1:n])
        𝒫 = get_subsampling_operator(template, acq.image_size, subs; threaded = false)
        return [(k, reshape(real.(𝒫 * complex.(G)), :, 1))]
    end
    # One pattern per batch element: the radii of every sample, through the operator itself.
    𝒫 = unname(get_subsampling_operator(acq; threaded = false))
    full = unname(_full_kspace_template(k, acq.image_size, subs))
    full .= copyto!(similar(full, size(G)), complex.(G))
    rk = 𝒫 * full
    if rk isa ArrayPartition
        return [(kp, reshape(real.(Array(rp)), :, 1)) for (kp, rp) in zip(parts(k), rk.x)]
    end
    return [(k, reshape(real.(Array(rk)), :, 1))]
end

function _radius_blocks(acq::NonCartesianAcquisitionInfo)
    k, t = acq.kspace_data, acq.trajectory
    if k isa PartitionedArray
        return [(kp, _trajectory_radius(tp, 0)) for (kp, tp) in zip(parts(k), parts(t))]
    end
    return [(k, _trajectory_radius(t, something(acq.frame_dims, 0)))]
end

# (samples, frames) matrix of the distance of each trajectory sample from the k-space center.
function _trajectory_radius(traj, frame_dims::Int)
    t = unname(traj)
    r = sqrt.(dropdims(sum(abs2, Array(t); dims = 1); dims = 1))
    F = prod(size(r)[(end - frame_dims + 1):end]; init = 1)
    return reshape(Float64.(r), :, F)
end

# Distance from the center of a k-space grid of `img_size`, DC at `N ÷ 2 + 1` on each axis.
function _grid_radius(img_size::Tuple)
    axes_k = map(n -> _axis_frequencies(n, false) ./ n, img_size)
    return [sqrt(sum(abs2, getindex.(axes_k, Tuple(I)))) for I in CartesianIndices(img_size)]
end

# The Gaussian standard deviation implied by the median absolute deviation of the nonzero real and imaginary parts of
# `𝒜ᴴw` for complex white noise `w` with parts of unit variance.
function _adjoint_noise_gain(acq_data::AcquisitionInfo, 𝒜)
    m = _measurement(acq_data.kspace_data)
    w = _unit_noise(m, Random.Xoshiro(NOISE_PROBE_SEED))
    # Zero-filled samples (partial Fourier, an asymmetric echo) carry no noise. A sample is zero
    # filled when it is zero in every coil: with noise of about one ADC unit, a measured sample of
    # one coil is often exactly zero.
    _zero_unmeasured!(unname(w), unname(m), _kspace_coil_index(acq_data))
    z = vec(unname(𝒜' * w))
    sub = Array(view(z, _subsample_indices(length(z))))
    parts = Float64[]
    for v in sub
        iszero(real(v)) || push!(parts, abs(real(v)))
        iszero(imag(v)) || push!(parts, abs(imag(v)))
    end
    isempty(parts) && return 0.0
    return _gaussian_std_from_mad(parts)
end

_zero_unmeasured!(w::ArrayPartition, m::ArrayPartition, c::Int) =
    foreach((wp, mp) -> _zero_unmeasured!(wp, mp, c), w.x, m.x)
function _zero_unmeasured!(w::AbstractArray, m::AbstractArray, c::Int)
    unmeasured = c == 0 ? iszero.(m) : all(iszero, m; dims = c)
    w .= ifelse.(unmeasured, zero(eltype(w)), w)
    return w
end

# Position of the coil axis in the k-space array (the same in every part of a partitioned one), `0`
# when there is none.
function _kspace_coil_index(acq::AcquisitionInfo)
    _direct_coil_dim(acq) == 0 && return 0
    c = _kspace_coil_dim(acq)
    return c isa Symbol ? Int(findfirst(==(c), dimnames(acq.kspace_data))) : c
end

# Fixed, so that the factor is a deterministic function of the acquisition.
const NOISE_PROBE_SEED = 0x0000006e6f697365

function _unit_noise(m, rng)
    w = similar(m)
    _fill_unit_noise!(unname(w), rng)
    return w
end

_fill_unit_noise!(w::ArrayPartition, rng) = foreach(p -> _fill_unit_noise!(p, rng), w.x)
function _fill_unit_noise!(w::AbstractArray{T}, rng) where {T}
    # `randn` of a complex type has parts of variance 1/2.
    host = T <: Complex ? randn(rng, T, size(w)) .* sqrt(real(T)(2)) : randn(rng, T, size(w))
    copyto!(w, host)
    return w
end

# The subsample the quantile rules read: at most `SCALING_SUBSAMPLE` elements at a prime stride
# that does not divide the length. A stride sharing a factor with an axis aliases with it and
# samples a few planes of the grid (on a 128³ volume, stride 32 visits four readout positions and
# put the 99th percentile 40 % high); a prime that divides none of the axes visits every residue of
# every axis.
const SCALING_SUBSAMPLE = 2^18

_subsample_indices(n::Int) = 1:(n <= SCALING_SUBSAMPLE ? 1 : _coprime_prime_stride(cld(n, SCALING_SUBSAMPLE), n)):n

# The smallest odd prime at least `k` that does not divide `n`.
function _coprime_prime_stride(k::Int, n::Int)
    p = max(3, isodd(k) ? k : k + 1)
    while !_is_odd_prime(p) || n % p == 0
        p += 2
    end
    return p
end

function _is_odd_prime(p::Int)
    for d in 3:2:isqrt(p)
        p % d == 0 && return false
    end
    return true
end

# The median of |z| for a standard normal z, Φ⁻¹(3/4): a median absolute deviation divided by it
# estimates the standard deviation of zero-mean Gaussian samples (Donoho and Johnstone 1994).
const GAUSSIAN_MAD = sqrt(2) * erfinv(0.5)

# Estimate of the standard deviation of zero-mean Gaussian samples from their absolute values
# `abs_parts`, which is reordered.
_gaussian_std_from_mad(abs_parts::AbstractVector) = _quantile_select!(abs_parts, 0.5) / GAUSSIAN_MAD

# The same estimate for samples rounded to integers, as k-space stored by an integer ADC is: their
# median is an integer, which biases the median absolute deviation by up to half a unit. A Gaussian
# of standard deviation σ rounded to integers has |x| ≤ k with probability c(k) = erf((k + 1/2) / (σ√2)),
# which is solved for σ at the k whose fraction is closest to one half. `abs_parts` holds both parts
# of every sample that is not exactly zero, so the observed fractions are (c(k) − c(0)²) / (1 − c(0)²);
# their value at k = 0, c(0) / (1 + c(0)), gives c(0) and with it every c(k). NaN when the noise is
# below the rounding step, where more than half of the parts are zero.
function _gaussian_std_from_integers(abs_parts::AbstractVector)
    n = length(abs_parts)
    sorted = sort!(abs_parts)
    observed(k) = searchsortedlast(sorted, k) / n
    o0 = observed(0)
    c0 = o0 / (1 - o0)
    c0 < 1 || return NaN
    c(k) = observed(k) * (1 - c0^2) + c0^2
    # c is nondecreasing and is one at the largest part: the k closest to one half is the first k
    # with c(k) ≥ 1/2 or, preferred on a tie, the first k of the step below it. Bisection keeps the
    # cost independent of the size of the parts.
    lo, hi = 0, Int(sorted[end])
    while lo < hi
        mid = (lo + hi) ÷ 2
        c(mid) >= 1 // 2 ? (hi = mid) : (lo = mid + 1)
    end
    k = hi
    if hi > 0
        below = searchsortedlast(sorted, hi - 1)
        lo = below == 0 ? 0 : Int(sorted[below])
        abs(c(lo) - 1 // 2) <= abs(c(hi) - 1 // 2) && (k = lo)
    end
    c(k) < 1 || return NaN
    return (k + 1 // 2) / (sqrt(2) * erfinv(c(k)))
end

# `|x|` at the subsample indices, on the CPU.
function _abs_subsample(x₀)
    x = vec(unname(x₀))
    return convert(Array, abs.(view(x, _subsample_indices(length(x)))))
end

# `quantile(v, p)` (Statistics' default definition, linear interpolation between order statistics)
# by selecting the two order statistics it interpolates, which is linear in `length(v)`, instead of
# sorting the range between the smallest and largest `p` asked for. `v` is reordered.
function _quantile_select!(v::AbstractVector, p::Real)
    n = length(v)
    n == 1 && return v[1]
    h = fma(n, p, oftype(p, 1 - p))
    j = clamp(trunc(Int, h), 1, n - 1)
    γ = clamp(h - j, 0, 1)
    a, b = partialsort!(v, j:(j + 1))
    return (isfinite(a) && isfinite(b) && a ≈ b) ? a + γ * (b - a) : (1 - γ) * a + γ * b
end
