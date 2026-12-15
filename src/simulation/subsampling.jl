"""
    Subsampling

Abstract supertype of the Cartesian sampling schemes [`create_sampling_pattern`](@ref) draws
patterns from: [`UniformRandomSampling`](@ref), [`VariableDensitySampling`](@ref),
[`PoissonDiskSampling`](@ref), [`RegularLatticeSampling`](@ref) and
[`PartialFourierSampling`](@ref).

A new random scheme is a subtype with the fields `acceleration` and `center_fraction` and a
method `Ristretto.construct_weights(s, dims)` returning nonnegative sampling weights of size
`dims`: `create_sampling_pattern` fully samples the center band and draws the remaining
`prod(dims) / acceleration` positions without replacement, with probability proportional to the
weights. A scheme that draws its pattern another way instead defines
`Ristretto._create_sampling_pattern(s, dims, center_region, rng)`, returning a `Bool` mask of size
`dims` (`center_region` is a tuple of index ranges to sample fully, or `nothing`), together with
a `center_fraction` field. Both functions are internal and may change.
"""
abstract type Subsampling end

"""
    UniformRandomSampling(acceleration; center_fraction = 0.1) <: Subsampling

Uniform random sampling: a fully sampled center band holding the fraction `center_fraction` of
the k-space positions, and the rest drawn with equal probability, `1/acceleration` of all positions
in total. Requires `acceleration >= 1` and `0 <= center_fraction < 1`.
"""
struct UniformRandomSampling <: Subsampling
    acceleration::Float64
    center_fraction::Float64
    function UniformRandomSampling(acceleration; center_fraction = 0.1)
        @argcheck 1 <= acceleration "Acceleration factor must be >= 1"
        @argcheck 0 <= center_fraction < 1 "Center fraction must be in [0, 1)"
        return new(acceleration, center_fraction)
    end
end

"""
    VariableDensityDistribution

Abstract supertype of the sampling densities of [`VariableDensitySampling`](@ref):
[`GaussianDistribution`](@ref) and [`PolynomialDistribution`](@ref).
"""
abstract type VariableDensityDistribution end
"""
    GaussianDistribution(std = 1/3) <: VariableDensityDistribution

Gaussian sampling density `W(r) = exp(-r² / (2 std²))`, with `r` the distance from the k-space
center normalized to 1 at the edge of each axis. `std` must be positive.
"""
struct GaussianDistribution <: VariableDensityDistribution
    std::Float64
    function GaussianDistribution(std = 1 / 3)
        @argcheck 0 < std "Standard deviation must be positive"
        return new(std)
    end
end

"""
    PolynomialDistribution(p = 4) <: VariableDensityDistribution

Polynomial sampling density `W(r) = (1 - r)^p`, with `r` the normalized distance from the k-space
center, clamped to 1. `p` must be positive.
"""
struct PolynomialDistribution <: VariableDensityDistribution
    p::Float64
    function PolynomialDistribution(p = 4)
        @argcheck 0 < p "Polynomial exponent must be positive"
        return new(p)
    end
end

"""
    VariableDensitySampling(distribution::VariableDensityDistribution, acceleration; center_fraction = 0.1) <: Subsampling

Variable-density random sampling: a fully sampled center band holding the fraction
`center_fraction` of the k-space positions, and the rest drawn with probability proportional to
`distribution` ([`GaussianDistribution`](@ref) or [`PolynomialDistribution`](@ref)),
`1/acceleration` of all positions in total. Requires `acceleration >= 1` and
`0 <= center_fraction < 1`.
"""
struct VariableDensitySampling{D <: VariableDensityDistribution} <: Subsampling
    distribution::D
    acceleration::Float64
    center_fraction::Float64
    function VariableDensitySampling(distribution::D, acceleration::Real; center_fraction::Real = 0.1) where {D <: VariableDensityDistribution}
        @argcheck 1 <= acceleration "Acceleration factor must be >= 1"
        @argcheck 0 <= center_fraction < 1 "Center fraction must be in [0, 1)"
        return new{D}(distribution, acceleration, center_fraction)
    end
end

"""
    PoissonDiskSampling(acceleration; center_fraction = 0.1) <: Subsampling

Poisson-disk sampling of a 2D plane: a fully sampled center band holding the fraction
`center_fraction` of the positions, and the rest placed by dart throwing at a minimum distance from
each other, up to `1/acceleration` of all positions in total (fewer when the throws run out).
[`create_sampling_pattern`](@ref) accepts it for 2D `dims` with `subsample_freq_encoding = true`,
or 3D `dims` with `subsample_freq_encoding = false` (a ky–kz pattern). Requires `acceleration >= 1`
and `0 <= center_fraction < 1`.
"""
struct PoissonDiskSampling <: Subsampling
    acceleration::Float64
    center_fraction::Float64
    function PoissonDiskSampling(acceleration::Real; center_fraction::Real = 0.1)
        @argcheck 1 <= acceleration "Acceleration factor must be >= 1"
        @argcheck 0 <= center_fraction < 1 "Center fraction must be in [0, 1)"
        return new(acceleration, center_fraction)
    end
end

"""
    RegularLatticeSampling(acceleration::Real; center_fraction = 0.0) <: Subsampling

Regular (equispaced) undersampling: every `acceleration`-th phase encode, starting with the first,
plus an optional fully sampled autocalibration (ACS) band in the center. The pattern is
deterministic.

- `acceleration` must be a whole number `>= 1`. Over two subsampled dimensions (a 3D acquisition)
  it is factored into one stride per dimension, as close to equal as its divisors allow: `4`
  becomes 2×2, `3` becomes 3×1.
- `center_fraction` (in `[0, 1)`) is the fraction of k-space positions in the ACS band. The default
  `0` gives a pure lattice; GRAPPA and SPIRiT need a nonzero value to calibrate on. The ACS band
  adds samples on top of the lattice, so the net acceleration is then below `acceleration`.

For partial Fourier, use [`PartialFourierSampling`](@ref).
"""
struct RegularLatticeSampling <: Subsampling
    acceleration::Float64
    center_fraction::Float64
    function RegularLatticeSampling(acceleration::Real; center_fraction::Real = 0.0)
        @argcheck 1 <= acceleration "Acceleration factor must be >= 1"
        @argcheck isinteger(acceleration) "Regular lattice sampling acquires every R-th line, so the acceleration factor must be a whole number; got $acceleration"
        @argcheck 0 <= center_fraction < 1 "Center fraction must be in [0, 1)"
        return new(acceleration, center_fraction)
    end
end

"""
    PartialFourierSampling(fraction::Real) <: Subsampling

Partial-Fourier truncation: every phase encode of the first `fraction` of the last subsampled
dimension is acquired, and nothing past it. `fraction` must be in `(0.5, 1]`, so that the acquired
band covers the k-space center. The net acceleration is `1 / fraction`.

See also [`create_sampling_pattern`](@ref), [`Homodyne`](@ref), [`POCS`](@ref).
"""
struct PartialFourierSampling <: Subsampling
    partial_fourier::Float64
    function PartialFourierSampling(fraction::Real)
        @argcheck 0.5 < fraction <= 1 "Partial Fourier fraction must be in (0.5, 1] for the acquired band to cover the k-space center, got $fraction"
        return new(fraction)
    end
end

"""
    _center_fraction(subsampling::Subsampling) -> Float64

The fraction of k-space every generator keeps fully sampled in the center. All but
[`PartialFourierSampling`](@ref) carry it as a field; partial Fourier has no calibration band, so
its center band is empty.
"""
_center_fraction(subsampling::Subsampling) = subsampling.center_fraction
_center_fraction(::PartialFourierSampling) = 0.0

"""
    _systematic_strides(R::Int, ndims::Int) -> NTuple{ndims, Int}

Factor a total acceleration `R` into one stride per subsampled dimension, each factor as close to
`R^(1/ndims)` as the divisors of `R` allow. Only the divisors are candidates, so the strides
multiply back to exactly `R` (a 3 spread over two dimensions stays 3×1 rather than becoming a
non-integer stride).
"""
function _systematic_strides(R::Int, n::Int)
    n == 1 && return (R,)
    target = R^(1 / n)
    divisors = [d for d in 1:R if R % d == 0]
    _, best = findmin(d -> abs(d - target), divisors)
    d = divisors[best]
    return (d, _systematic_strides(R ÷ d, n - 1)...)
end

function _create_sampling_pattern(subsampling::RegularLatticeSampling, dims, center_region, ::AbstractRNG)
    mask = falses(dims)
    strides = _systematic_strides(round(Int, subsampling.acceleration), length(dims))
    mask[ntuple(i -> 1:strides[i]:dims[i], length(dims))...] .= true
    if !isnothing(center_region)
        mask[center_region...] .= true
    end
    return mask
end

function _create_sampling_pattern(subsampling::PartialFourierSampling, dims, center_region, ::AbstractRNG)
    mask = falses(dims)
    # The acquired band is the first `partial_fourier` of the last dimension, fully sampled.
    last_acquired = round(Int, subsampling.partial_fourier * dims[end])
    selectdim(mask, length(dims), 1:last_acquired) .= true
    return mask
end

"""
    create_sampling_pattern(subsampling::Subsampling, dims; subsample_freq_encoding = false,
                            number_of_trials = 5, rng = Random.default_rng())

Draw a Cartesian sampling pattern from `subsampling` for k-space of size `dims` (a 2- or 3-tuple).

By default the frequency-encoding (first) dimension is fully sampled: the pattern is drawn over
`dims[2:end]` and returned as `(:, mask)`, ready to be the `subsampling` of
[`AcquisitionInfo`](@ref). With `subsample_freq_encoding = true` every dimension is subsampled and
a `Bool` mask of size `dims` is returned.

`number_of_trials` patterns are drawn and the one whose point spread function has the lowest
sidelobe-to-peak ratio is kept; the deterministic schemes and [`PoissonDiskSampling`](@ref) draw
one. Every random draw comes from `rng`, so a seeded generator reproduces the pattern.
[`to_displayable_mask`](@ref) converts either return form into a full-size mask.

# Examples

```julia
using Random: Xoshiro
pattern = create_sampling_pattern(RegularLatticeSampling(2; center_fraction = 0.1), (64, 64))  # (:, ky_mask)
ksp = rand(ComplexF32, 64, count(pattern[2]))       # the acquired lines only
acq = AcquisitionInfo(ksp; subsampling = pattern, image_size = (64, 64))
mask = create_sampling_pattern(PoissonDiskSampling(4), (64, 64); subsample_freq_encoding = true, rng = Xoshiro(1))
```
"""
create_sampling_pattern(subsampling::Subsampling, dims::Tuple{Vararg{Integer}}; kwargs...) =
    create_sampling_pattern(subsampling, map(Int, dims); kwargs...)

function create_sampling_pattern(
        subsampling::Subsampling, dims::NTuple{N, Int}; subsample_freq_encoding::Bool = false,
        number_of_trials::Integer = 5, rng::AbstractRNG = Random.default_rng(),
    ) where {N}
    @argcheck N == 2 || N == 3 "Only 2D and 3D sampling patterns are supported"
    @argcheck number_of_trials >= 1 "number_of_trials must be at least 1, got $number_of_trials"
    if subsampling isa PoissonDiskSampling
        @argcheck (N == 2 && subsample_freq_encoding) || (N == 3 && !subsample_freq_encoding) "PoissonDiskSampling draws a 2D pattern: pass 2D dims with subsample_freq_encoding = true, or 3D dims with subsample_freq_encoding = false (got dims $dims, subsample_freq_encoding = $subsample_freq_encoding)"
        number_of_trials = 1
    elseif subsampling isa Union{RegularLatticeSampling, PartialFourierSampling}
        # Deterministic: every trial would return the same pattern.
        number_of_trials = 1
    end
    if !subsample_freq_encoding
        dims = dims[2:end]
    end
    center_region = get_fully_sampled_region(dims, _center_fraction(subsampling))
    if number_of_trials == 1
        mask = _create_sampling_pattern(subsampling, dims, center_region, rng)
    else
        best_mask = nothing
        best_sidelobe_ratio = Inf
        for _ in 1:number_of_trials
            mask = _create_sampling_pattern(subsampling, dims, center_region, rng)
            sidelobe_ratio = get_sidelobe_to_peak_ratio(mask)
            if sidelobe_ratio < best_sidelobe_ratio
                best_sidelobe_ratio = sidelobe_ratio
                best_mask = mask
            end
        end
        mask = best_mask
    end
    if subsample_freq_encoding
        return mask
    else
        return (:, mask)
    end
end

function _create_sampling_pattern(subsampling::Subsampling, dims, center_region, rng::AbstractRNG)
    W = construct_weights(subsampling, dims)
    mask = falses(dims)
    num_samples = round(Int, prod(dims) / subsampling.acceleration)
    if !isnothing(center_region)
        mask[center_region...] .= true
        W[center_region...] .= 0
        num_samples -= prod(map(length, center_region))
    end
    num_samples = max(num_samples, 0) # the center region may already exceed the sample budget
    _weighted_sample_without_replacement!(mask, rng, W, num_samples)
    return mask
end

# Sets `k` distinct entries of `mask`, drawn with probabilities proportional to `weights` (an
# array of the same size), using Efraimidis and Spirakis' A-ExpJ algorithm ("Weighted random
# sampling with a reservoir", Inf. Process. Lett. 97(5), 2006, doi:10.1016/j.ipl.2005.11.003).
# Each positive weight w gets the key w / E with E ~ Exp(1); the k largest keys are kept in a
# min-heap, and exponential jumps skip the entries that cannot enter it. The random stream is
# consumed as `StatsBase.sample(rng, a, ProbabilityWeights(vec(weights)), k; replace = false)`
# consumes it, so a seeded `rng` draws the same pattern.
function _weighted_sample_without_replacement!(mask, rng::AbstractRNG, weights, k::Integer)
    axes(mask) == axes(weights) ||
        throw(DimensionMismatch("mask and weights must match: $(axes(mask)) vs $(axes(weights))"))
    k > 0 || return mask
    w_all = vec(weights)
    isfinite(sum(w_all)) || throw(ArgumentError("only finite weights are supported"))
    heap = Vector{Pair{Float64, Int}}(undef, k) # key => linear index, smallest key on top
    count = 0
    position = firstindex(w_all) - 1
    for i in eachindex(w_all)
        position = i
        w = w_all[i]
        w < 0 && throw(ArgumentError("negative weight $w at index $i"))
        if w > 0
            count += 1
            heap[count] = w / randexp(rng) => i
        end
        count >= k && break
    end
    count < k && throw(DimensionMismatch("weights must have at least $k strictly positive entries (got $count)"))
    for i in (k ÷ 2):-1:1
        _sift_down!(heap, i)
    end
    threshold = first(heap[1])
    X = threshold * randexp(rng)
    for i in (position + 1):lastindex(w_all)
        w = w_all[i]
        w < 0 && throw(ArgumentError("negative weight $w at index $i"))
        w > 0 || continue
        X -= w
        X <= 0 || continue
        t = exp(-w / threshold)
        heap[1] = -w / log(t + rand(rng) * (1 - t)) => i
        _sift_down!(heap, 1)
        threshold = first(heap[1])
        X = threshold * randexp(rng)
    end
    mask_entries = vec(mask) # shares memory with `mask`, entries in the order of `w_all`
    for (_, i) in heap
        mask_entries[i] = true
    end
    return mask
end

# Restores the min-heap order of `heap` below position `i`.
function _sift_down!(heap, i)
    n = length(heap)
    while true
        smallest = i
        left, right = 2i, 2i + 1
        left <= n && isless(heap[left], heap[smallest]) && (smallest = left)
        right <= n && isless(heap[right], heap[smallest]) && (smallest = right)
        smallest == i && return heap
        heap[i], heap[smallest] = heap[smallest], heap[i]
        i = smallest
    end
end

function _create_sampling_pattern(subsampling::PoissonDiskSampling, dims, center_region, rng::AbstractRNG)
    mask = falses(dims)
    num_samples = round(Int, prod(dims) / subsampling.acceleration)
    if !isnothing(center_region)
        mask[center_region...] .= true
        num_samples -= prod(map(length, center_region))
    end
    if num_samples <= 0 # the center region may already exceed the sample budget
        return mask
    end
    # Simple dart throwing algorithm for Poisson disk sampling
    min_dist = sqrt(prod(dims) / num_samples) / 2
    points = CartesianIndex[]
    attempts = 0
    max_attempts = num_samples * 10
    while length(points) < num_samples && attempts < max_attempts
        candidate = CartesianIndex(rand(rng, 1:dims[1]), rand(rng, 1:dims[2]))
        if !mask[candidate] && all(p -> norm(Tuple(p) .- Tuple(candidate)) >= min_dist, points)
            push!(points, candidate)
            mask[candidate] = true
        end
        attempts += 1
    end
    return mask
end

"""
    _phase_encode_mask(keep::AbstractVector{Bool}, nsamples::Int) -> BitMatrix

The `(:, keep)` sampling-pattern form spelled out as a dense mask: every readout sample of the
phase encodes `keep` selects. Its own function so that the selector's concrete type is available
here.
"""
function _phase_encode_mask(keep::AbstractVector{Bool}, nsamples::Int)
    # `reshape(keep, 1, length(keep))`, not `reshape(keep, 1, :)`: the colon form goes through
    # `_reshape_uncolon`, whose result the compiler gives up on (`::Any`), which turns the fill
    # below into a runtime dispatch.
    mask = falses(nsamples, length(keep))
    mask .= reshape(keep, 1, length(keep))
    return mask
end

"""
    to_displayable_mask(pattern, dims)

Convert a sampling pattern into a `Bool` mask of size `dims` for display. Accepted forms:

- a `Bool` mask of size `dims` (returned as is), alone or in a one-element tuple;
- `(:, mask)`, the form [`create_sampling_pattern`](@ref) returns, with `mask` of size `dims[2:end]`;
- `(mask, sz)` in 3D, a kx–ky `Bool` matrix and a kz selector (`:` or a vector);
- a per-axis tuple with one selector per dimension of `dims`: `:`, a `Bool` vector, or an index
  vector or range, e.g. `(:, [1, 3, 5])`;
- a single index vector or range, alone or in a one-element tuple, of linear indices or
  `CartesianIndex`es into an array of size `dims`;
- `:` alone or in a one-element tuple, every sample.

Other patterns, such as per-frame arrays of patterns, throw an `ArgumentError`.
"""
to_displayable_mask(pattern, dims::Tuple{Vararg{Integer}}) = to_displayable_mask(pattern, map(Int, dims))

function to_displayable_mask(pattern, dims::NTuple{N, Int}) where {N}
    _check_one_based("the sampling pattern", pattern)
    return _displayable_mask(_normalize_subsampling(pattern), dims)
end

# `(:, keep)` says "every readout sample, the phase encodes `keep` selects", which is a statement
# about a 2D array.
function _displayable_mask(pattern::Tuple{Colon, AbstractVector{Bool}}, dims::NTuple{N, Int}) where {N}
    N == 2 || throw(ArgumentError("the `(:, mask)` pattern form describes a 2D acquisition, got dims $dims"))
    # `_phase_encode_mask` is a function barrier specialized on the selector's own type.
    return _phase_encode_mask(last(pattern), dims[1])
end

# `(:, mask)` with a ky–kz mask: every readout sample of the phase encodes it selects.
function _displayable_mask(pattern::Tuple{Colon, AbstractArray{Bool}}, dims::NTuple{N, Int}) where {N}
    phase_mask = last(pattern)
    size(phase_mask) == dims[2:end] || throw(ArgumentError("the `(:, mask)` pattern needs a mask of size $(dims[2:end]) for dims $dims, got $(size(phase_mask))"))
    return repeat(reshape(phase_mask, 1, size(phase_mask)...), dims[1])
end

# `(kx–ky mask, kz selector)`: the mask on every selected partition.
function _displayable_mask(pattern::Tuple{AbstractMatrix{Bool}, Union{Colon, AbstractVector}}, dims::NTuple{N, Int}) where {N}
    N == 3 || throw(ArgumentError("the `(mask, selector)` pattern form describes a 3D acquisition, got dims $dims"))
    xy_mask = first(pattern)
    size(xy_mask) == dims[1:2] || throw(ArgumentError("the `(mask, selector)` pattern needs a mask of size $(dims[1:2]) for dims $dims, got $(size(xy_mask))"))
    return xy_mask .& reshape(_axis_keep(last(pattern), dims[3]), 1, 1, dims[3])
end

_displayable_mask(pattern::Tuple{AbstractArray{Bool}}, ::NTuple{N, Int}) where {N} = first(pattern)
# A one-element Bool vector is a mask, not a per-axis selector.
_displayable_mask(pattern::Tuple{AbstractVector{Bool}}, ::NTuple{N, Int}) where {N} = first(pattern)
_displayable_mask(pattern::AbstractArray{Bool}, ::NTuple{N, Int}) where {N} = pattern

# One selector per axis, as the subsampling operator indexes the full k-space with it.
function _displayable_mask(pattern::Tuple{Vararg{Union{Colon, AbstractVector}}}, dims::NTuple{N, Int}) where {N}
    length(pattern) == N || throw(ArgumentError("a per-axis pattern needs one selector per dimension of $dims, got $(length(pattern))"))
    return _per_axis_mask(pattern, dims)
end

# One selector indexes the k-space array as a whole: linear or Cartesian indices of the samples.
function _displayable_mask(pattern::Tuple{AbstractVector{<:Union{Integer, CartesianIndex}}}, dims::NTuple{N, Int}) where {N}
    mask = falses(dims)
    mask[only(pattern)] .= true
    return mask
end
_displayable_mask(::Tuple{Colon}, dims::NTuple{N, Int}) where {N} = trues(dims)

_displayable_mask(pattern, ::NTuple{N, Int}) where {N} = throw(ArgumentError("Unsupported pattern format: $(typeof(pattern))"))

# Each selector becomes a Bool vector over its axis, and the mask is their outer AND — written without a
# logically indexed view, whose `fill!`/broadcast JET reports as a runtime dispatch.
@noinline function _per_axis_mask(pattern::Tuple, dims::NTuple{N, Int}) where {N}
    keep = ntuple(d -> _axis_keep(pattern[d], dims[d]), Val(N))
    mask = falses(dims)
    for I in CartesianIndices(dims)
        mask[I] = all(d -> keep[d][I[d]], 1:N)
    end
    return mask
end

_axis_keep(::Colon, n::Int) = trues(n)
_axis_keep(selector::AbstractVector{Bool}, ::Int) = BitVector(selector)
function _axis_keep(selector::AbstractVector, n::Int)
    keep = falses(n)
    for i in selector
        keep[i] = true
    end
    return keep
end

construct_weights(::UniformRandomSampling, dims) = ones(Float64, dims)
function construct_weights(subsampling::VariableDensitySampling{GaussianDistribution}, dims)
    centers = _dc_index.(dims)
    W = ones(Float64, dims)
    for I in CartesianIndices(dims)
        dist2 = sum(((Tuple(I) .- centers) ./ (0.5 .* dims)) .^ 2)
        W[I] = exp(-0.5 * dist2 / subsampling.distribution.std^2)
    end
    center_region = get_fully_sampled_region(dims, subsampling.center_fraction)
    if !isnothing(center_region)
        W[center_region...] .= 1
    end
    return W
end

function construct_weights(subsampling::VariableDensitySampling{PolynomialDistribution}, dims)
    centers = _dc_index.(dims)
    W = ones(Float64, dims)
    for I in CartesianIndices(dims)
        # The corners of the grid lie beyond distance 1; clamp so `(1 - dist)^p` never goes
        # negative for an odd exponent `p`.
        dist = min(sqrt(sum(((Tuple(I) .- centers) ./ (0.5 .* dims)) .^ 2)), 1.0)
        W[I] = (1 - dist)^subsampling.distribution.p
    end
    center_region = get_fully_sampled_region(dims, subsampling.center_fraction)
    if !isnothing(center_region)
        W[center_region...] .= 1
    end
    return W
end

# The index of the k-space center (DC) along an axis of length `d` in centered (fftshifted) order.
_dc_index(d::Integer) = d ÷ 2 + 1

# The fully sampled center band: about `center_fraction` of the samples, as one run of lines per
# axis around the DC index (`n ÷ 2` lines below it, the rest above), clipped to the axis.
function get_fully_sampled_region(dims, center_fraction)
    if center_fraction == 0
        return nothing
    end
    width = (prod(dims) * center_fraction)^(1 / length(dims))
    return ntuple(length(dims)) do i
        d = dims[i]
        n = clamp(round(Int, width), 1, d)
        start = clamp(_dc_index(d) - n ÷ 2, 1, d - n + 1)
        start:(start + n - 1)
    end
end

function get_sidelobe_to_peak_ratio(mask)
    psf = ifft(mask .* 1.0)
    return maximum(abs, @view(psf[2:end])) / abs(psf[1])
end
