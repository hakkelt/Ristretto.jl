"""
    HankelLowRankProx{RANK, R, H, A, W, K}(λ, max_rank, H, invmult, nbatch, threaded, w, keep)

Proximable function behind `StructuredLowRank(; structure = :c)`, applied to the multi-channel
k-space variable `(grid..., channels, batch)` directly. `RANK = true` is the rank constraint
`rank(𝓗 kᵦ) ≤ max_rank` (a non-convex indicator), `RANK = false` the penalty `λ‖𝓗 kᵦ‖_*` (convex).

Each proximal evaluation is one Cadzow step per batch slab `kᵦ`: lift into the block-Hankel matrix
`M = 𝓗 kᵦ`, low-rank it (hard rank truncation or singular-value soft thresholding), and de-Hankelize
with the multiplicity-weighted adjoint `kᵦ ← (𝓗ᴴ M̂) .* invmult`, `invmult = 1 ./ diag(𝓗ᴴ𝓗)`, a left
inverse of `𝓗`.

With an ALOHA weight `w` the lift is `𝓗(w ⊙ kᵦ)` and `invmult = conj(w) ./ (|w|² ⊙ mult)`. Samples where
`w` vanishes are not constrained by the weighted term; `keep` marks them, and the prox leaves them
unchanged.
"""
struct HankelLowRankProx{RANK, R <: Real, H <: Hankel, A <: AbstractArray, W, K}
    λ::R
    max_rank::Int
    H::H
    invmult::A          # size (gridsize..., nchannels); 1 ./ diag(𝓗ᴴ𝓗), or conj(w) ./ (|w|² ⊙ mult)
    nbatch::Int
    threaded::Bool
    w::W                # nothing, or the ALOHA transform-domain weight on the k-space grid
    keep::K             # nothing, or `true` where `w` vanishes and the prox is the identity
end

ProximalCore.is_convex(::Type{<:HankelLowRankProx{false}}) = true
ProximalCore.is_convex(::Type{<:HankelLowRankProx{true}}) = false
ProximalCore.is_positively_homogeneous(::Type{<:HankelLowRankProx}) = true
ProximalCore.is_smooth(::Type{<:HankelLowRankProx}) = false
ProximalCore.is_separable(::Type{<:HankelLowRankProx}) = false

_hlrp_slab_size(f::HankelLowRankProx) = (f.H.gridsize..., f.H.nchannels)

# Relative tolerance for deciding whether a lifted slab is numerically of rank ≤ max_rank.
# Matches `ProximalOperators.IndBallRank`, so the constraint form of `StructuredLowRank` and
# `LowRank(; max_rank)` call a matrix low-rank by the same yardstick.
const _HANKEL_RANK_RTOL = 1.0e-7

function (f::HankelLowRankProx{RANK})(x) where {RANK}
    xr = reshape(x, _hlrp_slab_size(f)..., f.nbatch)
    R = real(eltype(x))
    value = R(0)
    for b in 1:f.nbatch
        σ = _to_host(svdvals!(f.H * _hlrp_lift(f.w, selectdim(xr, ndims(xr), b))))
        if RANK
            # Indicator of {k : rank(𝓗 k) ≤ max_rank}: 0 inside the set, Inf outside. The
            # Cadzow prox below is a projection of the *lifted* matrix, not of `k` itself
            # (a truncated matrix is generally not in the range of 𝓗), so an iterate is
            # normally infeasible and this correctly reports Inf. That is what makes the
            # constraint form a heuristic — see the warning in `StructuredLowRank`.
            length(σ) <= f.max_rank && continue
            # An all-zero slab has rank 0.
            (iszero(σ[1]) || σ[f.max_rank + 1] / σ[1] <= R(_HANKEL_RANK_RTOL)) || return R(Inf)
        else
            value += sum(σ)
        end
    end
    return f.λ * value
end

function ProximalCore.prox!(y, f::HankelLowRankProx{RANK}, x, gamma) where {RANK}
    slab = _hlrp_slab_size(f)
    xr = reshape(x, slab..., f.nbatch)
    yr = reshape(y, slab..., f.nbatch)
    R = real(eltype(x))
    threshold = RANK ? R(0) : R(f.λ * gamma)
    partial = zeros(R, f.nbatch)
    if f.threaded
        @budgeted_threads for b in 1:f.nbatch
            partial[b] = _hlrp_prox_slab!(yr, xr, f, b, threshold, Val(RANK))
        end
    else
        for b in 1:f.nbatch
            partial[b] = _hlrp_prox_slab!(yr, xr, f, b, threshold, Val(RANK))
        end
    end
    # The constraint form is an indicator: its value at the projected point is 0.
    return RANK ? R(0) : f.λ * sum(partial)
end

# The ALOHA lift `w ⊙ k` for one slab, always as a fresh array: the prox reuses it as the scratch
# its adjoint writes into, so it must not alias the input. `nothing` is the unweighted
# SAKE / LORAKS-C case, which is the only one that has to pay a copy for that.
_hlrp_lift(::Nothing, xb) = copy(xb)
_hlrp_lift(w, xb) = w .* xb

# The de-Hankelized slab `buffer .* invmult`. `keep` marks the samples the weighted term does not
# constrain (`w == 0`), where the prox is the identity rather than zero. `yb` may be `xb` itself
# (an in-place prox), so `xb` is read in the same broadcast that writes `yb`.
_hlrp_store!(yb, buffer, invmult, xb, ::Nothing) = (@. yb = buffer * invmult)
_hlrp_store!(yb, buffer, invmult, xb, keep) = (@. yb = buffer * invmult + keep * xb)

function _hlrp_prox_slab!(yr, xr, f::HankelLowRankProx, b::Int, threshold, ::Val{RANK}) where {RANK}
    xb = selectdim(xr, ndims(xr), b)
    buffer = _hlrp_lift(f.w, xb)
    M = f.H * buffer
    nucval = _svd_shrink!(M, threshold, f.max_rank, Val(RANK))
    yb = selectdim(yr, ndims(yr), b)
    # `buffer` is scratch of the slab's shape in both cases -- but it is overwritten here, which
    # is why the store below reads `xb` (the input slab), not `buffer`.
    mul!(buffer, f.H', M)
    _hlrp_store!(yb, buffer, f.invmult, xb, f.keep)
    return nucval
end

"""
    StructuredLowRank(λ; window, structure = :c, weights = nothing, batch_dims = nothing, kspace_center = nothing)
    StructuredLowRank(; max_rank, window, structure = :c, weights = nothing, batch_dims = nothing, kspace_center = nothing)

Create a calibrationless structured low-rank k-space regularization (SAKE, LORAKS, ALOHA). The
multi-channel k-space is lifted into a structured matrix built from every sliding window of size
`window` over the encoding dimensions, with the channels stacked as extra columns, and low rank of
that matrix is promoted. It needs no sensitivity maps and no calibration region. Exactly one of `λ`
and `max_rank` is given; both or neither is an `ArgumentError`.

The optimization variable is the k-space itself, laid out `(encoding dims..., coil, batch...)` with
`N = length(window)` encoding dimensions: pair the term with `signal_model = KSpaceToImage(...)`. A
named k-space must have its `:coil` axis at position `N + 1`. `structure = :c` needs that axis;
`:s` and `:g` also accept a single-channel k-space with `N` dimensions.

# Arguments
- `λ`: penalty form `λ‖𝓗 k‖_*`, the nuclear norm of the lifted matrix (LORAKS). Convex.
- `max_rank`: constraint form `rank(𝓗 k) ≤ max_rank` (SAKE), imposed by a Cadzow truncation.
- `window`: the window size, a 2- or 3-tuple such as `(5, 5)` or `(4, 4, 4)`; it must fit the grid.
- `structure`: the lifted matrix.
  - `:c` (default): the block-Hankel C matrix, low rank for limited image support and, with several
    channels, through the coil relations GRAPPA and SPIRiT also use.
  - `:s`: the LORAKS S matrix, which also reads k-space reflected about DC and is low rank for a
    smoothly varying image phase. It applies to single-channel data too.
  - `:g`: the LORAKS G matrix, a weaker phase constraint than `:s`, low rank only when the
    support is also limited.
  `:s` and `:g` are real matrices with twice the rows and columns of the C matrix, so their
  proximal operator costs more.
- `kspace_center`: the array index of the DC sample per encoding dimension, used by `:s` and `:g`
  to reflect k-space. Default `N ÷ 2 + 1` per dimension.
- `weights`: ALOHA transform-domain weighting, `structure = :c` only. `nothing` (default) is the
  unweighted term; otherwise the lift is applied to `w ⊙ k` for each weight `w`, and the terms are
  combined by a [`ProximalAverage`](@ref) together with the unweighted one for the built-in models.
  - `:tv`: one first-difference weight per encoding dimension.
  - `:wavelet`: first differences at step 1 and 2 per dimension (the first two Haar detail bands).
  - an array on the k-space grid, or a tuple or vector of such arrays.
  The built-in models assume DC at `N ÷ 2 + 1`; pass arrays when it sits elsewhere.
- `batch_dims`: dimension names solved independently (e.g. `:time`), not coupled by the lift. Names
  match only the dimensions of a named k-space.

!!! warning "The `max_rank` form is non-convex"
    The rank projection acts on the lifted matrix, not on `k`, so a splitting algorithm (`ADMM`,
    `DouglasRachford`) on it is a heuristic without a convergence guarantee, and its result depends
    on the initial estimate. The `λ` form is convex.

# Notes
- Each iteration costs one SVD of a `prod(gridsize .- window .+ 1) × (prod(window) * ncoils)` matrix
  per slab and per weight, so keep `window` small.
- `:s` and `:g` reflect k-space about DC modulo the grid, the exact conjugate symmetry of the DFT.
- To combine coil and phase constraints as P-LORAKS does, add a `:c` and an `:s` term with their
  own `λ`.

# References
- Shin et al., *Calibrationless parallel imaging reconstruction based on structured low-rank matrix
  completion*, Magn Reson Med 2014: the `max_rank` form.
- Haldar, *Low-rank modeling of local k-space neighborhoods (LORAKS) for constrained MRI*, IEEE TMI
  2014: the `λ` form and the S and G matrices.
- Haldar & Zhuo, *P-LORAKS: Low-rank modeling of local k-space neighborhoods with parallel imaging
  data*, Magn Reson Med 2016: the channel-stacked matrices.
- Jin, Lee & Ye, *A general framework for compressed sensing and parallel MRI using annihilating
  filter based low-rank Hankel matrix*, IEEE TCI 2016: ALOHA, the `weights` argument.
"""
struct StructuredLowRank{T, N, W} <: Regularization
    λ::Union{T, Nothing}
    max_rank::Union{Int, Nothing}
    window::NTuple{N, Int}
    structure::Symbol
    weights::W
    batch_dims::Union{Nothing, Tuple}
    kspace_center::Union{Nothing, NTuple{N, Int}}
    function StructuredLowRank(
            λ::Union{Real, Nothing} = nothing; max_rank::Union{Integer, Nothing} = nothing,
            window, structure::Symbol = :c, weights = nothing, batch_dims = nothing,
            kspace_center = nothing,
        )
        @argcheck (λ === nothing) != (max_rank === nothing) "StructuredLowRank requires exactly one of `λ` or `max_rank` (they are mutually exclusive), got λ=$(repr(λ)), max_rank=$(repr(max_rank))"
        λ !== nothing && @argcheck λ >= 0 "λ must be non-negative"
        max_rank !== nothing && @argcheck max_rank > 0 "max_rank must be positive"
        @argcheck structure in _SLR_STRUCTURES "structure must be one of $_SLR_STRUCTURES, got :$structure"
        @argcheck length(window) in (2, 3) "window must be a 2- or 3-tuple"
        @argcheck all(window .> 0) "window sizes must be positive"
        # ALOHA's weighting is a statement about the block-Hankel lift of `w ⊙ k`; the S- and
        # G-matrices already read both sides of k-space and have no weighted form in the
        # literature.
        @argcheck (weights === nothing || structure === :c) "`weights` (ALOHA) applies to structure = :c only, got :$structure"
        _check_slr_weights(weights, length(window))
        bd = batch_dims === nothing ? nothing : Tuple(batch_dims)
        bd === nothing || @argcheck all(d -> d isa Symbol, bd) "batch_dims must name dimensions with Symbols, got $(repr(batch_dims))"
        T = λ === nothing ? Float64 : typeof(λ)
        w = NTuple{length(window), Int}(window)
        center = kspace_center === nothing ? nothing : NTuple{length(window), Int}(kspace_center)
        center === nothing || @argcheck all(center .> 0) "kspace_center indices must be positive"
        return new{T, length(window), typeof(weights)}(
            λ, max_rank === nothing ? nothing : Int(max_rank), w, structure, weights, bd, center
        )
    end
end

const _SLR_STRUCTURES = (:c, :s, :g)

const _SLR_WEIGHT_MODELS = (:tv, :wavelet)

_check_slr_weights(::Nothing, ::Int) = nothing
function _check_slr_weights(weights::Symbol, ::Int)
    return @argcheck weights in _SLR_WEIGHT_MODELS "weights must be one of $(_SLR_WEIGHT_MODELS), an array on the k-space grid, or a collection of such arrays, got :$weights"
end
function _check_slr_weights(weights::AbstractArray{<:Number}, N::Int)
    return @argcheck ndims(weights) == N "a weight array must have one dimension per k-space encoding dimension ($N), got $(ndims(weights))"
end
function _check_slr_weights(weights, N::Int)
    @argcheck weights isa Union{Tuple, AbstractVector} "weights must be nothing, one of $(_SLR_WEIGHT_MODELS), an array on the k-space grid, or a collection of such arrays"
    @argcheck !isempty(weights) "a weight collection must contain at least one weight"
    for w in weights
        @argcheck w isa AbstractArray{<:Number} "every entry of a weight collection must be an array"
        _check_slr_weights(w, N)
    end
    return nothing
end

# The prox acts on the k-space variable itself; the block-Hankel lift lives inside it.
get_operator(::StructuredLowRank, x::AbstractArray; threaded::Bool = true) = identity_operator(x)

# The Hankel embedding couples every k-space encoding sample and every coil, so only
# explicitly declared batch dims stay separable when the problem is split into tasks.
function get_affected_dims(reg::StructuredLowRank, image_dims)
    reg.batch_dims === nothing && return Tuple(image_dims)
    return Tuple(d for d in image_dims if !(d in reg.batch_dims))
end

# The best penalty for the nuclear norm of a lifted k-space matrix is orders of magnitude smaller
# than for sparsity terms.
_admm_start_penalty(::StructuredLowRank) = 0.01

# The nuclear norm is homogeneous of degree 1, so λ scales linearly. A rank constraint is
# scale-invariant (rank(factor * M) == rank(M)), so it needs no correction.
function scale_regularization(reg::StructuredLowRank, factor::Real)
    reg.λ === nothing && return reg
    return StructuredLowRank(
        reg.λ * factor; window = reg.window, structure = reg.structure,
        weights = reg.weights, batch_dims = reg.batch_dims, kspace_center = reg.kspace_center,
    )
end

# A named k-space must carry its coil axis right after the encoding dimensions the window spans;
# the lift takes dimension `N + 1` as the channels whatever its name.
function bind_dimensions(reg::StructuredLowRank{T, N}, image_dims) where {T, N}
    if first(image_dims) isa Symbol && length(image_dims) > N
        @argcheck image_dims[N + 1] === :coil "StructuredLowRank with a $N-dimensional window expects the coil axis :coil at position $(N + 1) of the k-space, got $(Tuple(image_dims))"
    end
    return reg
end

function _slr_geometry(reg::StructuredLowRank{T0, N}, x_val; min_dims::Int = N + 1) where {T0, N}
    @argcheck ndims(x_val) >= min_dims "StructuredLowRank(; structure = :$(reg.structure)) needs at least $min_dims dims (k-space grid$(min_dims > N ? " + channels" : "")), got $(ndims(x_val))"
    gridsize = NTuple{N, Int}(size(x_val)[1:N])
    @argcheck all(reg.window .<= gridsize) "window $(reg.window) exceeds the k-space grid size $gridsize"
    nchannels = size(x_val, N + 1)
    nbatch = prod(size(x_val)[(N + 2):end]; init = 1)
    return gridsize, nchannels, nbatch
end

function _build_hankel_prox(reg::StructuredLowRank{T0, N}, x_val, ::Type{T}) where {T0, N, T}
    gridsize, nchannels, nbatch = _slr_geometry(reg, x_val)
    H = Hankel(T, gridsize, reg.window; nchannels, channels = true, array_type = _array_type_of(x_val))
    invmult = _to_storage_of(x_val, one(real(T)) ./ real(T).(_to_host(AbstractOperators.diag_AcA(H))))
    return H, invmult, nbatch
end

"""
    _slr_difference_weight(T, gridsize, d, h)

The DFT symbol `w(k) = 1 - exp(-2πi h k / N)` of the finite difference `x[n] - x[n - h]` along
dimension `d`, on the centered k-space grid (DC at `N ÷ 2 + 1`): the annihilating filter ALOHA
weights the Hankel lift with. `h = 1` is the total-variation model, `h = 2ˢ⁻¹` the Haar detail band
of scale `s`. The result is shaped `(1, …, n, …, 1, 1)`, singleton on every other encoding dimension
and on the channel axis, and broadcasts to the full grid.
"""
function _slr_difference_weight(::Type{T}, gridsize::NTuple{N, Int}, d::Int, h::Int) where {T, N}
    n = gridsize[d]
    line = [one(T) - cispi(T(-2 * h * (i - 1 - n ÷ 2) // n)) for i in 1:n]
    return reshape(line, ntuple(i -> i == d ? n : 1, N)..., 1)
end

_slr_reshape_weight(::Type{T}, w::AbstractArray, gridsize::NTuple{N, Int}) where {T, N} =
    reshape(T.(w), (gridsize..., 1))

# The ALOHA weights as concrete arrays on the k-space grid. `nothing` keeps the unweighted
# SAKE / LORAKS-C term; anything else yields one weighted term per entry, combined by
# `ProximalAverage` in `materialize` exactly as `MultiScaleLowRank` combines its scales.
_slr_weights(::StructuredLowRank{T0, N0, Nothing}, ::NTuple{N, Int}, ::Type{T}) where {T0, N0, N, T} = nothing
function _slr_weights(reg::StructuredLowRank, gridsize::NTuple{N, Int}, ::Type{T}) where {N, T}
    reg.weights isa Symbol || return Tuple(_slr_reshape_weight(T, w, gridsize) for w in _slr_weight_collection(reg.weights))
    steps = reg.weights === :tv ? (1,) : (1, 2)
    @argcheck all(gridsize .> maximum(steps)) "the k-space grid $gridsize is too small for the :$(reg.weights) weight model"
    # The first entry is the approximation band -- an all-ones weight, i.e. the plain unweighted
    # LORAKS-C term. It is part of the model, not a hedge: a difference weight vanishes at DC, so
    # the detail bands alone say nothing about the low frequencies that carry most of the energy,
    # and a pyramid without its approximation band reconstructs measurably worse than plain
    # LORAKS-C. The detail bands are what ALOHA adds on top.
    return (
        fill(one(T), ntuple(_ -> 1, N)..., 1),
        (_slr_difference_weight(T, gridsize, d, h) for d in 1:N for h in steps)...,
    )
end

_slr_weight_collection(w::AbstractArray{<:Number}) = (w,)
_slr_weight_collection(w) = Tuple(w)

# `(𝓗∘diag(w))ᴴ(𝓗∘diag(w)) = diag(|w|² ⊙ mult)`, so the least-squares de-Hankelization factor is
# `conj(w) ./ (|w|² ⊙ mult)`. Where `w` vanishes the weighted term says nothing about that sample,
# so the factor is zero and `keep` hands the sample through unchanged.
function _slr_weighted_factors(w, invmult, ::Type{T}) where {T}
    R = real(T)
    w2 = abs2.(w)
    tol = R(eps(R)) * maximum(w2)
    live = w2 .> tol
    factor = @. ifelse(live, conj(w) * invmult / ifelse(live, w2, one(R)), zero(T))
    # Real, not complex: it multiplies a complex slab in `_hlrp_store!` either way, and a
    # separable `w` keeps its singleton axes here, so the mask stays as small as the weight.
    keep = R.(.!live)
    return factor, keep
end

function _hankel_low_rank_prox(::Val{RANK}, λ, max_rank, H, invmult, nbatch, threaded, w, keep) where {RANK}
    return HankelLowRankProx{RANK, typeof(λ), typeof(H), typeof(invmult), typeof(w), typeof(keep)}(
        λ, max_rank, H, invmult, nbatch, threaded, w, keep
    )
end

function materialize(reg::StructuredLowRank, x::Variable{T}; threaded::Bool) where {T}
    reg.structure === :c || return _materialize_loraks(reg, x; threaded)
    H, invmult, nbatch = _build_hankel_prox(reg, ~x, T)
    op = get_operator(reg, ~x; threaded)
    R = real(T)
    penalty = reg.λ !== nothing
    λ = penalty ? R(reg.λ) : one(R)
    max_rank = penalty ? 0 : reg.max_rank
    form = Val(!penalty)
    ws = _to_storage_of(~x, _slr_weights(reg, H.gridsize, T))
    if ws === nothing
        f = _hankel_low_rank_prox(form, λ, max_rank, H, invmult, nbatch, threaded, nothing, nothing)
        repr = penalty ?
            (@sprintf "%g ⋅ ‖𝓗 * %s‖_*" λ get_name(x)) :
            (@sprintf "rank(𝓗 * %s) ≤ %d" get_name(x) max_rank)
    else
        fs = Tuple(
            begin
                factor, keep = _slr_weighted_factors(w, invmult, T)
                _hankel_low_rank_prox(form, λ, max_rank, H, factor, nbatch, threaded, w, keep)
            end for w in ws
        )
        # Explicit `R` weights rather than `ProximalAverage(fs...)`: that constructor's uniform
        # weights are `Float64`, which would widen a `Float32` term's objective value.
        f = length(fs) == 1 ? fs[1] : ProximalAverage(fs, fill(R(1 / length(fs)), length(fs)))
        model = reg.weights isa Symbol ? ":$(reg.weights)" : "custom"
        repr = penalty ?
            (@sprintf "avg_{w ∈ %s} %g ⋅ ‖𝓗(w ⊙ %s)‖_*" model λ get_name(x)) :
            (@sprintf "avg_{w ∈ %s} rank(𝓗(w ⊙ %s)) ≤ %d" model get_name(x) max_rank)
    end
    return StructuredOptimization.Term(1, f, op * x, repr)
end

function _loraks_low_rank_prox(
        ::Val{RANK}, ::Val{STRUCT}, λ, max_rank, lift, invmult, nbatch, threaded
    ) where {RANK, STRUCT}
    return LoraksLowRankProx{RANK, STRUCT, typeof(λ), typeof(lift), typeof(invmult)}(
        λ, max_rank, lift, invmult, nbatch, threaded
    )
end

# The phase-constrained LORAKS structures (`:s`, `:g`). Same Cadzow pipeline as the C matrix
# above, with `LoraksLift` in place of the block-Hankel lift and a real SVD.
function _materialize_loraks(reg::StructuredLowRank{T0, N}, x::Variable{T}; threaded::Bool) where {T0, N, T}
    # The phase constraints say something about a single channel too -- that is LORAKS' point --
    # so a k-space array with no coil axis is accepted here, unlike the C matrix, whose
    # multi-channel form is what makes it a parallel-imaging prior.
    gridsize, nchannels, nbatch = _slr_geometry(reg, ~x; min_dims = N)
    form = Val(reg.structure)
    lift = LoraksLift(gridsize, reg.window, nchannels, reg.structure; center = reg.kspace_center)
    R = real(T)
    invmult = _to_storage_of(~x, one(R) ./ _loraks_multiplicity(R, lift, form))
    penalty = reg.λ !== nothing
    λ = penalty ? R(reg.λ) : one(R)
    max_rank = penalty ? 0 : reg.max_rank
    f = _loraks_low_rank_prox(
        Val(!penalty), form, λ, max_rank, lift, invmult, nbatch, threaded
    )
    sym = reg.structure === :s ? "𝓢" : "𝓖"
    repr = penalty ?
        (@sprintf "%g ⋅ ‖%s %s‖_*" λ sym get_name(x)) :
        (@sprintf "rank(%s %s) ≤ %d" sym get_name(x) max_rank)
    op = get_operator(reg, ~x; threaded)
    return StructuredOptimization.Term(1, f, op * x, repr)
end
