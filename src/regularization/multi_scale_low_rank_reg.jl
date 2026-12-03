"""
    MultiScaleLowRank(λ; block_sizes, time_dim = nothing, coil_dim = :coil, weights = nothing, shift = :none, rng = Random.default_rng())

Create a multi-scale locally low-rank regularization: the block-wise nuclear norm of
[`LocallyLowRank`](@ref) at several block sizes, combined by the proximal average of the per-scale
terms (see [`ProximalAverage`](@ref)).

# Arguments
- `λ`: a non-negative scalar (the same weight at every scale) or a vector with one entry per scale.
- `block_sizes`: one block size per scale, each an `Integer` or a tuple as for
  [`LocallyLowRank`](@ref); a geometric progression such as `(4, 8, 16)` is usual.
- `weights`: the convex weights of the proximal average, one per scale, non-negative and summing
  to 1. Default uniform. Unlike a per-scale `λ`, which sets the threshold within a scale, they bias
  the average between scales.
- `time_dim`, `coil_dim`, `shift`, `rng`: as for [`LocallyLowRank`](@ref), applied to every scale.

# Notes
- The proximal average approximates the sum of the per-scale penalties: the reported objective is
  their weighted average, and the minimizer is that of the proximal average. With one scale and
  weight 1 the term is [`LocallyLowRank`](@ref).
- Ong & Lustig's multiscale low-rank model (BART `-R M`) instead splits the image into one component
  per scale; build it with one [`Component`](@ref) per scale, each carrying a `LocallyLowRank`.
- Each iteration costs one SVD per block per scale.
- Ong & Lustig, *Beyond low rank + sparse: Multiscale low rank matrix decomposition*,
  IEEE J Sel Top Signal Process 2016.

# Examples
```julia
reg = MultiScaleLowRank(1e-2; block_sizes = (4, 8, 16))
reg = MultiScaleLowRank([1e-2, 2e-2]; block_sizes = (4, (8, 8)), weights = [0.25, 0.75], shift = :random)
```
"""
struct MultiScaleLowRank{T, B, D, C, W, RNG} <: Regularization
    λ::T
    block_sizes::B
    time_dim::D
    coil_dim::C
    weights::W
    shift::Symbol
    rng::RNG
    function MultiScaleLowRank(
            λ::T; block_sizes::B, time_dim::D = nothing, coil_dim::C = :coil, weights::W = nothing,
            shift::Symbol = :none, rng::RNG = Random.default_rng()
        ) where {T, B, D, C, W, RNG}
        @argcheck λ isa Real || λ isa AbstractVector{<:Real} "MultiScaleLowRank requires λ to be a scalar or a vector of reals, one per scale"
        _check_λ(λ, "MultiScaleLowRank")
        @argcheck !isempty(block_sizes) "block_sizes must contain at least one scale"
        if λ isa AbstractVector
            @argcheck length(λ) == length(block_sizes) "one λ is required per scale when λ is a vector, got $(length(λ)) for $(length(block_sizes)) scales"
        end
        for block_size in block_sizes
            @argcheck block_size isa Integer || block_size isa Tuple{Vararg{Integer}} "every entry of block_sizes must be an Integer or a tuple of Integers"
            @argcheck all(block_size .> 0) "block sizes must be positive"
        end
        if weights !== nothing
            @argcheck length(weights) == length(block_sizes) "one weight is required per scale"
            @argcheck all(>=(0), weights) "MultiScaleLowRank: weights must be non-negative, got $(repr(weights))"
            @argcheck sum(weights) ≈ 1 "MultiScaleLowRank: weights must sum to 1, got $(sum(weights))"
        end
        @argcheck shift in (:none, :fixed, :random) "shift must be :none, :fixed or :random, got :$shift"
        _check_dim_spec(time_dim, "time_dim")
        _check_dim_spec(coil_dim, "coil_dim")
        return new{T, B, D, C, W, RNG}(λ, block_sizes, time_dim, coil_dim, weights, shift, rng)
    end
end

get_operator(::MultiScaleLowRank, x::AbstractArray; threaded::Bool = true) = identity_operator(x)

function get_affected_dims(reg::MultiScaleLowRank, image_dims)
    # As for LocallyLowRank, the blocks couple every dimension up to and including the temporal one.
    return image_dims[1:get_time_dim(reg.time_dim, image_dims)]
end

# Each scale is a nuclear norm, homogeneous of degree 1, and so is their average: λ scales linearly
# (elementwise when λ is a per-scale vector).
function scale_regularization(reg::MultiScaleLowRank, factor::Real)
    return MultiScaleLowRank(
        reg.λ .* factor;
        block_sizes = reg.block_sizes, time_dim = reg.time_dim, coil_dim = reg.coil_dim,
        weights = reg.weights, shift = reg.shift, rng = reg.rng
    )
end

function bind_dimensions(reg::MultiScaleLowRank, image_dims)
    return MultiScaleLowRank(
        reg.λ;
        block_sizes = reg.block_sizes,
        time_dim = get_time_dim(reg.time_dim, image_dims),
        coil_dim = _resolve_coil_dim(reg.coil_dim, image_dims),
        weights = reg.weights,
        shift = reg.shift,
        rng = reg.rng,
    )
end

function _mslr_weights(reg::MultiScaleLowRank, ::Type{R}) where {R <: Real}
    n = length(reg.block_sizes)
    reg.weights === nothing && return fill(R(1 / n), n)
    return R.(collect(reg.weights))
end

# One λ per scale: a scalar `reg.λ` is the same threshold at every scale, a vector is used as given.
function _mslr_lambdas(reg::MultiScaleLowRank, ::Type{R}) where {R <: Real}
    reg.λ isa AbstractVector && return R.(collect(reg.λ))
    return fill(R(reg.λ), length(reg.block_sizes))
end

function materialize(reg::MultiScaleLowRank, x::Variable{T}; threaded::Bool) where {T}
    x_val = ~x
    dims = dims_of(x_val)
    time_dim = get_time_dim(reg.time_dim, dims)
    @argcheck time_dim > 1 "MultiScaleLowRank needs at least one spatial dimension before the temporal one"
    spatial_size = NTuple{time_dim - 1, Int}(size(x_val)[1:(time_dim - 1)])
    num_batch = prod(size(x_val)[(time_dim + 1):end]; init = 1)
    λs = _mslr_lambdas(reg, real(T))
    coil_dim = _resolve_coil_dim(reg.coil_dim, dims)
    scales = Tuple(
        BlockNuclearNorm(
            λ_j, _llr_block_size(block_size, spatial_size, coil_dim),
            spatial_size, size(x_val, time_dim), num_batch;
            threaded, shift = reg.shift, rng = copy(reg.rng)
        ) for (λ_j, block_size) in zip(λs, reg.block_sizes)
    )
    f = ProximalAverage(scales, _mslr_weights(reg, real(T)))
    op = get_operator(reg, x_val; threaded)
    scale_repr = join((@sprintf("%g@%s", λ_j, string(s.block_size)) for (λ_j, s) in zip(λs, scales)), ", ")
    repr = @sprintf "avg_{(λ,b) ∈ {%s}} ∑ λ ⋅ ‖𝓧_b(%s)‖_*" scale_repr get_name(x)
    return StructuredOptimization.Term(1, f, op * x, repr)
end
