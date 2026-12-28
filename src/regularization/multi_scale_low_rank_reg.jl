"""
    MultiScaleLowRank(λ; block_sizes, row_dims = nothing, column_dim = nothing, coil_dim = :coil, weights = nothing, shift = :none, rng = Random.default_rng())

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
- `row_dims`, `column_dim`, `coil_dim`, `shift`, `rng`: as for [`LocallyLowRank`](@ref), applied to
  every scale.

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
reg = MultiScaleLowRank(1.2; block_sizes = (4, 8, 16))
reg = MultiScaleLowRank([1.0, 2.0]; block_sizes = (4, (8, 8)), weights = [0.25, 0.75], shift = :random)
```
"""
struct MultiScaleLowRank{T, B, R, D, C, W, RNG} <: Regularization
    λ::T
    block_sizes::B
    row_dims::R
    column_dim::D
    coil_dim::C
    weights::W
    shift::Symbol
    rng::RNG
    function MultiScaleLowRank(
            λ::T; block_sizes::B, row_dims::R = nothing, column_dim::D = nothing, coil_dim::C = :coil,
            weights::W = nothing, shift::Symbol = :none, rng::RNG = Random.default_rng()
        ) where {T, B, R, D, C, W, RNG}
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
        _check_casorati_dims(row_dims, column_dim, "MultiScaleLowRank")
        _check_dim_spec(coil_dim, "coil_dim")
        return new{T, B, R, D, C, W, RNG}(λ, block_sizes, row_dims, column_dim, coil_dim, weights, shift, rng)
    end
end

_with_fields(reg::MultiScaleLowRank; λ = reg.λ, row_dims = reg.row_dims, column_dim = reg.column_dim, coil_dim = reg.coil_dim) =
    MultiScaleLowRank(
    λ; block_sizes = reg.block_sizes, row_dims, column_dim, coil_dim,
    weights = reg.weights, shift = reg.shift, rng = reg.rng
)

# Each scale is a nuclear norm, homogeneous of degree 1, and so is their average: λ scales linearly
# (elementwise when λ is a per-scale vector).
scale_regularization(reg::MultiScaleLowRank, factor::Real) = _with_fields(reg; λ = reg.λ .* factor)

# The Casorati terms share how they find their dimensions; they differ in the coil axis.
const _BlockLowRank = Union{LocallyLowRank, MultiScaleLowRank}
const _CasoratiTerm = Union{LowRank, _BlockLowRank}

_row_coil(reg::_BlockLowRank, image_dims) = _resolve_coil_dim(reg.coil_dim, image_dims)

function get_operator(reg::_BlockLowRank, x::AbstractArray; threaded::Bool = true)
    _, perm = _casorati_layout(reg, dims_of(x))
    return _permute_operator(x, perm)
end

function get_affected_dims(reg::_CasoratiTerm, image_dims)
    rows, column = _casorati_dims(reg, image_dims)
    return image_dims[sort!([rows; column])]
end

default_spatial_dims(reg::_CasoratiTerm, n::Int) = reg.row_dims === nothing ? _with_fields(reg; row_dims = n) : reg

function bind_dimensions(reg::LowRank, image_dims)
    rows, column = _casorati_dims(reg, image_dims)
    return _with_fields(reg; row_dims = Tuple(rows), column_dim = column)
end

function bind_dimensions(reg::_BlockLowRank, image_dims)
    rows, column = _casorati_dims(reg, image_dims)
    return _with_fields(reg; row_dims = Tuple(rows), column_dim = column, coil_dim = _row_coil(reg, image_dims))
end

# A number of leading dimensions stays: the rows are never dropped.
_shift_row_dims(row_dims, dropped) = row_dims isa Tuple ? map(d -> _shift_dim(d, dropped), row_dims) : row_dims

function _drop_dims(reg::LowRank, dropped)
    return _with_fields(
        reg; row_dims = _shift_row_dims(reg.row_dims, dropped), column_dim = _shift_dim(reg.column_dim, dropped)
    )
end

function _drop_dims(reg::_BlockLowRank, dropped)
    return _with_fields(
        reg; row_dims = _shift_row_dims(reg.row_dims, dropped), column_dim = _shift_dim(reg.column_dim, dropped),
        coil_dim = _shift_dim(reg.coil_dim, dropped),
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
    spatial_size, coil, num_frames, num_batch = _block_layout(reg, x_val)
    λs = _mslr_lambdas(reg, real(T))
    scales = Tuple(
        BlockNuclearNorm(
            λ_j, _llr_block_size(block_size, spatial_size, coil),
            spatial_size, num_frames, num_batch;
            threaded, shift = reg.shift, rng = copy(reg.rng)
        ) for (λ_j, block_size) in zip(λs, reg.block_sizes)
    )
    f = ProximalAverage(scales, _mslr_weights(reg, real(T)))
    op = get_operator(reg, x_val; threaded)
    scale_repr = join((@sprintf("%g@%s", λ_j, string(s.block_size)) for (λ_j, s) in zip(λs, scales)), ", ")
    repr = @sprintf "avg_{(λ,b) ∈ {%s}} ∑ λ ⋅ ‖𝓧_b(%s)‖_*" scale_repr get_name(x)
    return StructuredOptimization.Term(1, f, op * x, repr)
end
