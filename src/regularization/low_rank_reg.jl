"""
    LowRank(λ; time_dim = nothing)
    LowRank(; max_rank, time_dim = nothing)

Low-rank regularization of a dynamic series, on the Casorati matrix `𝓧` formed by unfolding the
image along its temporal dimension: every dimension before `time_dim` becomes the rows, `time_dim`
the columns, and the dimensions after it are batch dimensions, each with a matrix of its own.

Exactly one of `λ` and `max_rank` is given:

- `LowRank(λ)` is the penalty `λ‖𝓧‖_*`, the nuclear norm (the sum of the singular values of `𝓧`).
  Its proximal operator soft-thresholds the singular values.
- `LowRank(; max_rank)` is the constraint `rank(𝓧) ≤ max_rank`. Its proximal operator keeps the
  `max_rank` largest singular values. The constraint does not depend on the intensity of the
  data, so scaling leaves it unchanged.

# Arguments
- `λ`: regularization weight.
- `max_rank`: largest rank allowed, a positive integer.
- `time_dim`: the temporal dimension, an `Integer` index or a `Symbol` name. By default the
  dimension named `:time` of a named image.
"""
struct LowRank{T, D} <: Regularization
    λ::T
    max_rank::Union{Nothing, Int}
    time_dim::D
    function LowRank(λ = nothing; max_rank::Union{Nothing, Integer} = nothing, time_dim = nothing)
        @argcheck (λ === nothing) != (max_rank === nothing) "LowRank requires exactly one of `λ` (penalty) or `max_rank` (constraint), got λ=$(repr(λ)), max_rank=$(repr(max_rank))"
        max_rank === nothing || @argcheck max_rank > 0 "max_rank must be positive"
        _check_dim_spec(time_dim, "time_dim")
        return new{typeof(λ), typeof(time_dim)}(λ, max_rank === nothing ? nothing : Int(max_rank), time_dim)
    end
end

# The constraint form: no `λ`.
const _RankConstraint = LowRank{Nothing}

function get_operator(reg::LowRank, x::AbstractArray; threaded::Bool = true)
    dims = dims_of(x)
    affected_dims = 1:get_time_dim(reg.time_dim, dims)
    batch_dims = (length(affected_dims) + 1):ndims(x)
    @argcheck length(batch_dims) >= 0 "Input variable must have at least as many dimensions as affected_dims"
    if isempty(batch_dims)
        ℰ = Eye(unname(x))
    else
        x_view = @view x[fill(:, length(affected_dims))..., (ones(Int, length(batch_dims))...)]
        ℰ = Eye(unname(x_view))
    end
    ℛ = Reshape(ℰ, prod(size(x)[affected_dims[1:(end - 1)]]), size(x)[affected_dims[end]]) # Collapse all but time_dim
    if !isempty(batch_dims)
        ℛ = BatchOp(ℛ, size(x)[(length(affected_dims) + 1):end]; threaded)
    end
    if x isa NamedDimsArray
        transformed_dimnames = (:space, dimnames(x, affected_dims[end]))
        if !isempty(batch_dims)
            transformed_dimnames = (transformed_dimnames..., dimnames(x)[(length(affected_dims) + 1):end]...)
        end
        ℛ = NamedDimsOp{dimnames(x), transformed_dimnames}(ℛ)
    end
    return ℛ
end

function materialize(reg::LowRank, x::Variable{T}; threaded::Bool) where {T}
    R = real(T)
    λ = R.(reg.λ)
    op = get_operator(reg, ~x; threaded)
    repr = if reg.λ isa AbstractArray
        "λ ⋅ ‖Γ .* (ℛ * $(get_name(x)))‖_*"
    else
        @sprintf "%g ⋅ ‖ℛ * %s‖_*" λ get_name(x)
    end
    return StructuredOptimization.Term(1, _per_casorati(NuclearNorm(λ), op), op * x, repr)
end

function materialize(reg::_RankConstraint, x::Variable{T}; threaded::Bool) where {T}
    op = get_operator(reg, ~x; threaded)
    repr = @sprintf "rank(ℛ * %s) ≤ %d" get_name(x) reg.max_rank
    return StructuredOptimization.Term(1, _per_casorati(IndBallRank(reg.max_rank), op), op * x, repr)
end

"""
    _per_casorati(f, op)

`f` (a function of one Casorati matrix) applied to every Casorati matrix in the codomain of `op`.
Without batch dimensions the codomain is the single `(space, time)` matrix and `f` is returned as
is. With batch dimensions it is `(space, time, batch...)`, and the penalty is the sum of `f` over
the `(space, time)` slices -- one matrix per batch index, as the docstring promises -- rather than
`f` of the whole array, which neither the nuclear norm nor the rank ball defines.
"""
function _per_casorati(f, op)
    sz = size(op, 1)
    length(sz) == 2 && return f
    slices = Tuple((:, :, Tuple(I)...) for I in CartesianIndices(sz[3:end]))
    return ProximalOperators.SlicedSeparableSum(f, slices)
end

function get_affected_dims(reg::LowRank, image_dims)
    # get_time_dim returns an index; return the corresponding entries of image_dims so
    # that named dimensions stay Symbols (needed for task-splitting setdiff).
    time_dim = get_time_dim(reg.time_dim, image_dims)
    return image_dims[1:time_dim]
end

# Nuclear norm is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::LowRank, factor::Real) = LowRank(reg.λ .* factor; time_dim = reg.time_dim)
# Rank constraints are scale-invariant (rank(factor * X) == rank(X)); no correction needed.
scale_regularization(reg::_RankConstraint, factor::Real) = reg

bind_dimensions(reg::LowRank, image_dims) =
    LowRank(reg.λ; max_rank = reg.max_rank, time_dim = get_time_dim(reg.time_dim, image_dims))
