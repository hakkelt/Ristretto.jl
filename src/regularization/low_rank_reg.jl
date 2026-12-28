"""
    LowRank(λ; row_dims = nothing, column_dim = nothing)
    LowRank(; max_rank, row_dims = nothing, column_dim = nothing)

Low-rank regularization of a dynamic series, on the Casorati matrix `𝓧` whose rows are the voxels
spanned by `row_dims` and whose columns are the frames along `column_dim`. Every other dimension
is a batch dimension: each of its indices has a Casorati matrix of its own, and `reconstruct` can
solve them as separate tasks.

Exactly one of `λ` and `max_rank` is given:

- `LowRank(λ)` is the penalty `λ‖𝓧‖_*`, the nuclear norm (the sum of the singular values of `𝓧`).
  Its proximal operator soft-thresholds the singular values.
- `LowRank(; max_rank)` is the constraint `rank(𝓧) ≤ max_rank`. Its proximal operator keeps the
  `max_rank` largest singular values. The constraint does not depend on the intensity of the
  data, so scaling leaves it unchanged.

# Arguments
- `λ`: regularization weight, a non-negative scalar.
- `max_rank`: largest rank allowed, a positive integer.
- `row_dims`: the dimensions that form the rows: a number `n` for the `n` leading dimensions, or
  a tuple of dimension names or indices. By default, in `reconstruct`, the spatial dimensions the
  acquisition encodes (2 or 3); applied to an image directly, every dimension before
  `column_dim`. Listing a further dimension, such as `(:x, :y, :echo)`, gives one joint matrix
  across that dimension.
- `column_dim`: the dimension that forms the columns, an `Integer` index or a `Symbol` name. By
  default the dimension named `:time` of a named image.

Rows and column may be any dimensions of the image: when they are not the leading ones in this order,
the image is permuted for the term.
"""
struct LowRank{T, R, C} <: Regularization
    λ::T
    max_rank::Union{Nothing, Int}
    row_dims::R
    column_dim::C
    function LowRank(λ = nothing; max_rank::Union{Nothing, Integer} = nothing, row_dims = nothing, column_dim = nothing)
        @argcheck (λ === nothing) != (max_rank === nothing) "LowRank requires exactly one of `λ` (penalty) or `max_rank` (constraint), got λ=$(repr(λ)), max_rank=$(repr(max_rank))"
        λ === nothing || _check_λ(λ, "LowRank"; scalar = true)
        max_rank === nothing || @argcheck max_rank > 0 "max_rank must be positive"
        _check_casorati_dims(row_dims, column_dim, "LowRank")
        return new{typeof(λ), typeof(row_dims), typeof(column_dim)}(
            λ, max_rank === nothing ? nothing : Int(max_rank), row_dims, column_dim
        )
    end
end

# The constraint form: no `λ`.
const _RankConstraint = LowRank{Nothing}

# The Casorati unfolding shared by `LowRank`, `LocallyLowRank` and `MultiScaleLowRank`: the
# `row_dims` of the image form the rows, `column_dim` the columns.

function _check_casorati_dims(row_dims, column_dim, name)
    _check_dim_spec(column_dim, "column_dim")
    row_dims === nothing && return nothing
    if row_dims isa Integer
        @argcheck row_dims > 0 "$name: `row_dims` must be positive when it is a number, got $row_dims"
        return nothing
    end
    @argcheck row_dims isa Tuple && !isempty(row_dims) &&
        (all(d -> d isa Symbol, row_dims) || all(d -> d isa Integer && d > 0, row_dims)) "$name: `row_dims` must be nothing, a positive number, or a non-empty tuple of dimension names or positive indices, got $(repr(row_dims))"
    @argcheck allunique(row_dims) "$name: `row_dims` lists a dimension twice: $(repr(row_dims))"
    @argcheck !(column_dim in row_dims) "$name: `column_dim = $(repr(column_dim))` is also among `row_dims = $(repr(row_dims))`"
    return nothing
end

# Sorted indices of the row dimensions. `nothing` stands for every dimension before `column`.
function _resolve_row_dims(row_dims, image_dims, column::Int, name)
    row_dims === nothing && return collect(1:(column - 1))
    if row_dims isa Integer
        @argcheck row_dims <= length(image_dims) "$name: `row_dims = $row_dims` exceeds the $(length(image_dims)) dimensions of the image"
        return collect(1:Int(row_dims))
    end
    return sort!([_resolve_dim(d, image_dims, "$name: row_dims entry") for d in row_dims])
end

# The row and column indices of a Casorati term, the rows sorted. A coil axis before the column joins
# the rows of the block-wise terms (`_row_coil`).
function _casorati_dims(reg, image_dims)
    name = nameof(typeof(reg))
    column = get_time_dim(reg.column_dim, image_dims, "$name: column_dim")
    rows = _resolve_row_dims(reg.row_dims, image_dims, column, name)
    coil = _row_coil(reg, image_dims)
    if coil isa Integer && coil < column && !(coil in rows)
        rows = sort!(push!(rows, coil))
    end
    return rows, column
end

# Index of the coil axis a term stacks into its rows, or `nothing`.
_row_coil(::LowRank, image_dims) = nothing

# The number `k` of row dimensions, and the permutation of the image dimensions that puts the rows
# first, then the column, then the batch dimensions.
function _casorati_layout(reg, image_dims)
    rows, column = _casorati_dims(reg, image_dims)
    batch = setdiff(eachindex(image_dims), rows, column)
    return length(rows), (rows..., column, batch...)
end

# Permutes the dimensions of `x`; the identity operator when `perm` leaves them in place.
function _permute_operator(x::AbstractArray, perm::Tuple)
    issorted(perm) && return identity_operator(x)
    op = PermuteDims(eltype(x), size(x), perm; array_type = _array_type_of(x))
    x isa NamedDimsArray || return op
    return NamedDimsOp{dimnames(x), map(d -> dimnames(x, d), perm)}(op)
end

function get_operator(reg::LowRank, x::AbstractArray; threaded::Bool = true)
    k, perm = _casorati_layout(reg, dims_of(x))
    sz = map(d -> size(x, d), perm)
    ℰ = Eye(eltype(x), sz[1:(k + 1)]; array_type = _array_type_of(x))
    ℛ = Reshape(ℰ, prod(sz[1:k]), sz[k + 1])
    if length(sz) > k + 1
        ℛ = BatchOp(ℛ, sz[(k + 2):end]; threaded)
    end
    issorted(perm) || (ℛ = ℛ * _permute_operator(unname(x), perm))
    x isa NamedDimsArray || return ℛ
    return NamedDimsOp{dimnames(x), (:space, map(d -> dimnames(x, d), perm[(k + 1):end])...)}(ℛ)
end

function materialize(reg::LowRank, x::Variable{T}; threaded::Bool) where {T}
    λ = real(T)(reg.λ)
    op = get_operator(reg, ~x; threaded)
    repr = @sprintf "%g ⋅ ‖ℛ * %s‖_*" λ get_name(x)
    return StructuredOptimization.Term(1, _per_casorati(NuclearNorm(λ), op), op * x, repr)
end

function materialize(reg::_RankConstraint, x::Variable{T}; threaded::Bool) where {T}
    op = get_operator(reg, ~x; threaded)
    repr = @sprintf "rank(ℛ * %s) ≤ %d" get_name(x) reg.max_rank
    return StructuredOptimization.Term(1, _per_casorati(IndBallRank(reg.max_rank), op), op * x, repr)
end

"""
    _per_casorati(f, op)

`f`, a function of one Casorati matrix, applied to every Casorati matrix in the codomain of `op`.
Without batch dimensions the codomain is one `(space, time)` matrix and `f` is returned as is.
With batch dimensions it is `(space, time, batch...)`, and the result is the sum of `f` over the
`(space, time)` slices, one matrix per batch index, since neither the nuclear norm nor the rank
ball is defined on the whole array.
"""
function _per_casorati(f, op)
    sz = size(op, 1)
    length(sz) == 2 && return f
    slices = Tuple((:, :, Tuple(I)...) for I in CartesianIndices(sz[3:end]))
    return ProximalOperators.SlicedSeparableSum(f, slices)
end

_with_fields(reg::LowRank; λ = reg.λ, row_dims = reg.row_dims, column_dim = reg.column_dim) =
    LowRank(λ; max_rank = reg.max_rank, row_dims, column_dim)

# Nuclear norm is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::LowRank, factor::Real) = _with_fields(reg; λ = reg.λ * factor)
# Rank constraints are scale-invariant (rank(factor * X) == rank(X)); no correction needed.
scale_regularization(reg::_RankConstraint, factor::Real) = reg
