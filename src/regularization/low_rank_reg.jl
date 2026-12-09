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

The row dimensions must be the leading dimensions of the image the term is applied to, followed
directly by `column_dim`. Inside `reconstruct` this holds whenever the dimensions in between are
batch dimensions, because each task is solved without them.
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

# Index of `column_dim` in an image with the dimensions `image_dims` (names, or `1:ndims`).
function _resolve_column_dim(column_dim, image_dims, name)
    if column_dim === nothing
        @argcheck first(image_dims) isa Symbol "$name: an image without dimension names needs `column_dim`"
        column_dim = :time
    end
    return _resolve_dim(column_dim, image_dims, name)
end

function _resolve_dim(dim, image_dims, name)
    if dim isa Integer
        @argcheck dim <= length(image_dims) "$name: dimension $dim is out of bounds for an image with $(length(image_dims)) dimensions"
        return Int(dim)
    end
    @argcheck first(image_dims) isa Symbol "$name: the dimension name :$dim needs an image with dimension names"
    i = findfirst(==(dim), image_dims)
    @argcheck i !== nothing "$name: dimension :$dim not found in $(image_dims)"
    return i
end

# Sorted indices of the row dimensions. `nothing` stands for every dimension before `column`.
function _resolve_row_dims(row_dims, image_dims, column::Int, name)
    row_dims === nothing && return collect(1:(column - 1))
    if row_dims isa Integer
        @argcheck row_dims <= length(image_dims) "$name: `row_dims = $row_dims` exceeds the $(length(image_dims)) dimensions of the image"
        return collect(1:Int(row_dims))
    end
    return sort!([_resolve_dim(d, image_dims, name) for d in row_dims])
end

# The row and column indices, the rows sorted. `coil`, when it is an index before `column`, joins
# the rows.
function _casorati_dims(row_dims, column_dim, image_dims, name; coil = nothing)
    column = _resolve_column_dim(column_dim, image_dims, name)
    rows = _resolve_row_dims(row_dims, image_dims, column, name)
    if coil isa Integer && coil < column && !(coil in rows)
        rows = sort!(push!(rows, coil))
    end
    return rows, column
end

# The number of row dimensions, after checking that the rows are the leading dimensions and the
# column follows them: the unfolding is then a reshape.
function _casorati_layout(row_dims, column_dim, image_dims, name; coil = nothing)
    rows, column = _casorati_dims(row_dims, column_dim, image_dims, name; coil)
    k = length(rows)
    @argcheck rows == 1:k && column == k + 1 "$name: the row dimensions $(Tuple(image_dims[rows])) must be the leading dimensions of the image, followed by the column dimension $(repr(image_dims[column])); the image has the dimensions $(Tuple(image_dims)). Permute the image, or list the dimensions in between in `row_dims`."
    return k
end

_affected_casorati_dims(rows, column, image_dims) = image_dims[sort!(push!(copy(rows), column))]

function get_operator(reg::LowRank, x::AbstractArray; threaded::Bool = true)
    dims = dims_of(x)
    k = _casorati_layout(reg.row_dims, reg.column_dim, dims, "LowRank")
    batch_dims = (k + 2):ndims(x)
    if isempty(batch_dims)
        ℰ = Eye(unname(x))
    else
        x_view = @view x[fill(:, k + 1)..., (ones(Int, length(batch_dims))...)]
        ℰ = Eye(unname(x_view))
    end
    ℛ = Reshape(ℰ, prod(size(x)[1:k]), size(x, k + 1))
    if !isempty(batch_dims)
        ℛ = BatchOp(ℛ, size(x)[batch_dims]; threaded)
    end
    if x isa NamedDimsArray
        transformed_dimnames = (:space, dimnames(x, k + 1))
        if !isempty(batch_dims)
            transformed_dimnames = (transformed_dimnames..., dimnames(x)[batch_dims]...)
        end
        ℛ = NamedDimsOp{dimnames(x), transformed_dimnames}(ℛ)
    end
    return ℛ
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

function get_affected_dims(reg::LowRank, image_dims)
    rows, column = _casorati_dims(reg.row_dims, reg.column_dim, image_dims, "LowRank")
    return _affected_casorati_dims(rows, column, image_dims)
end

_with_casorati_dims(reg::LowRank, row_dims, column_dim) =
    LowRank(reg.λ; max_rank = reg.max_rank, row_dims, column_dim)

# Nuclear norm is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::LowRank, factor::Real) =
    LowRank(reg.λ * factor; row_dims = reg.row_dims, column_dim = reg.column_dim)
# Rank constraints are scale-invariant (rank(factor * X) == rank(X)); no correction needed.
scale_regularization(reg::_RankConstraint, factor::Real) = reg

default_spatial_dims(reg::LowRank, n::Int) =
    reg.row_dims === nothing ? _with_casorati_dims(reg, n, reg.column_dim) : reg

function bind_dimensions(reg::LowRank, image_dims)
    rows, column = _casorati_dims(reg.row_dims, reg.column_dim, image_dims, "LowRank")
    return _with_casorati_dims(reg, Tuple(rows), column)
end
