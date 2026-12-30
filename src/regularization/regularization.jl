"""
    Regularization

Supertype of every regularization term. A subtype `Foo <: Regularization` implements

- [`get_operator`](@ref)`(reg::Foo, x; threaded)`: the linear operator the penalty acts through;
- [`materialize`](@ref)`(reg::Foo, x::Variable; threaded)`: the `StructuredOptimization.Term`;
- [`get_affected_dims`](@ref)`(reg::Foo, image_dims)`: the image dimensions the term couples.

The fallbacks of these three throw an `ArgumentError`. A subtype implements the following only
when they apply:

- [`scale_regularization`](@ref): unless the term is scale-invariant. The fallback returns `reg`
  unchanged, so a term without this method is not rescaled with the data.
- [`bind_dimensions`](@ref): when the term is parameterized by a dimension (`time_dim`, `dims`, …).
  The fallback returns `reg`.
- [`materialize_with_auxiliaries`](@ref): when the term introduces optimization variables of its
  own. The fallback calls `materialize` and adds none.
- [`default_spatial_dims`](@ref): when the term takes a spatial `dims` keyword. The fallback
  returns `reg`.
"""
abstract type Regularization end

"""
    calculate(reg, x; threaded = true)

Evaluate the regularization term `reg` at the image `x`.
"""
function calculate(reg, x; threaded = true)
    _check_one_based("x", x)
    reg_bound = bind_dimensions(reg, dims_of(x))
    x_var = Variable(unname(x))
    t = materialize(reg_bound, x_var; threaded)
    f = StructuredOptimization.weighted_function(t)
    op = StructuredOptimization.extract_affines((x_var,), t)
    x_val = ~x_var
    y = op isa Eye ? x_val : op * x_val
    return f(y)
end

"""
    materialize(reg, x::Variable; threaded)

Return the `StructuredOptimization.Term` of the regularization `reg` applied to the variable `x`.
`threaded` enables multithreading in the operators and functions that support it. The fallback
throws an `ArgumentError`.

!!! note "Thread-entry contract"
    One thread at a time enters a materialized term, so it may keep mutable state across
    proximal calls (scratch buffers, a shifted block grid) without synchronization. Its own
    proximal operator may still run tasks in parallel, so state shared between those tasks must be
    indexed by the task.

# Examples
```julia
using Ristretto.StructuredOptimization: Variable

x = Variable(8, 8)
term = Ristretto.materialize(L1Image(0.1), x; threaded = false)
```
"""
function materialize(reg::Regularization, ::Variable; threaded::Bool)
    throw(ArgumentError("materialize not implemented for $(typeof(reg))"))
end

"""
    materialize_with_auxiliaries(reg, x::Variable; threaded) -> (terms, auxiliary_variables::Tuple)

Return the term(s) of `reg` together with the auxiliary variables they introduce. The fallback
returns `(materialize(reg, x; threaded), ())`.

A term defined as a minimum over an extra field, such as [`TotalGeneralizedVariation`](@ref), or
[`L1Wavelet`](@ref) with `padding = :free` on an image that needs padding, adds that field as a
variable solved for with the image. Auxiliary variables start at zero and are not part of the
image: read the image from `x`, not from the solver's variable ordering.
"""
function materialize_with_auxiliaries(reg::Regularization, x::Variable; threaded::Bool)
    return materialize(reg, x; threaded), ()
end

"""
    dims_of(x)

The dimension identifiers of `x`: its names when it is a `NamedDimsArray`, `1:ndims(x)` otherwise.
A `time_dim` or `group_dim` is resolved against these, so a named dimension stays a `Symbol`.
"""
dims_of(x::AbstractArray) = 1:ndims(x)
dims_of(x::NamedDimsArray) = dimnames(x)

"""
    _check_dim_spec(dim, name; allow_nothing = true)

Validate a dimension a regularization is parameterized by: a positive `Integer` index, a dimension
name (`Symbol`), or, when `allow_nothing`, `nothing` to have it inferred from the image's dimension
names. `name` names the argument in the error message.
"""
function _check_dim_spec(dim, name::AbstractString; allow_nothing::Bool = true)
    @argcheck (allow_nothing && isnothing(dim)) || dim isa Integer || dim isa Symbol "$name must be an Integer or Symbol"
    if dim isa Integer
        @argcheck dim > 0 "$name must be positive"
    end
    return nothing
end

"""
    materialize_all(regs, x::Variable; threaded) -> (term_list::Tuple, auxiliary_variables::Tuple)

Materialize every regularization in `regs` against the variable `x` with
[`materialize_with_auxiliaries`](@ref). `term_list` holds one unsummed entry per regularization;
`auxiliary_variables` concatenates the auxiliary variables of all of them. Throws an
`ArgumentError` if an entry of `regs` is not a `Regularization`.
"""
function materialize_all(regs, x::Variable; threaded::Bool)
    term_list = ()
    auxiliaries = ()
    for reg in regs
        @argcheck reg isa Regularization "All regularization terms must be of type Regularization."
        reg_terms, reg_auxiliaries = materialize_with_auxiliaries(reg, x; threaded)
        term_list = (term_list..., reg_terms)
        auxiliaries = (auxiliaries..., reg_auxiliaries...)
    end
    return term_list, auxiliaries
end

"""
    get_operator(reg, x::AbstractArray; threaded = true)

Return the linear operator through which the regularization `reg` acts on an image shaped like `x`.
For a `NamedDimsArray` `x` the operator is a `NamedDimsOp`. The fallback throws an
`ArgumentError`.

# Examples
```julia
using Ristretto.StructuredOptimization: Variable

x = Variable(8, 8)
op = Ristretto.get_operator(L1Wavelet(0.2; levels = 2), ~x; threaded = false)
```
"""
function get_operator(reg::Regularization, x::AbstractArray; threaded::Bool = true)
    throw(ArgumentError("get_operator not implemented for $(typeof(reg))"))
end

"""
    identity_operator(x)

The identity operator on the domain of `x`, wrapped in a [`NamedDimsOp`](@ref) when `x` carries
dimension names.
"""
identity_operator(x::AbstractArray) = Eye(x)
identity_operator(x::NamedDimsArray) = NamedDimsOp{dimnames(x), dimnames(x)}(Eye(parent(x)))

"""
    _batch_gradient(Δ, x, n_spatial, batch_size; threaded)

The gradient `Δ`, which maps one spatial grid to `(voxels, directions)`, applied to every batch
index of `x`: the result is `(voxels, batch..., directions)`. On a device the batch axes go last
on both sides, because a device kernel only takes contiguous slices, and the direction axis is
moved back behind them afterwards.
"""
function _batch_gradient(Δ, x::AbstractArray, n_spatial::Int, batch_size::Tuple; threaded::Bool)
    nb = length(batch_size)
    input_dims = (ntuple(_ -> :_, n_spatial)..., fill(:b, nb)...)
    _is_device(x) || return BatchOp(Δ, batch_size, input_dims => (:_, fill(:b, nb)..., :_); threaded)
    M, ndir = size(Δ, 1)
    batched = BatchOp(Δ, batch_size, input_dims => (:_, :_, fill(:b, nb)...); threaded)
    to_direction_last = PermuteDims(
        codomain_type(Δ), (M, ndir, batch_size...), (1, ntuple(i -> i + 2, nb)..., 2);
        array_type = _array_type_of(x),
    )
    return to_direction_last * batched
end

"""
    _collapse_direction_axes(op, x, n_components)

Collapse the trailing direction axes of `op`'s codomain into one, giving the `(length(x), n_components)`
matrix the mixed ℓ₂,₁ norm is taken over: one row per voxel, one column per direction. A
`NamedDimsOp` is unwrapped and rewrapped rather than reshaped in place (a `Reshape` around it
collides with its codomain names), and the collapsed codomain is named `(:_, :direction)`.
"""
function _collapse_direction_axes(op, x::AbstractArray, n_components::Int)
    inner = op isa NamedDimsOp ? parent(op) : op
    collapsed = reshape(inner, length(x), n_components)
    return op isa NamedDimsOp ? NamedDimsOp{dimnames(x), (:_, :direction)}(collapsed) : collapsed
end

"""
    get_affected_dims(reg, image_dims)

Return the entries of `image_dims` that the regularization `reg` couples, i.e. the dimensions along
which the term cannot be evaluated one slice at a time. `image_dims` holds the dimension names of
the image, or `1:ndims` for an unnamed one; the result is a collection of its entries (`()` for a
term that acts on every voxel separately). The fallback throws an `ArgumentError`.

Task splitting solves every batch dimension that no term couples as independent problems. A
[`Component`](@ref) couples what its regularizations couple, and a [`SignalModel`](@ref)
implements the same function for the dimensions it mixes.
"""
function get_affected_dims(::R, image_dims) where {R <: Regularization}
    throw(ArgumentError("get_affected_dims not implemented for $(R.name.wrapper)"))
end

"""
    scale_regularization(reg, factor)

Return a copy of `reg` whose strength relative to the data term is unchanged when the image
variable is scaled by `factor` (task splitting scales every slice by one common factor).

For a term `λᵏ ⋅ h(x)` with `h` homogeneous of degree `p`, this takes `λ ⋅ factor^((2 - p)/k)`: ℓ₁-type
terms and nuclear norms (`k = p = 1`) scale `λ` linearly, while quadratic penalties (`L2Image`,
`k = p = 2`) and rank or count constraints need no change. The fallback returns `reg` unchanged.

Quantities a term holds in image units (a reference image, bounds, an intensity threshold) are
not changed here; `_to_solver_units` converts them.
"""
scale_regularization(reg::Regularization, factor::Real) = reg

"""
    _to_solver_units(reg, scale)

Return `reg` with every quantity it holds in image units (a reference image, bounds, an intensity
threshold) divided by `scale`, the factor the k-space is divided by before the solve. The fallback
returns `reg`: weights are defined relative to the scaled data and need no conversion.
"""
_to_solver_units(reg::Regularization, scale) = reg
_to_solver_units(regs::Tuple, scale) = map(r -> _to_solver_units(r, scale), regs)

# Starting penalty of ADMM relative to `‖𝒜‖²`, for a term without a method of its own.
const ADMM_START_PENALTY = 0.03

"""
    _admm_start_penalty(regularization) -> Float64

Starting penalty of ADMM relative to `‖𝒜‖²` where the caller gives none. A tuple of terms or a
component starts from the smallest of the values its terms call for, since the adaptive penalty
recovers more slowly from a start that is too large than from one too small.
"""
_admm_start_penalty(::Regularization) = ADMM_START_PENALTY

"""
    _drop_dims(reg, dropped)

Return `reg` for an image without the dimensions `dropped` (indices), which a task of a split
reconstruction holds one element of: a dimension `reg` names by index is renumbered. The term must
not act on a dropped dimension. The fallback returns `reg`.
"""
_drop_dims(reg::Regularization, dropped) = reg
_drop_dims(regs::Tuple, dropped) = map(r -> _drop_dims(r, dropped), regs)

# An array `λ` weights the term element by element and has the size of the whole image (or of the
# whole transform), which a task holding one batch element does not: such a term acts on every
# image dimension, so the reconstruction is not split into tasks. A scalar `λ` acts element-wise
# and leaves every dimension free.
_elementwise_affected_dims(reg::Regularization, image_dims) = reg.λ isa AbstractArray ? Tuple(image_dims) : ()

# A weight given with a term (an array λ, a reference image) in the memory the variable lives in,
# so the proximal operator of a reconstruction on a GPU combines device arrays only. A scalar is
# returned as it is.
_storage_like(x::Variable, w) = _to_storage_of(~x, w)

# Validate a regularization weight in a constructor: a real number, or (unless `scalar`) an array
# of reals, with no negative entry. `name` names the regularization in the message.
function _check_λ(λ, name; scalar::Bool = false)
    scalar && @argcheck λ isa Real "$name requires a scalar λ, got $(typeof(λ))"
    @argcheck λ isa Real || λ isa AbstractArray{<:Real} "$name: λ must be a real number or an array of reals, got $(typeof(λ))"
    @argcheck all(>=(0), λ) "$name: λ must be non-negative, got $(λ isa Real ? λ : "an array with a negative entry")"
    return nothing
end

function _check_λ_size(reg::Regularization, expected::Tuple, what)
    reg.λ isa AbstractArray || return nothing
    @argcheck size(reg.λ) == expected "$(nameof(typeof(reg))): an array λ must have the size of $what, $expected, got $(size(reg.λ))"
    return nothing
end

"""
    check_spatial_dims(dims, name)

Validate the `dims` argument of a spatial regularization in its constructor: `nothing`, `2`, `3`, or
a tuple of two or three dimension names or indices. Throws an `ArgumentError` otherwise; `name`
names the regularization in the message. See [`default_spatial_dims`](@ref) for the whole `dims`
protocol.
"""
function check_spatial_dims(dims, name)
    dims === nothing && return nothing
    if dims isa Integer
        @argcheck dims in (2, 3) "$name: `dims` must be 2 or 3 when it is a number, got $dims"
        return nothing
    end
    @argcheck dims isa Tuple && length(dims) in (2, 3) && (all(d -> d isa Symbol, dims) || all(d -> d isa Integer, dims)) "$name: `dims` must be nothing, 2, 3, or a tuple of two or three dimension names or indices, got $(repr(dims))"
    return nothing
end

"""
    resolve_spatial_dims(dims, image_dims, name) -> Int

The number of leading image dimensions a spatial regularization with the argument `dims` acts on,
for an image with the dimensions `image_dims` (names, or `1:ndims`). `name` names the
regularization in error messages.

- `nothing`: 2 for an image with two dimensions and for a named image without a `:z` dimension.
  Any other image is an `ArgumentError`, because `:z` names either the third encoded dimension of
  a 3D acquisition or the slices of a 2D one (`reconstruct` fills in the acquisition's own value
  beforehand, see [`default_spatial_dims`](@ref)).
- `2` or `3`: that many.
- a tuple of names or indices: its length. The tuple must list the leading dimensions of the image
  in order.

Throws an `ArgumentError` if the image has fewer dimensions than the result.
"""
function resolve_spatial_dims(dims, image_dims, name)
    n = if dims === nothing
        if first(image_dims) isa Symbol
            @argcheck length(image_dims) == 2 || !(:z in image_dims) "$name: an image with a `:z` dimension does not tell a 2D from a 3D transform outside `reconstruct`; pass `dims = 2` or `dims = 3`"
        else
            @argcheck length(image_dims) == 2 "$name: an image with $(length(image_dims)) unnamed dimensions does not tell a 2D from a 3D transform; pass `dims = 2` or `dims = 3`"
        end
        2
    elseif dims isa Integer
        Int(dims)
    else
        k = min(length(dims), length(image_dims))
        leading = if all(d -> d isa Symbol, dims)
            @argcheck first(image_dims) isa Symbol "$name: `dims` names dimensions $(repr(dims)), but the image is not named; pass `dims = $(length(dims))` or dimension indices"
            Tuple(image_dims)[1:k]
        else
            ntuple(identity, k)
        end
        @argcheck dims == leading "$name: `dims` must list the leading dimensions of the image in order, got $(repr(dims)) for an image with dimensions $(Tuple(image_dims))"
        length(dims)
    end
    @argcheck n <= length(image_dims) "$name with a $(n)D transform requires an image with at least $n dimensions, got $(length(image_dims))"
    return n
end

_spatial_ndims(reg::Regularization, image_dims) =
    resolve_spatial_dims(reg.dims, image_dims, nameof(typeof(reg)))

"""
    default_spatial_dims(reg, n)

Return `reg` with `dims = nothing` replaced by `n`, the number of spatial dimensions the
acquisition encodes (2 or 3). `reconstruct` calls it on every regularization first, so a spatial
term constructed without `dims` acts on the acquisition's own dimensions. A term whose `dims` is
set, and the fallback for terms without a `dims` argument, return `reg` unchanged.

A spatial regularization validates `dims` in its constructor with [`check_spatial_dims`](@ref),
implements this method, and resolves `dims` against the image with
[`resolve_spatial_dims`](@ref):

```julia
struct MyPenalty{T, D} <: Ristretto.Regularization
    λ::T
    dims::D
    function MyPenalty(λ::T; dims::D = nothing) where {T, D}
        Ristretto.check_spatial_dims(dims, "MyPenalty")
        return new{T, D}(λ, dims)
    end
end

Ristretto.default_spatial_dims(reg::MyPenalty, n::Int) =
    reg.dims === nothing ? MyPenalty(reg.λ; dims = n) : reg
Ristretto.get_affected_dims(reg::MyPenalty, image_dims) =
    image_dims[1:Ristretto.resolve_spatial_dims(reg.dims, image_dims, "MyPenalty")]
```
"""
default_spatial_dims(reg::Regularization, n::Int) = reg
default_spatial_dims(regs::Tuple, n::Int) = map(r -> default_spatial_dims(r, n), regs)

"""
    bind_dimensions(reg, image_dims)

Return a copy of `reg` with its dimension parameters resolved against `image_dims` (dimension names,
or `1:ndims`): a `time_dim` or `group_dim` becomes an integer index, a `coil_dim` an index or
`nothing` when the image has no coil axis, and a spatial `dims` the number of leading dimensions
it spans. Some terms only validate the layout and return `reg`. The fallback returns `reg` unchanged.
"""
bind_dimensions(reg::Regularization, image_dims) = reg
bind_dimensions(regs::Tuple, image_dims) = map(r -> bind_dimensions(r, image_dims), regs)
