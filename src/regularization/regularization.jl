abstract type Regularization end

"""
	calculate(reg, x; threaded=true)

Evaluate the value of a regularization term `reg` at a given point `x`. This function is useful for testing and debugging.
"""
function calculate(reg, x; threaded = true)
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
	materialize(reg, x; threaded)

Create a `StructuredOptimization.Term` corresponding to the regularization `reg` applied to the variable `x`.
The `threaded` argument indicates whether to use multi-threading for operations that support it.

!!! note "Thread-entry contract for a materialized term"
    A materialized term is entered by **one thread at a time**: task splitting gives every slab its
    own terms (`materialize_all` runs per task), and a solver evaluates its objective and proximal
    steps sequentially. A term is therefore free to hold mutable state across proximal calls —
    scratch buffers, a shifted tiling origin (`LocallyLowRank(; shift = :random)`), an iteration
    counter — without synchronisation.

    What a term must *not* assume is that its own internals are serial: several of them thread
    across slabs or blocks inside one proximal call (`@budgeted_threads` in `BlockNuclearNorm`,
    `HankelLowRankProx`, `LoraksLowRankProx`), so state shared between those tasks is a data race.
    Per-task state has to be indexed by the task, as `partial` is.

# Example
```julia
julia> using Ristretto, StructuredOptimization

julia> x = Variable(8, 8);

julia> reg = L1Image(0.1);

julia> term = materialize(reg, x; threaded=false)
Term{Float64}(1, NormL1{Float64}(0.1), (Variable(Float64, (8, 8), :x)), "0.1 ⋅ ‖x‖₁")
```
"""
function materialize(reg::Regularization, ::Variable; threaded::Bool)
    throw(ArgumentError("materialize not implemented for $(typeof(reg))"))
end

"""
	materialize_with_auxiliaries(reg, x; threaded)

Create the term(s) for `reg` together with the tuple of *auxiliary variables* they introduce.

Most regularizations are a function of the image alone and introduce nothing, so the default simply wraps
[`materialize`](@ref). A few — [`TotalGeneralizedVariation`](@ref) is the example — are defined as the
minimum of a joint objective over an extra field, and that field has to become a variable of the optimization
problem: it is solved for alongside the image and discarded afterwards.

Auxiliary variables are initialized to zero and are not part of the reconstructed image, so callers must
recover the image from the image variable itself rather than from the solver's variable ordering.

Returns `(terms, auxiliary_variables::Tuple)`.
"""
function materialize_with_auxiliaries(reg::Regularization, x::Variable; threaded::Bool)
    return materialize(reg, x; threaded), ()
end

"""
	dims_of(x)

The dimension identifiers of `x`: its names when it is a `NamedDimsArray`, its indices otherwise. This is
what a `time_dim`/`group_dim` argument is resolved against, so that a named dimension stays a `Symbol`.
"""
dims_of(x::AbstractArray) = 1:ndims(x)
dims_of(x::NamedDimsArray) = dimnames(x)

"""
	_check_dim_spec(dim, name; allow_nothing=true)

Validate a dimension a regularization is parameterized by: an `Integer` index, a dimension name
(`Symbol`), or -- when `allow_nothing` -- `nothing` to have it inferred from the image's dimension names.
`name` only names the argument in the error message.
"""
function _check_dim_spec(dim, name::AbstractString; allow_nothing::Bool = true)
    @argcheck (allow_nothing && isnothing(dim)) || dim isa Integer || dim isa Symbol "$name must be an Integer or Symbol"
    if dim isa Integer
        @argcheck dim > 0 "$name must be positive"
    end
    return nothing
end

"""
	materialize_all(regs, x; threaded)

Materialize every regularization in `regs` against the variable `x`, returning
`(term_list::Tuple, auxiliary_variables::Tuple)`: one entry of `term_list` per regularization, and the
concatenated auxiliary variables of all of them (see [`materialize_with_auxiliaries`](@ref)).

The terms are returned as a list rather than already summed because callers differ in what they do with
them: `build_model` needs to know whether any auxiliary variable exists *before* it picks
the form of the data term the regularization terms are added to.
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
	get_operator(reg, x; threaded=true)

Get the linear operator associated with the regularization `reg` for an input variable `x`.
The `threaded` argument indicates whether to use multi-threading for operations that support it.

# Example
```julia
julia> using Ristretto

julia> x = Variable(8, 8);

julia> reg = L1Wavelet(0.2, wavelet=WT.db2, levels=2);

julia> op = get_operator(reg, ~x; threaded=false)
WaveletOp{Float64,WT.Daubechies{2}}(Float64, (8, 8), WT.Daubechies{2}(), 2)
```
"""
function get_operator(reg::Regularization, x::AbstractArray; threaded::Bool = true)
    throw(ArgumentError("get_operator not implemented for $(typeof(reg))"))
end

"""
	identity_operator(x)

The identity operator on the domain of `x`, wrapped in a [`NamedDimsOp`](@ref) when `x` carries
dimension names. This is what `get_operator` returns for every regularization that acts on the image
itself rather than on a transform of it.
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

Collapse the trailing direction axes of `op`'s codomain into a single one, giving the
`(length(x), n_components)` matrix shape the mixed ℓ₂,₁ norm is taken over: one row per voxel, one column
per direction. A `NamedDimsOp` has to be unwrapped and rewrapped rather than reshaped in place (a
`Reshape` around it collides with its codomain names), and the collapsed codomain no longer maps 1:1 to
the original names, so it gets an anonymous one.
"""
function _collapse_direction_axes(op, x::AbstractArray, n_components::Int)
    inner = op isa NamedDimsOp ? parent(op) : op
    collapsed = reshape(inner, length(x), n_components)
    return op isa NamedDimsOp ? NamedDimsOp{dimnames(x), (:_, :direction)}(collapsed) : collapsed
end

"""
	get_affected_dims(reg, image_dims)

Return the entries of `image_dims` that the regularization `reg` couples: the dimensions along
which the term cannot be evaluated one slice at a time. `image_dims` is the tuple of dimension
names of the image, or `1:ndims` for an unnamed one, and the result is a collection of its
entries (`()` for a term that acts on every voxel separately).

Task splitting solves every batch dimension that no term couples as independent problems. A
[`Component`](@ref) couples what its regularizations couple, and a [`SignalModel`](@ref)
implements the same function for the dimensions it mixes.
"""
function get_affected_dims(::R, image_dims) where {R <: Regularization}
    throw(ArgumentError("get_affected_dims not implemented for $(R.name.wrapper)"))
end

"""
	scale_regularization(reg, factor)

Return a copy of `reg` with its `λ` adjusted so that, when the image variable itself is scaled by `factor`
(e.g. because task splitting uses one common data-scaling factor for all slices instead of a per-slice
one), the regularization term has the same relative strength as it would with an unscaled variable and the
original `λ`.

For a term `λ^k ⋅ h(x)` with `h` homogeneous of degree `p` in `x`, this requires `λ_eff = λ ⋅ factor^((2-p)/k)`.
L1-type terms (`k=1, p=1`, e.g. `L1Image`, `L1Wavelet`, `TotalVariation`, `L1TemporalFourier`, `LowRank`)
therefore scale `λ` linearly with `factor`. Quadratic penalties (`L2Image`, `k=2, p=2`) and rank constraints
(`LowRank(; max_rank)`, which has no `λ`) are already scale-consistent and need no correction; the default falls back to
returning `reg` unchanged.
"""
scale_regularization(reg::Regularization, factor::Real) = reg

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
a tuple of two or three dimension names or indices; throw an `ArgumentError` otherwise. `name`
names the regularization in the error message. See [`default_spatial_dims`](@ref) for the whole
`dims` protocol.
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
regularization in error messages. A regularization calls it wherever it needs the number, in
`get_operator`, `get_affected_dims` and `bind_dimensions`:

- `nothing`: 2 for an image with two dimensions, and for a named image without a `:z` dimension.
  Any other image does not say which it is — `:z` names the third encoded dimension of a 3D
  acquisition and, as often, the slices of a 2D one — so this is an error there (`reconstruct`
  fills in the acquisition's own dimensionality beforehand, see `default_spatial_dims`);
- `2` or `3`: that many;
- a tuple of names or indices: its length, after checking that it lists the leading dimensions
  of the image in order. The transforms act on leading dimensions and repeat over the rest.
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

`reg` with `dims = nothing` replaced by the number `n` of spatial dimensions the acquisition
encodes (2 or 3). `reconstruct` calls it on every regularization before anything else, so a
spatial regularization constructed without `dims` acts on the acquisition's own dimensions. The
fallback returns `reg` unchanged, which is right for regularizations without a `dims` argument;
one with such an argument implements a method. Those whose `dims` is set are returned as they are.

A spatial regularization takes part in the `dims` protocol with three pieces: its constructor
validates `dims` with [`check_spatial_dims`](@ref), this method fills in the acquisition default,
and the interface methods resolve `dims` against the image with [`resolve_spatial_dims`](@ref):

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

Return a copy of `reg` with any symbol-based dimension parameters (such as `time_dim=:time` or `group_dim=:echo`,
or `nothing` for inferred dimensions) resolved to 1-based integer dimension indices against `image_dims`.
"""
bind_dimensions(reg::Regularization, image_dims) = reg
bind_dimensions(regs::Tuple, image_dims) = map(r -> bind_dimensions(r, image_dims), regs)
