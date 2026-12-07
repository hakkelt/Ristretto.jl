module MultiscaleTransformOperators

export MSTransformOp

using ..AbstractOperators
using AbstractMultiscaleTransforms: AbstractMultiscaleTransform, SubbandVector, SubbandLayout,
    analyze!, synthesize!, make_workspace, similar_coefficients
import LinearAlgebra: mul!
import Base: size
import ..AbstractOperators:
    domain_type, codomain_type, domain_array_type, codomain_array_type,
    fun_name, is_thread_safe, _normalize_array_type
import ..OperatorCore: is_invertible

"""
    MSTransformOp(t::AbstractMultiscaleTransform, T::Type, dim_in::Dims; array_type = Array{T}, threaded = nothing)
    MSTransformOp(t::AbstractMultiscaleTransform, dim_in::Dims; kwargs...)
    MSTransformOp(t::AbstractMultiscaleTransform, x::AbstractArray; threaded = nothing)

Creates a `LinearOperator` that applies the multiscale transform `t` (any transform implementing
the [AbstractMultiscaleTransforms](https://github.com/hakkelt/AbstractMultiscaleTransforms.jl) interface:
the contourlets of Contourlets.jl, shearlets, wavelets, ...) to arrays of size `dim_in`: `L * x`
is `analyze(t, x)` and `L' * y` is `synthesize(t, y)`.

The domain element type is `float(T)` (`Float64` by default; with the third form, that of `x`),
stored in arrays of `array_type` (with the third form, the array type of `x`). The codomain is the
coefficient array of `t`, `similar_coefficients(t, x)`, with one exception: coefficients of
subbands of different sizes, a `SubbandVector`, are exchanged as its flat storage vector, so the
codomain is a plain vector whose entries follow the subbands one after another
(`subband_layout(t, dim_in)` describes them, `SubbandVector(y, layout)` wraps `y` again).
Its element type is that of `similar_coefficients`: complex for real data when
`AbstractMultiscaleTransforms.preserves_real(t)` is `false`, as for a transform with complex
filters; the domain stays real, and `L'` returns real data.

`threaded` is passed to every `analyze!`/`synthesize!` call: `nothing` leaves threading to the
transform's documented default, `true`/`false` asks for or against threads.

The operator owns a workspace from `make_workspace`, so `mul!` with either `L` or `L'` reuses
its plans and buffers; a single instance is therefore not thread-safe. Whether a device
`array_type` works is up to the transform: the operator calls the transform on the arrays it is
given.

!!! note
    `L'` is the synthesis, which inverts the analysis (`L' * (L * x) ≈ x`) and is the adjoint of
    `L` only when `t` is a tight frame, such as an orthogonal wavelet transform. The contourlet
    transforms with their default biorthogonal filters are not: for them,
    `dot(L * x, y) == dot(x, L' * y)` does not hold in general.

```jldoctest
julia> using MultiscaleTransformOperators, Contourlets

julia> L = MSTransformOp(NSCT(scales = 2, direction_levels = [1, 2]), (32, 32));

julia> size(L, 1)
(32, 32, 7)

julia> x = randn(32, 32);

julia> maximum(abs, L' * (L * x) .- x) < 1.0e-10
true
```
"""
struct MSTransformOp{T, Tc, N, Tr <: AbstractMultiscaleTransform, W, Lt <: Union{Nothing, SubbandLayout}, Sz <: Tuple, DA <: AbstractArray, CA <: AbstractArray, TH <: Union{Bool, Nothing}} <: LinearOperator
    transform::Tr
    workspace::W
    layout::Lt          # the coefficients' layout when they are a SubbandVector, else nothing
    dim_in::NTuple{N, Int}
    dim_out::Sz
    threaded::TH
end

function MSTransformOp(
        t::AbstractMultiscaleTransform, T::Type, dim_in::Dims;
        array_type::Type{<:AbstractArray} = Array{T}, threaded::Union{Bool, Nothing} = nothing
    )
    x = fill!(similar(_normalize_array_type(array_type, float(T)), dim_in), zero(float(T)))
    return _ms_transform_op(t, make_workspace(t, x), similar_coefficients(t, x), x, threaded)
end

MSTransformOp(t::AbstractMultiscaleTransform, dim_in::Dims; kwargs...) = MSTransformOp(t, Float64, dim_in; kwargs...)

function MSTransformOp(t::AbstractMultiscaleTransform, x::AbstractArray; threaded::Union{Bool, Nothing} = nothing)
    array_type = typeof(AbstractOperators._storage_owner(x))
    return MSTransformOp(t, eltype(x), size(x); array_type, threaded)
end

# A function barrier: the workspace and coefficient types are known only once the transform's
# methods have run.
function _ms_transform_op(t::Tr, workspace::W, coeffs, x::AbstractArray{T, N}, threaded::TH) where {Tr, W, T, N, TH}
    storage = coeffs isa SubbandVector ? parent(coeffs) : coeffs
    layout = coeffs isa SubbandVector ? coeffs.layout : nothing
    Tc = eltype(coeffs)
    DA = _normalize_array_type(typeof(x), T)
    CA = _normalize_array_type(typeof(storage), Tc)
    dim_out = size(storage)
    return MSTransformOp{T, Tc, N, Tr, W, typeof(layout), typeof(dim_out), DA, CA, TH}(
        t, workspace, layout, size(x), dim_out, threaded
    )
end

size(L::MSTransformOp) = (L.dim_out, L.dim_in)

domain_type(::MSTransformOp{T}) where {T} = T
codomain_type(::MSTransformOp{T, Tc}) where {T, Tc} = Tc
domain_array_type(::MSTransformOp{T, Tc, N, Tr, W, Lt, Sz, DA}) where {T, Tc, N, Tr, W, Lt, Sz, DA} = DA
codomain_array_type(::MSTransformOp{T, Tc, N, Tr, W, Lt, Sz, DA, CA}) where {T, Tc, N, Tr, W, Lt, Sz, DA, CA} = CA

# The synthesis inverts the analysis from the left; it is a two-sided inverse only when the
# transform is not redundant.
is_invertible(L::MSTransformOp) = prod(L.dim_out) == prod(L.dim_in)
AbstractOperators.is_full_column_rank(::MSTransformOp) = true
is_thread_safe(::MSTransformOp) = false

# `threaded = nothing` leaves the choice to the transform, which may thread.
AbstractOperators.supports_threading(::MSTransformOp) = true
AbstractOperators.is_threaded(L::MSTransformOp) = L.threaded !== false

function AbstractOperators._copy_operator_impl(
        L::MSTransformOp{T, Tc, N, Tr, W, Lt, Sz, DA}; storage_type = nothing, threaded = nothing
    ) where {T, Tc, N, Tr, W, Lt, Sz, DA}
    array_type = storage_type === nothing ? DA : storage_type
    return MSTransformOp(
        L.transform, T, L.dim_in; array_type, threaded = threaded === nothing ? L.threaded : threaded
    )
end

fun_name(L::MSTransformOp) = string(nameof(typeof(L.transform)))

# The codomain array as the transform's coefficients.
_coefficients(::MSTransformOp{T, Tc, N, Tr, W, Nothing}, y::AbstractArray) where {T, Tc, N, Tr, W} = y
_coefficients(L::MSTransformOp{T, Tc, N, Tr, W, <:SubbandLayout}, y::AbstractVector) where {T, Tc, N, Tr, W} =
    y isa SubbandVector ? y : SubbandVector(y, L.layout)

function mul!(y::AbstractArray, L::MSTransformOp{T}, x::AbstractArray{T}) where {T}
    AbstractOperators.check(y, L, x)
    analyze!(_coefficients(L, y), L.transform, x; workspace = L.workspace, threaded = L.threaded)
    return y
end

function mul!(y::AbstractArray{T}, A::AdjointOperator{<:MSTransformOp{T}}, x::AbstractArray) where {T}
    AbstractOperators.check(y, A, x)
    L = A.A
    synthesize!(y, L.transform, _coefficients(L, x); workspace = L.workspace, threaded = L.threaded)
    return y
end

end # module
