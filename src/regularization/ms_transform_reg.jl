"""
    L1MSTransform(λ, transform; dims = nothing)

Create the ℓ₁ regularization `λ‖𝒯x‖₁` in the domain of the multiscale transform `𝒯`, applied
over the leading spatial dimensions of the image and separately at every index of the other
dimensions.

`transform` is any transform of the
[AbstractMultiscaleTransforms](https://github.com/hakkelt/AbstractMultiscaleTransforms.jl) interface,
such as the contourlet transforms of [Contourlets.jl](https://github.com/hakkelt/Contourlets.jl)
(`NSCT`, `CT`, `TICT`, `STICT`, two-dimensional), the surfacelet transforms of
[Surfacelets.jl](https://github.com/hakkelt/Surfacelets.jl) (`NSSurfacelet`, `Surfacelet`,
three-dimensional) or the shearlet systems of [Shearlets.jl](https://github.com/hakkelt/Shearlets.jl)
(`BandlimitedShearlets`, `CompactShearlets`, two- or three-dimensional; `NSSTShearlets`,
two-dimensional). Load the package that defines the transform; Ristretto depends only on the
interface. The operator is `MultiscaleTransformOperators.MSTransformOp`. [`L1Contourlets`](@ref),
[`L1Shearlets`](@ref) and [`L1Surfacelets`](@ref) name the recommended transforms.

Directional transforms represent elongated, oriented structures (edges, vessels) with fewer
coefficients than a separable wavelet transform.

!!! note
    `𝒯'` is the synthesis, which inverts the analysis but is its adjoint only for a tight frame.
    The nonsubsampled surfacelet transform and the band-limited shearlets are Parseval frames;
    `NSSTShearlets` and the contourlet transforms are not, and Contourlets.jl offers no filters that
    make them one. With such a transform the solver therefore uses the synthesis where the adjoint
    belongs, and its fixed point is not exactly the minimizer of `λ‖𝒯x‖₁`. The difference is small for `NSCT` and
    large for `CT`: prefer `NSCT` or a tight frame. `λ` is a scalar.

# Arguments
- `λ`: a non-negative scalar.
- `transform`: the transform, an `AbstractMultiscaleTransforms.AbstractMultiscaleTransform`.
- `dims`: the dimensions the transform acts on.
  - `nothing` (default): the number of dimensions the transform takes when it takes only one
    (2 for the contourlet transforms and `NSSTShearlets`, 3 for the surfacelet transforms; see
    [`transform_ndims`](@ref Ristretto.transform_ndims)). For a transform that takes either, the
    spatial dimensions the acquisition encodes, as for [`L1Wavelet`](@ref).
  - `2` or `3`: the first two or three dimensions of the image.
  - a tuple of names or indices, which must be the leading dimensions of the image.

# Examples
```julia
using Contourlets, Shearlets
reg = L1MSTransform(0.03, NSCT(scales = 3))                   # 2D, slice by slice
reg = L1MSTransform(0.03, BandlimitedShearlets(scales = 3))   # the acquisition's dimensions
reg = L1MSTransform(0.03, BandlimitedShearlets(scales = 3); dims = 2)
```
"""
struct L1MSTransform{T <: Real, Tr <: AbstractMultiscaleTransform, D} <: Regularization
    λ::T
    transform::Tr
    dims::D
    function L1MSTransform(λ, transform; dims = nothing)
        _check_λ(λ, "L1MSTransform"; scalar = true)
        @argcheck transform isa AbstractMultiscaleTransform "L1MSTransform: `transform` must be an AbstractMultiscaleTransforms.AbstractMultiscaleTransform, got $(typeof(transform))"
        check_spatial_dims(dims, "L1MSTransform")
        dims = dims === nothing ? transform_ndims(transform) : dims
        return new{typeof(λ), typeof(transform), typeof(dims)}(λ, transform, dims)
    end
end

"""
    transform_ndims(transform) -> Union{Int, Nothing}

The number of dimensions the multiscale transform `transform` acts on when it takes only one
number of dimensions, or `nothing` when it takes several. [`L1MSTransform`](@ref) with
`dims = nothing` uses it as its `dims`, and falls back to the acquisition's spatial dimensions on
`nothing`.

The fallback returns `nothing`. Ristretto defines methods for the transforms of Contourlets.jl (2),
Surfacelets.jl (3) and `Shearlets.NSSTShearlets` (2) in package extensions, loaded with those
packages. A package with another fixed-dimension transform adds a method:

```julia
Ristretto.transform_ndims(::MyTransform) = 2
```
"""
transform_ndims(::AbstractMultiscaleTransform) = nothing

_with_dims(reg::L1MSTransform, dims) = L1MSTransform(reg.λ, reg.transform; dims)

# The transform of the first `N` dimensions of `x`, repeated over the others.
function _ms_transform_operator(transform, ::Val{N}, x::AbstractArray{T}; threaded::Bool) where {N, T}
    x_plain = unname(x)
    spatial_size = ntuple(i -> size(x_plain, i), Val(N))
    𝒯 = MSTransformOp(transform, T, spatial_size; threaded, array_type = _array_type_of(x_plain))
    coefficient_ndims = length(size(𝒯, 1))
    if ndims(x_plain) > N
        𝒯 = BatchOp(𝒯, size(x_plain)[(N + 1):end]; threaded)
    end
    if x isa NamedDimsArray
        coefficient_dimnames = _ms_coefficient_dimnames(dimnames(x)[1:N], coefficient_ndims)
        𝒯 = NamedDimsOp{dimnames(x), (coefficient_dimnames..., dimnames(x)[(N + 1):end]...)}(𝒯)
    end
    return 𝒯
end

# Coefficients packed into an array of the image's shape keep the spatial names; coefficients
# stacked over the spatial axes gain a subband axis; a flat coefficient vector (subbands of
# different sizes) replaces the spatial axes.
function _ms_coefficient_dimnames(spatial_names::NTuple{N, Symbol}, coefficient_ndims::Int) where {N}
    coefficient_ndims == N && return spatial_names
    coefficient_ndims == N + 1 && return (spatial_names..., :subband)
    coefficient_ndims == 1 && return (:coefficient,)
    throw(ArgumentError("L1MSTransform: coefficients with $coefficient_ndims dimensions of a transform over $N dimensions have no dimension names; expected $N, $(N + 1) or 1"))
end

function get_operator(reg::L1MSTransform, x::AbstractArray; threaded::Bool = true)
    N = _spatial_ndims(reg, dims_of(x))
    return _ms_transform_operator(reg.transform, Val(N), x; threaded)
end

get_affected_dims(reg::L1MSTransform, image_dims) = image_dims[1:_spatial_ndims(reg, image_dims)]

# L1 norm is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::L1MSTransform, factor::Real) =
    L1MSTransform(reg.λ * factor, reg.transform; reg.dims)

bind_dimensions(reg::L1MSTransform, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
default_spatial_dims(reg::L1MSTransform, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

function materialize(reg::L1MSTransform, x::Variable{T}; threaded::Bool) where {T}
    𝒯 = get_operator(reg, ~x; threaded)
    λ = real(T)(reg.λ)
    repr = @sprintf "%g ⋅ ‖𝒯%s‖₁" λ get_name(x)
    return StructuredOptimization.Term(1, NormL1(λ; threaded), 𝒯 * x, repr)
end
