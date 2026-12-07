"""
    L1Contourlets(λ; scales = 3, direction_levels = nothing, dims = nothing)

Create the ℓ₁ regularization `λ‖𝒯x‖₁` in the domain of the nonsubsampled contourlet transform
(`NSCT` of [Contourlets.jl](https://github.com/hakkelt/Contourlets.jl)), applied to every 2D
slice of the image. This is [`L1MSTransform`](@ref)`(λ, NSCT(; scales, direction_levels))`,
with the caveat noted there: the contourlet transforms are not tight frames.

Requires `using Contourlets`; Ristretto defines the transform in the extension that loads with it.

# Arguments
- `λ`: a non-negative scalar.
- `scales`: the number of pyramid levels.
- `direction_levels`: the directional filter bank levels per scale, finest last (`2^l`
  directions at a level `l`); `nothing` takes Contourlets.jl's default for `scales`.
- `dims`: `2` (default) or a tuple of the names or indices of the two leading image dimensions.

# Examples
```julia
using Contourlets
reg = L1Contourlets(0.03)
reg = L1Contourlets(0.03; scales = 4, direction_levels = [2, 2, 3, 3])
```
"""
struct L1Contourlets{T <: Real, L, D} <: Regularization
    λ::T
    scales::Int
    direction_levels::L
    dims::D
    function L1Contourlets(λ; scales::Integer = 3, direction_levels = nothing, dims = nothing)
        _check_λ(λ, "L1Contourlets"; scalar = true)
        check_spatial_dims(dims, "L1Contourlets")
        unchecked = new{typeof(λ), typeof(direction_levels), typeof(dims)}(λ, scales, direction_levels, dims)
        dims = _named_ms_dims(unchecked)
        return new{typeof(λ), typeof(direction_levels), typeof(dims)}(λ, scales, direction_levels, dims)
    end
end

"""
    L1Shearlets(λ; system = :bandlimited, scales = nothing, direction_levels = nothing, dims = nothing)

Create the ℓ₁ regularization `λ‖𝒯x‖₁` in the domain of a shearlet system of
[Shearlets.jl](https://github.com/hakkelt/Shearlets.jl), applied over the leading spatial
dimensions of the image and separately at every index of the other dimensions. This is
[`L1MSTransform`](@ref) with the system `system` selects.

Requires `using Shearlets`; Ristretto defines the transform in the extension that loads with it.

# Arguments
- `λ`: a non-negative scalar.
- `system`:
  - `:bandlimited` (default): `BandlimitedShearlets(; scales)`, a Parseval frame on images and
    volumes. `scales = nothing` lets Shearlets.jl pick it from the image size.
  - `:nsst`: `NSSTShearlets(; direction_levels)`, the nonsubsampled shearlet transform of images.
    It is not a tight frame, so the caveat of [`L1MSTransform`](@ref) applies.
    `direction_levels = nothing` takes Shearlets.jl's default.
- `scales`: only for `:bandlimited`.
- `direction_levels`: only for `:nsst`.
- `dims`: as for [`L1Wavelet`](@ref): `nothing` (default) takes the acquisition's spatial
  dimensions with `:bandlimited` and `2` with `:nsst`.

# Examples
```julia
using Shearlets
reg = L1Shearlets(0.03)                                   # the acquisition's dimensions
reg = L1Shearlets(0.03; scales = 3, dims = 2)             # slice by slice
reg = L1Shearlets(0.03; system = :nsst)
```
"""
struct L1Shearlets{T <: Real, S, L, D} <: Regularization
    λ::T
    system::Symbol
    scales::S
    direction_levels::L
    dims::D
    function L1Shearlets(λ; system::Symbol = :bandlimited, scales = nothing, direction_levels = nothing, dims = nothing)
        _check_λ(λ, "L1Shearlets"; scalar = true)
        @argcheck system in (:bandlimited, :nsst) "L1Shearlets: `system` must be :bandlimited or :nsst, got $(repr(system))"
        @argcheck system === :nsst || direction_levels === nothing "L1Shearlets: `direction_levels` applies only to system = :nsst; :bandlimited takes `scales`"
        @argcheck system === :bandlimited || scales === nothing "L1Shearlets: `scales` applies only to system = :bandlimited; :nsst takes `direction_levels`"
        check_spatial_dims(dims, "L1Shearlets")
        T, S, L = typeof(λ), typeof(scales), typeof(direction_levels)
        dims = _named_ms_dims(new{T, S, L, typeof(dims)}(λ, system, scales, direction_levels, dims))
        return new{T, S, L, typeof(dims)}(λ, system, scales, direction_levels, dims)
    end
end

"""
    L1Surfacelets(λ; scales = 3, direction_levels = nothing, dims = nothing)

Create the ℓ₁ regularization `λ‖𝒯x‖₁` in the domain of the nonsubsampled surfacelet transform
(`NSSurfacelet` of [Surfacelets.jl](https://github.com/hakkelt/Surfacelets.jl)), a Parseval frame,
applied to every 3D volume of the image. This is
[`L1MSTransform`](@ref)`(λ, NSSurfacelet(; scales, direction_levels))`.

Requires `using Surfacelets`; Ristretto defines the transform in the extension that loads with it.

# Arguments
- `λ`: a non-negative scalar.
- `scales`: the number of pyramid levels.
- `direction_levels`: the directional filter bank levels per scale, finest last; `nothing` takes
  Surfacelets.jl's default for `scales`.
- `dims`: `3` (default) or a tuple of the names or indices of the three leading image dimensions.

# Examples
```julia
using Surfacelets
reg = L1Surfacelets(0.003)
```
"""
struct L1Surfacelets{T <: Real, L, D} <: Regularization
    λ::T
    scales::Int
    direction_levels::L
    dims::D
    function L1Surfacelets(λ; scales::Integer = 3, direction_levels = nothing, dims = nothing)
        _check_λ(λ, "L1Surfacelets"; scalar = true)
        check_spatial_dims(dims, "L1Surfacelets")
        unchecked = new{typeof(λ), typeof(direction_levels), typeof(dims)}(λ, scales, direction_levels, dims)
        dims = _named_ms_dims(unchecked)
        return new{typeof(λ), typeof(direction_levels), typeof(dims)}(λ, scales, direction_levels, dims)
    end
end

const NamedMSTransform = Union{L1Contourlets, L1Shearlets, L1Surfacelets}

_transform_package(::L1Contourlets) = "Contourlets"
_transform_package(::L1Shearlets) = "Shearlets"
_transform_package(::L1Surfacelets) = "Surfacelets"

# The transform of `reg`. The extension of the package that defines the transform adds the method
# for its own term; without it the term cannot be built.
function _ms_transform(reg::NamedMSTransform)
    name, pkg = nameof(typeof(reg)), _transform_package(reg)
    return error("$name needs $pkg.jl, which defines its transform: run `using $pkg` first")
end

# `dims`, with `nothing` replaced by the number of dimensions the transform takes when it takes
# only one. Building the transform here also checks the package is loaded and the options are valid.
function _named_ms_dims(reg::NamedMSTransform)
    name = nameof(typeof(reg))
    n = transform_ndims(_ms_transform(reg))
    (reg.dims === nothing || n === nothing) && return something(reg.dims, n, Some(nothing))
    given = reg.dims isa Integer ? reg.dims : length(reg.dims)
    @argcheck given == n "$name: the transform acts on $n dimensions, got `dims = $(repr(reg.dims))`"
    return reg.dims
end

_rebuild(reg::L1Contourlets; λ = reg.λ, dims = reg.dims) = L1Contourlets(λ; reg.scales, reg.direction_levels, dims)
_rebuild(reg::L1Shearlets; λ = reg.λ, dims = reg.dims) = L1Shearlets(λ; reg.system, reg.scales, reg.direction_levels, dims)
_rebuild(reg::L1Surfacelets; λ = reg.λ, dims = reg.dims) = L1Surfacelets(λ; reg.scales, reg.direction_levels, dims)

_with_dims(reg::NamedMSTransform, dims) = _rebuild(reg; dims)
_as_l1ms(reg::NamedMSTransform) = L1MSTransform(reg.λ, _ms_transform(reg); reg.dims)

get_operator(reg::NamedMSTransform, x::AbstractArray; threaded::Bool = true) =
    get_operator(_as_l1ms(reg), x; threaded)

get_affected_dims(reg::NamedMSTransform, image_dims) = image_dims[1:_spatial_ndims(reg, image_dims)]

# L1 norm is homogeneous of degree 1, so λ scales linearly (see scale_regularization docstring).
scale_regularization(reg::NamedMSTransform, factor::Real) = _rebuild(reg; λ = reg.λ * factor)

bind_dimensions(reg::NamedMSTransform, image_dims) = _with_dims(reg, _spatial_ndims(reg, image_dims))
default_spatial_dims(reg::NamedMSTransform, n::Int) = reg.dims === nothing ? _with_dims(reg, n) : reg

materialize(reg::NamedMSTransform, x::Variable; threaded::Bool) = materialize(_as_l1ms(reg), x; threaded)

# A two-iteration reconstruction with `reg` of a small simulated acquisition with as many spatial
# dimensions as `reg` acts on: the precompile workload of the extensions that define the transforms.
function _precompile_reconstruct(reg::NamedMSTransform, nd::Int)
    n = 32
    center = ntuple(d -> n / (d == 2 ? 3 : 2), nd)
    img = ComplexF32.([hypot((Tuple(i) .- center)...) < n / 4 for i in CartesianIndices(ntuple(_ -> n, nd))])
    acq = if nd == 2
        pattern = create_sampling_pattern(VariableDensitySampling(PolynomialDistribution(3), 2.0; center_fraction = 0.2), (n, n))
        AcquisitionInfo(is3D = false, image_size = (n, n), subsampling = pattern, sensitivity_maps = coil_sensitivities((n, n), 2))
    else
        AcquisitionInfo(is3D = true, image_size = (n, n, n))
    end
    data = simulate_acquisition(img, acq; inverse_crime_check = false, keep_sensitivity_maps = nd == 2)
    reconstruct(data, IterativeReconstruction(reg; maxit = 2); verbosity = Silent())
    return nothing
end
